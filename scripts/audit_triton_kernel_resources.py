"""Compile the packed INT4 reader for the H100 offline and audit its register spills.

``_direct_prefix_attention_kernel`` is the INT4 arm's dominant cost.  Compiled
for ``sm_90a`` by the image's Triton, the first tiled version held 32
registers per thread and spilled thousands of values per key tile to local
memory, so one global layer's packed-prefix read took 26 ms against 0.33 ms
for that layer's whole dense attention.  Spilling is decided at compile time,
so it is caught here without a GPU: the script drives the real
``direct_prefix_attention`` wrapper with shape-only stand-ins for the
production tensors, compiles exactly the launch it would issue -- including
Triton's launch-time specialization of 16-byte-aligned pointers -- and fails
when the key-tile loop spills beyond its budget.

It needs Triton 3.6.0, the version torch 2.11.0 pins in the vLLM 0.24.0
image, whose bundled ``ptxas`` compiles every kernel there, and NumPy:

    uv venv .venv-triton36
    VIRTUAL_ENV=.venv-triton36 uv pip install triton==3.6.0 numpy
    ./.venv-triton36/bin/python scripts/audit_triton_kernel_resources.py

``--sweep`` prints alternative launch configurations without enforcing the
budget.

The timed path no longer runs this reader: ``INT4_CANVAS256`` rebuilds each
committed key once per step with ``_rebuild_prefix_chunk_kernel`` and attends
with FlashAttention-4, and the reader stays as the validation mode's second,
independent implementation.  The audit therefore also compiles the rebuild,
which must use no local memory at all.  On the H100, the backend logs the
registers and local memory of the rebuild it actually loaded; they must equal
the values printed here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
EXPECTED_TRITON = "3.6.0"
# One DiffusionGemma canvas attends the 4,096-token prompt.
QUERY_TOKENS = 256
PREFIX_TOKENS = 4096
# Gemma 4's RoPE table length.  It only bounds position loads.
MAX_POSITION = 262_144
# Pages in the vLLM cache allocation; a runtime argument of the reader.
NUM_BLOCKS = 40_000
# ``DGKVInt4Backend.get_kv_cache_stride_order``: vLLM lays each page out as
# [block, kind, token, head, pair] behind the logical (kind, block, ...) view.
KV_CACHE_STRIDE_ORDER = (1, 0, 2, 3, 4)
GEOMETRY_LAYERS = {"sliding": 14, "global": 29}
# Per geometry: local-memory spill instructions per key that the tile loop
# processes, and the per-thread stack frame.  The first tiled reader measured
# 101 (global, 32 registers) and 18 (sliding) spill instructions per key with
# 4,936- and 2,840-byte stacks; the current one measures 18.25 and 7.88 with
# 1,504 and 328 bytes.  The budgets leave about 25% headroom, so a change that
# re-grows the live tile set fails here.
BUDGETS = {
    "sliding": {"spill_ops_per_key": 10.0, "stack_bytes": 512},
    "global": {"spill_ops_per_key": 23.0, "stack_bytes": 2048},
}
SWEEP = {
    "block_n": (16, 32, 64),
    "num_warps": (4, 8),
    "maxnreg": (None, 255),
}


class AuditError(RuntimeError):
    """Raised when the toolchain or the compiled kernel is outside the contract."""


@dataclasses.dataclass
class ShapeOnly:
    """The shape, strides, and element type of one tensor the reader receives."""

    shape: tuple[int, ...]
    element: str
    strides: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.strides is None:
            self.strides = _contiguous_strides(self.shape)

    def stride(self, dim: int) -> int:
        assert self.strides is not None
        return self.strides[dim]

    def numel(self) -> int:
        total = 1
        for size in self.shape:
            total *= size
        return total


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    running = 1
    for size in reversed(shape):
        strides.append(running)
        running *= size
    return tuple(reversed(strides))


def _permuted_strides(shape: tuple[int, ...], order: tuple[int, ...]) -> tuple[int, ...]:
    """Strides of a logical view whose storage lays dimensions out in ``order``."""
    physical = _contiguous_strides(tuple(shape[dim] for dim in order))
    strides = [0] * len(shape)
    for position, dim in enumerate(order):
        strides[dim] = physical[position]
    return tuple(strides)


def _pinned_runtime_value(name: str) -> int:
    match = re.search(rf"^\s*{name}:\s*(\d+)\s*$", CONFIG.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise AuditError(f"{CONFIG.name} does not pin runtime.{name}")
    return int(match.group(1))


def _import_toolchain() -> tuple[Any, Any, Any]:
    import triton
    import triton.language as tl

    if triton.__version__ != EXPECTED_TRITON:
        raise AuditError(
            f"Triton {triton.__version__} is installed; the H100 image compiles with "
            f"{EXPECTED_TRITON}, and register allocation is specific to its ptxas"
        )
    fake_vllm = types.ModuleType("vllm")
    fake_utils = types.ModuleType("vllm.triton_utils")
    fake_utils.tl, fake_utils.triton = tl, triton
    fake_vllm.triton_utils = fake_utils
    sys.modules.setdefault("vllm", fake_vllm)
    sys.modules.setdefault("vllm.triton_utils", fake_utils)
    try:
        import torch  # noqa: F401
    except ImportError:
        # The kernel module names torch only in annotations.
        stub = types.ModuleType("torch")
        stub.Tensor = object
        sys.modules["torch"] = stub
    sys.path.insert(0, str(ROOT / "src"))
    from dgkv.int4_runtime import layout, triton_kernels

    return triton, triton_kernels, layout


def _production_launch(kernels: Any, layout: Any, layer_index: int) -> tuple[Any, dict[str, Any]]:
    """Run the real wrapper on shape-only tensors and capture its launch."""
    geometry = layout.diffusion_gemma_layer_geometry(layer_index)
    max_model_len = _pinned_runtime_value("max_model_len")
    block_size = _pinned_runtime_value("block_size")
    max_groups = (max_model_len + 255) // 256
    kv_heads, head_dim = geometry.num_kv_heads, geometry.head_dim
    layer = SimpleNamespace(
        dgkv_token_to_group=ShapeOnly((1, max_model_len), "i32"),
        dgkv_original_position=ShapeOnly((1, max_model_len), "i32"),
        dgkv_committed_tokens=ShapeOnly((1,), "i32"),
        dgkv_request_slots=ShapeOnly((1,), "i32"),
        dgkv_group_state=ShapeOnly((1, max_groups), "u8"),
        dgkv_group_start=ShapeOnly((1, max_groups), "i32"),
        dgkv_scale_bank=ShapeOnly((2, 1, max_groups, kv_heads, head_dim), "fp16"),
        dgkv_rope_cos_sin_cache=ShapeOnly((MAX_POSITION, head_dim), "bf16"),
        dgkv_request_valid=ShapeOnly((1,), "i1"),
        dgkv_runtime_counters=ShapeOnly((12,), "i64"),
    )
    metadata = SimpleNamespace(
        positions=ShapeOnly((QUERY_TOKENS,), "i64"),
        block_table=ShapeOnly((1, (max_model_len + block_size - 1) // block_size), "i32"),
    )
    payload_shape = (2, NUM_BLOCKS, block_size, kv_heads, head_dim // 2)
    payload = ShapeOnly(payload_shape, "u8", _permuted_strides(payload_shape, KV_CACHE_STRIDE_ORDER))
    query = ShapeOnly((QUERY_TOKENS, geometry.num_query_heads, head_dim), "bf16")
    output = ShapeOnly(query.shape, "bf16")
    lse = ShapeOnly((geometry.num_query_heads, QUERY_TOKENS), "fp32")

    captured: dict[str, Any] = {}
    real = kernels._direct_prefix_attention_kernel

    class _Capture:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def launch(*args: Any, **kwargs: Any) -> None:
                captured.update(grid=grid, args=args, kwargs=kwargs)

            return launch

    kernels._direct_prefix_attention_kernel = _Capture()
    try:
        kernels.direct_prefix_attention(
            layer,
            metadata,
            query,
            payload,
            output,
            lse,
            scale=1.0,
            sliding_window=geometry.sliding_window,
            logits_soft_cap=0.0,
            prefix_len_cpu=PREFIX_TOKENS,
        )
    finally:
        kernels._direct_prefix_attention_kernel = real
    if not captured:
        raise AuditError(f"layer {layer_index}: the wrapper issued no launch")
    return real, captured


def _rebuild_launch(kernels: Any, layout: Any, layer_index: int) -> tuple[Any, dict[str, Any]]:
    """Capture the prefix-rebuild launch the timed path issues for one geometry."""
    geometry = layout.diffusion_gemma_layer_geometry(layer_index)
    max_model_len = _pinned_runtime_value("max_model_len")
    block_size = _pinned_runtime_value("block_size")
    max_groups = (max_model_len + 255) // 256
    kv_heads, head_dim = geometry.num_kv_heads, geometry.head_dim
    layer = SimpleNamespace(
        dgkv_token_to_group=ShapeOnly((1, max_model_len), "i32"),
        dgkv_original_position=ShapeOnly((1, max_model_len), "i32"),
        dgkv_committed_tokens=ShapeOnly((1,), "i32"),
        dgkv_request_slots=ShapeOnly((1,), "i32"),
        dgkv_group_state=ShapeOnly((1, max_groups), "u8"),
        dgkv_group_start=ShapeOnly((1, max_groups), "i32"),
        dgkv_group_count=ShapeOnly((1,), "i32"),
        dgkv_scale_bank=ShapeOnly((2, 1, max_groups, kv_heads, head_dim), "fp16"),
        dgkv_rope_cos_sin_cache=ShapeOnly((MAX_POSITION, head_dim), "bf16"),
        dgkv_request_valid=ShapeOnly((1,), "i1"),
        dgkv_runtime_counters=ShapeOnly((12,), "i64"),
    )
    bound = PREFIX_TOKENS + QUERY_TOKENS
    metadata = SimpleNamespace(
        positions=ShapeOnly((QUERY_TOKENS,), "i64"),
        block_table=ShapeOnly((1, (max_model_len + block_size - 1) // block_size), "i32"),
        prefix_len_cpu=bound,
    )
    payload_shape = (2, NUM_BLOCKS, block_size, kv_heads, head_dim // 2)
    payload = ShapeOnly(payload_shape, "u8", _permuted_strides(payload_shape, KV_CACHE_STRIDE_ORDER))
    rows = layout.prefix_rebuild_rows(geometry.sliding_window)
    workspace = ShapeOnly((rows, kv_heads, head_dim), "bf16")

    captured: dict[str, Any] = {}
    real = kernels._rebuild_prefix_chunk_kernel

    class _Capture:
        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            def launch(*args: Any, **kwargs: Any) -> None:
                captured.update(grid=grid, args=args, kwargs=kwargs)

            return launch

    kernels._rebuild_prefix_chunk_kernel = _Capture()
    try:
        kernels.rebuild_prefix_chunk(
            layer,
            metadata,
            payload,
            workspace,
            ShapeOnly(workspace.shape, "bf16"),
            ShapeOnly((2,), "i32"),
            chunk_index=0,
            num_chunks=layout.prefix_chunk_count(bound, geometry.sliding_window),
            sliding_window=geometry.sliding_window,
        )
    finally:
        kernels._rebuild_prefix_chunk_kernel = real
    if not captured:
        raise AuditError(f"layer {layer_index}: the rebuild wrapper issued no launch")
    return real, captured


def _compile(triton: Any, fn: Any, captured: dict[str, Any]) -> Any:
    """Compile one captured launch as ``JITFunction.run`` would specialize it."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler.compiler import make_backend

    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    names = list(fn.arg_names)
    # Pointers and the query count are positional; the rest are keywords.
    bound = dict(zip(names, captured["args"], strict=False))
    options: dict[str, Any] = {}
    for key, value in captured["kwargs"].items():
        if key in names:
            bound[key] = value
        elif value is not None:
            options[key] = value
    signature: dict[str, str] = {}
    constexprs: dict[tuple[int, ...], Any] = {}
    attrs: dict[tuple[int, ...], Any] = {}
    for index, param in enumerate(fn.params):
        value = bound[param.name]
        path = (index,)
        if param.is_constexpr:
            signature[param.name] = "constexpr"
            constexprs[path] = value
        elif isinstance(value, ShapeOnly):
            signature[param.name] = "*" + value.element
            # Every production tensor is a 16-byte-aligned torch allocation or
            # a page-aligned view, so Triton marks each pointer divisible.
            if not param.do_not_specialize_on_alignment:
                attrs[path] = backend.parse_attr("D")
        elif isinstance(value, bool):
            signature[param.name] = "u1"
        elif isinstance(value, int):
            if param.do_not_specialize:
                signature[param.name] = "i32"
            elif value == 1:
                signature[param.name] = "constexpr"
                constexprs[path] = 1
            else:
                signature[param.name] = "i32"
                if value % 16 == 0:
                    attrs[path] = backend.parse_attr("D")
        elif isinstance(value, float):
            signature[param.name] = "fp32"
        else:
            raise AuditError(f"cannot specialize {param.name}={value!r}")
    source = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=target, options=options)


def _tool(name: str) -> Path:
    import triton.backends.nvidia as nvidia

    path = Path(nvidia.__file__).resolve().parent / "bin" / name
    if not path.is_file():
        raise AuditError(f"Triton's bundled {name} is missing at {path}")
    return path


def _whole_kernel_resources(kernel: Any) -> dict[str, Any]:
    """Registers, stack, and every local-memory access of a loop-free kernel."""
    with tempfile.TemporaryDirectory() as scratch:
        cubin = Path(scratch) / "kernel.cubin"
        cubin.write_bytes(kernel.asm["cubin"])
        usage = subprocess.run(
            [_tool("cuobjdump"), "--dump-resource-usage", cubin],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        sass = subprocess.run(
            [_tool("cuobjdump"), "-sass", cubin],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    registers = re.search(r"REG:(\d+)", usage)
    stack = re.search(r"STACK:(\d+)", usage)
    if registers is None or stack is None:
        raise AuditError(f"unexpected cuobjdump resource report:\n{usage}")
    return {
        "registers": int(registers.group(1)),
        "stack_bytes": int(stack.group(1)),
        "local_words": int(stack.group(1)) // 4,
        "spill_ops": len(re.findall(r"\b(?:LDL|STL)\b", sass)),
    }


def audit_rebuild(kernels: Any, layout: Any, triton: Any) -> list[dict[str, Any]]:
    """The timed prefix rebuild: an elementwise kernel that must never spill."""
    rows = []
    for name, layer_index in GEOMETRY_LAYERS.items():
        fn, captured = _rebuild_launch(kernels, layout, layer_index)
        row = {
            "geometry": name,
            "layer": layer_index,
            "grid": list(captured["grid"]),
            "workspace_rows": captured["kwargs"]["workspace_rows"],
            "block_tokens": captured["kwargs"]["block_tokens"],
            "num_warps": captured["kwargs"].get("num_warps"),
        }
        row.update(_whole_kernel_resources(_compile(triton, fn, captured)))
        rows.append(row)
    return rows


def _resources(kernel: Any, block_n: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as scratch:
        cubin = Path(scratch) / "reader.cubin"
        cubin.write_bytes(kernel.asm["cubin"])
        usage = subprocess.run(
            [_tool("cuobjdump"), "--dump-resource-usage", cubin],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        sass = subprocess.run(
            [_tool("cuobjdump"), "-sass", cubin],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    registers = re.search(r"REG:(\d+)", usage)
    stack = re.search(r"STACK:(\d+)", usage)
    if registers is None or stack is None:
        raise AuditError(f"unexpected cuobjdump resource report:\n{usage}")
    instruction = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*)$")
    lines = [(int(m.group(1), 16), m.group(2)) for m in map(instruction.match, sass.splitlines()) if m]
    loops = []
    for address, text in lines:
        branch = re.search(r"\bBRA\b.*?0x([0-9a-f]+)", text)
        if branch and int(branch.group(1), 16) < address:
            loops.append((int(branch.group(1), 16), address))
    if not loops:
        raise AuditError("the compiled reader has no key-tile loop")
    # The key-tile loop is the kernel's only large loop.
    low, high = max(loops, key=lambda span: span[1] - span[0])
    body = [text for address, text in lines if low <= address <= high]

    def count(pattern: str) -> int:
        return sum(1 for text in body if re.search(pattern, text))

    spill_ops = count(r"\b(LDL|STL)\b")
    return {
        "registers": int(registers.group(1)),
        "stack_bytes": int(stack.group(1)),
        # Triton reports CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4 as n_spills.
        "local_words": int(stack.group(1)) // 4,
        "shared_bytes": int(kernel.metadata.shared),
        "loop_instructions": len(body),
        "loop_spill_ops": spill_ops,
        "spill_ops_per_key": round(spill_ops / block_n, 2),
        "instructions_per_key": round(len(body) / block_n, 1),
        "loop_global_loads": count(r"\bLDG\b"),
        "loop_tensor_core_ops": count(r"\bHMMA\b"),
        "loop_barriers": count(r"\bBAR\b"),
    }


def audit(kernels: Any, layout: Any, triton: Any, overrides: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows = []
    original = getattr(kernels, "direct_reader_launch", None)
    if overrides and original is None:
        raise AuditError("this kernel module has no direct_reader_launch to override")
    if overrides:
        kernels.direct_reader_launch = lambda head_dim, group_heads: dataclasses.replace(
            original(head_dim, group_heads), **overrides
        )
    try:
        for name, layer_index in GEOMETRY_LAYERS.items():
            fn, captured = _production_launch(kernels, layout, layer_index)
            kwargs = captured["kwargs"]
            kernel = _compile(triton, fn, captured)
            row = {
                "geometry": name,
                "layer": layer_index,
                "head_dim": kwargs["head_dim"],
                "grid": list(captured["grid"]),
                "block_m": kwargs["block_m"],
                "block_n": kwargs["block_n"],
                "rows": kwargs["rows"],
                "num_warps": kwargs.get("num_warps"),
                "maxnreg": kwargs.get("maxnreg"),
            }
            row.update(_resources(kernel, kwargs["block_n"]))
            rows.append(row)
    finally:
        if overrides:
            kernels.direct_reader_launch = original
    return rows


def _violations(rows: list[dict[str, Any]]) -> list[str]:
    failures = []
    for row in rows:
        budget = BUDGETS[row["geometry"]]
        if row["spill_ops_per_key"] > budget["spill_ops_per_key"]:
            failures.append(
                f"{row['geometry']}: {row['spill_ops_per_key']} spill instructions per key "
                f"exceed {budget['spill_ops_per_key']}"
            )
        if row["stack_bytes"] > budget["stack_bytes"]:
            failures.append(
                f"{row['geometry']}: a {row['stack_bytes']}-byte stack exceeds {budget['stack_bytes']}"
            )
    return failures


def _print_table(rows: list[dict[str, Any]]) -> None:
    columns = (
        "geometry",
        "block_n",
        "num_warps",
        "maxnreg",
        "registers",
        "stack_bytes",
        "local_words",
        "spill_ops_per_key",
        "instructions_per_key",
        "loop_tensor_core_ops",
        "loop_barriers",
    )
    widths = {column: max(len(column), *(len(str(row[column])) for row in rows)) for column in columns}
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(str(row[column]).ljust(widths[column]) for column in columns))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print machine-readable rows")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="compile alternative launch configurations and report them without a budget",
    )
    args = parser.parse_args(argv)
    try:
        triton, kernels, layout = _import_toolchain()
        if args.sweep:
            rows = []
            for block_n in SWEEP["block_n"]:
                for num_warps in SWEEP["num_warps"]:
                    for maxnreg in SWEEP["maxnreg"]:
                        rows.extend(
                            audit(
                                kernels,
                                layout,
                                triton,
                                {"block_n": block_n, "num_warps": num_warps, "maxnreg": maxnreg},
                            )
                        )
        else:
            rows = audit(kernels, layout, triton)
    except AuditError as error:
        print(f"audit failed: {error}", file=sys.stderr)
        return 2
    if args.sweep:
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            _print_table(rows)
        return 0
    try:
        rebuild_rows = audit_rebuild(kernels, layout, triton)
    except AuditError as error:
        print(f"audit failed: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"packed_reader": rows, "prefix_rebuild": rebuild_rows}, indent=2))
    else:
        _print_table(rows)
        print()
        for row in rebuild_rows:
            print(
                f"prefix rebuild {row['geometry']}: {row['registers']} registers, "
                f"{row['stack_bytes']}-byte stack, {row['spill_ops']} local-memory accesses"
            )
    failures = _violations(rows)
    # The rebuild runs once per key and step on the timed path: any local
    # memory there is a regression.
    failures += [
        f"prefix rebuild {row['geometry']}: {row['stack_bytes']}-byte stack, "
        f"{row['spill_ops']} local-memory accesses"
        for row in rebuild_rows
        if row["stack_bytes"] or row["spill_ops"]
    ]
    for failure in failures:
        print(f"over budget: {failure}", file=sys.stderr)
    if failures:
        return 1
    if not args.json:
        print("packed reader within its register budget; prefix rebuild spill-free")
    return 0


if __name__ == "__main__":
    sys.exit(main())
