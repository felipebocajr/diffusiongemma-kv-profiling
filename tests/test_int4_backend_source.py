from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
BACKEND = ROOT / "src" / "dgkv" / "int4_runtime" / "vllm_backend.py"
KERNELS = ROOT / "src" / "dgkv" / "int4_runtime" / "triton_kernels.py"
WORKER = ROOT / "src" / "dgkv" / "int4_runtime" / "experiment_worker.py"
PYPROJECT = ROOT / "pyproject.toml"


def test_backend_is_registered_as_a_vllm_general_plugin() -> None:
    project = PYPROJECT.read_text(encoding="utf-8")

    assert '[project.entry-points."vllm.general_plugins"]' in project
    assert 'dgkv_int4 = "dgkv.int4_runtime.vllm_plugin:register"' in project


def test_direct_backend_has_no_sdpa_or_alternate_cache_reader() -> None:
    source = BACKEND.read_text(encoding="utf-8")

    assert 'return "CUSTOM"' in source
    assert 'return "DGKV_INT4_CANVAS256"' not in source
    assert "forward_includes_kv_cache_update: bool = True" in source
    assert "direct_prefix_attention(" in source
    assert "materialize_prefix_dense(" in source
    assert "current_output = torch.empty_like(query)" in source
    assert re.search(
        r"merge_attn_states\(output_view, prefix\[0\], prefix\[1\], current_output, current_lse\)",
        source,
    )
    assert "self.mode == CACHE_MODE_VALIDATE" in source
    assert "prefix_causal=self._workspace.prefix_causal" in source
    assert "flash_prefix_attention(\n                self.flash_attn_varlen_func," in source
    assert "scaled_dot_product_attention" not in source


def test_timed_prefix_read_rebuilds_once_and_never_runs_the_legacy_reader() -> None:
    """``INT4_CANVAS256`` attends a rebuilt prefix with FA4, as ``KV_BF16`` does.

    The packed tiled reader dequantized and rotated each key once per query
    tile, 64 times per global layer and step: 36.8 of the 53.2 ms of INT4
    kernel time per step (diagnostics/kernel-profile-20260921T191900Z).
    """
    source = BACKEND.read_text(encoding="utf-8")
    direct = source.split("    def _direct_prefix(", maxsplit=1)[1].split("    def forward(", maxsplit=1)[0]
    packed = source.split("    def _packed_prefix(", maxsplit=1)[1].split("    def _prime_prefix_attention(", maxsplit=1)[0]
    parity = source.split("    def _reader_parity(", maxsplit=1)[1].split("    def _write_parity(", maxsplit=1)[0]
    constructor = source.split("    def __init__(\n", maxsplit=1)[1].split("    def _fail_attention", maxsplit=1)[0]
    forward = source.split("    def forward(\n", maxsplit=1)[1]

    assert "self._packed_prefix(layer, query, payload, metadata)" in direct
    assert "direct_prefix_attention" not in direct
    assert "packed_prefix_attention(" in packed
    assert "self.rebuild_prefix_chunk," in packed
    assert "merge=merge_attn_states," in packed
    # Validation holds the timed path to the gate and keeps the tiled reader
    # as an independent second comparison.
    assert "self._packed_prefix(layer, query, payload, metadata)" in parity
    assert "self.direct_prefix_attention(" in parity
    assert '"legacy_"' in parity
    assert "self._workspace = _prefix_workspace(" in constructor
    assert forward.index("self._prime_prefix_attention(layer, query)") < forward.index(
        "self._current_attention("
    )


def test_both_fa4_branches_record_and_fail_closed_on_an_attention_error() -> None:
    source = BACKEND.read_text(encoding="utf-8")
    validation_prefix = source.split("def _validation_prefix(", maxsplit=1)[1].split(
        "def forward(", maxsplit=1
    )[0]

    assert "try:" in validation_prefix
    assert "FA4 validation-prefix attention failed; no fallback is allowed" in validation_prefix
    assert "self._fail_attention(" in validation_prefix


def test_backend_skips_only_vllm_profile_forward_without_recording_fallback() -> None:
    source = BACKEND.read_text(encoding="utf-8")
    forward_prefix = source.split("    def forward(\n", maxsplit=1)[1].split(
        "        count = attn_metadata.num_actual_tokens", maxsplit=1
    )[0]

    assert "attn_metadata: DGKVInt4Metadata | None" in forward_prefix
    assert "if attn_metadata is None:" in forward_prefix
    assert "return output.fill_(0)" in forward_prefix
    assert "self._fail_attention(layer, \"INT4 attention metadata is required" not in source
    profile_guard = forward_prefix.split("if attn_metadata is None:", maxsplit=1)[1]
    assert "dgkv_runtime_counters" not in profile_guard


def test_backend_resolves_flash_attn_varlen_only_after_gpu_availability_checks() -> None:
    source = BACKEND.read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_fa_imports = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "vllm.v1.attention.backends.fa_utils"
        for alias in node.names
    }

    assert "flash_attn_varlen_func" not in top_level_fa_imports
    assert "if not is_flash_attn_varlen_func_available():" in source
    assert "self.flash_attn_varlen_func = flash_attn_varlen_func" in source
    # The current canvas calls FA4 directly; every prefix call goes through
    # prefix_attention.flash_prefix_attention.
    assert source.count("self.flash_attn_varlen_func(") == 1


def test_backend_resolves_triton_kernels_only_after_gpu_availability_checks() -> None:
    source = BACKEND.read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_modules = {
        node.module for node in tree.body if isinstance(node, ast.ImportFrom)
    }

    assert "dgkv.int4_runtime.triton_kernels" not in top_level_modules
    constructor = source.split("    def __init__(\n", maxsplit=1)[1].split(
        "    def _fail_attention", maxsplit=1
    )[0]
    assert "if not current_platform.is_cuda():" in constructor
    assert "from dgkv.int4_runtime.triton_kernels import (" in constructor
    assert constructor.index("if not current_platform.is_cuda():") < constructor.index(
        "from dgkv.int4_runtime.triton_kernels import ("
    )
    for entrypoint in (
        "apply_current_rope",
        "begin_causal_groups",
        "direct_prefix_attention",
        "materialize_prefix_dense",
        "quantize_store_groups",
        "rebuild_prefix_chunk",
    ):
        assert f"self.{entrypoint} = {entrypoint}" in constructor


def test_worker_resolves_the_registered_custom_backend_path() -> None:
    source = WORKER.read_text(encoding="utf-8")

    assert 'if backend_name == "CUSTOM":' in source
    assert "backend_path = str(resolved_backend.get_path())" in source
    assert "sampler_source = _validate_sampler_source()" in source


def test_writer_uses_explicit_group_metadata_and_f16_rounded_divisor() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "pending_start_ptr" in source
    assert "token_to_group_ptr" in source
    assert "scale0_f16" in source
    assert "normalized0 = tl.where(" in source
    assert "scale0_f64[None, :] > 0" in source
    assert "quant0 & 15" in source
    assert "state == COMMITTED" in source
    assert "original_position_ptr" in source
    assert "group_count = (valid_tokens + GROUP_SIZE - 1) // GROUP_SIZE" in source
    assert "local_group < pending_count" in source


def test_direct_attention_uses_runtime_triton_loop() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "while start < prefix_len:" in source
    assert "prefix_len = tl.load(committed_tokens_ptr + slot)" in source
    assert "for start in tl.range(0, max_model_len, block_n):" not in source
    assert "for start in range(0, max_model_len, block_n):" not in source


def test_h100_gate_rejects_prefix_above_the_configured_model_limit() -> None:
    source = (ROOT / "src" / "dgkv" / "int4_runtime" / "gpu_validation.py").read_text(
        encoding="utf-8"
    )

    assert "capacity=config.max_model_len" in source
    assert "prefix_len_cpu=config.max_model_len + 1" in source


def test_commit_decides_every_group_before_persisting_any_group() -> None:
    source = KERNELS.read_text(encoding="utf-8")
    commit_kernel = source.split("def _commit_groups_kernel(", maxsplit=1)[1].split(
        "def quantize_store_groups(", maxsplit=1
    )[0]

    assert commit_kernel.count("for local_group in range(0, num_groups):") == 2
    assert "all-or-nothing causal append" in commit_kernel
    assert "mask=causal & all_complete & active_group & in_range" in commit_kernel


def test_direct_reader_uses_only_gpu_committed_prefix_state() -> None:
    backend = BACKEND.read_text(encoding="utf-8")
    patch = (ROOT / "patches" / "vllm" / "0003-dgkv-int4-eos-and-scheduler-metadata.patch").read_text(
        encoding="utf-8"
    )
    added_lines = "\n".join(
        line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )

    assert "committed_len = _request_state(layer.dgkv_committed_tokens, layer)" in backend
    assert "_dgkv_committed_tokens_cpu" not in backend
    assert "_dgkv_committed_tokens_cpu" not in added_lines
    assert ".cpu().numpy()" not in added_lines


def test_timed_forward_never_indexes_gpu_state_with_a_gpu_scalar() -> None:
    """``state[slot]`` with a 0-dim CUDA ``slot`` calls ``.item()``.

    Three of them per layer blocked the host 35 ms per INT4 denoise step
    (diagnostics/kernel-profile-20260921T191900Z): each one waited for the
    GPU to drain, so the host could not queue the next layer meanwhile.
    """
    backend = BACKEND.read_text(encoding="utf-8")
    forward = backend.split("    def forward(\n", maxsplit=1)[1]
    helper = backend.split("def _request_state(", maxsplit=1)[1].split("\n\n\n", maxsplit=1)[0]

    assert "state.index_select(0, layer.dgkv_request_slots[:1])[0]" in helper
    assert "[slot]" not in forward
    assert "dgkv_request_slots[0]" not in forward
    assert ".item()" not in forward.split("if validating:", maxsplit=1)[0]


def test_triton_kernels_use_constexpr_module_constants() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "GROUP_SIZE = tl.constexpr(256)" in source
    assert "FREE = tl.constexpr(0)" in source
    assert "WRITING = tl.constexpr(1)" in source
    assert "COMMITTED = tl.constexpr(2)" in source
    assert "ALL_LAYER_BITS = tl.constexpr((1 << 30) - 1)" in source


def test_triton_writer_grid_is_3d_flattened() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "grid = (2 * key.shape[1], num_groups, triton.cdiv(head_dim // 2, 32))" in source
    assert "kind_and_head = tl.program_id(0)" in source
    assert "kind = kind_and_head // num_kv_heads" in source
    assert "kv_head = kind_and_head % num_kv_heads" in source
    assert "tl.program_id(3)" not in source


def test_triton_kernels_avoid_missing_tl_any() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "tl.any" not in source
    assert "tl.max((signed_k == -8).to(tl.int32), axis=1) > 0" in source
    assert "tl.max((signed_v == -8).to(tl.int32), axis=1) > 0" in source
    assert "COUNTER_INVALID_NIBBLE_CODES" in source
    assert "COUNTER_COMMITTED_GROUP_REWRITES" in source
    assert "COUNTER_DENOISER_PERSISTENT_WRITES" in source


def test_dequantized_values_round_to_the_activation_dtype_before_rope() -> None:
    """Both readers round dequantized K/V to the bf16 activation dtype first.

    The rounding target is taken from the output buffer, so the materialized
    reference and the direct reader see identical K/V before RoPE.
    """
    source = KERNELS.read_text(encoding="utf-8")

    assert "activation = key_output_ptr.dtype.element_ty" in source
    assert "activation = output_ptr.dtype.element_ty" in source
    assert "k = (signed_k.to(tl.float32) * scale_k).to(activation).to(tl.float32)" in source
    assert "v = (signed_v.to(tl.float32) * scale_v).to(activation).to(tl.float32)" in source
    assert "paired = (signed_pair.to(tl.float32) * pair_scale).to(activation).to(tl.float32)" in source
    # The direct reader holds K as its two RoPE halves; each rounds alike.
    assert "key_value_low = (key_low.to(tl.float32) * scale_low).to(activation).to(tl.float32)" in source
    assert "key_value_high = (key_high.to(tl.float32) * scale_high).to(activation).to(tl.float32)" in source
    assert ".to(tl.float16).to(tl.float32)" not in source


def test_backend_contract_is_bfloat16_with_f16_scales() -> None:
    backend = BACKEND.read_text(encoding="utf-8")
    kernels = KERNELS.read_text(encoding="utf-8")

    assert "_ACTIVATION_DTYPE = torch.bfloat16" in backend
    assert "torch.float16" not in backend
    assert "scale0_f16 = (tl.max(tl.abs(x0), axis=0) / 7.0).to(tl.float16)" in kernels
    assert "MAX_SCALED_MAGNITUDE = tl.constexpr(7.0 * 65504.0)" in kernels
    assert "shadow" not in kernels


def test_validation_prefix_comes_from_the_gpu_commit_count() -> None:
    """The scheduler bound is optimistic under async spec decoding.

    Sizing the materialization from ``prefix_len_cpu`` read one canvas of
    uncommitted positions, invalidated the request, and fed uninitialized K/V
    to FlashAttention: the stage-03 failure of both 2026-09-19 proving runs.
    """
    backend = BACKEND.read_text(encoding="utf-8")
    validation = backend.split("    def _validation_prefix_len(", maxsplit=1)[1].split(
        "    def _rope_parity(", maxsplit=1
    )[0]

    assert "committed = int(layer.dgkv_committed_tokens[slot].item())" in validation
    assert "validation_prefix_length(committed, metadata.prefix_len_cpu)" in validation
    assert "metadata.prefix_len_cpu *" not in validation
    assert "max_seqlen_k=prefix_len," in validation
    assert "prefix_len=prefix_len," in validation


def test_validation_mode_checks_both_readers_and_rope_every_forward() -> None:
    backend = BACKEND.read_text(encoding="utf-8")
    forward = backend.split("    def forward(\n", maxsplit=1)[1]

    assert "parity.update(self._rope_parity(layer, current_key, count))" in forward
    assert "self._reader_parity(" in forward
    assert "self._write_parity(" in forward
    assert 'getattr(layer, "dgkv_rope_reference", None)' in backend


@pytest.mark.parametrize("query_len", [1, 17, 256])
@pytest.mark.parametrize("prefix_len", [1, 300, 1023, 1024, 1300, 4096, 4864])
def test_validation_prefix_window_matches_absolute_positions(
    prefix_len: int, query_len: int
) -> None:
    """The first stage-03 run passed the unadjusted window, 256 keys too wide."""
    from dgkv.int4_runtime.layout import validation_prefix_window

    sliding_window = 1024
    left, right = validation_prefix_window(sliding_window, query_len)
    query = np.arange(query_len)[:, None]
    key = np.arange(prefix_len)[None, :]
    # FlashAttention's documented bottom-right window for seqlen_k=prefix_len.
    anchor = query + prefix_len - query_len
    flash = (key >= anchor - left) & (key <= anchor + right)
    # The reference and the direct reader use absolute positions.
    query_position = prefix_len + query
    reference = (key >= query_position - (sliding_window - 1)) & (
        key <= query_position + (sliding_window - 1)
    )

    assert np.array_equal(flash, reference)


def test_validation_prefix_window_is_unbounded_without_a_sliding_window() -> None:
    from dgkv.int4_runtime.layout import validation_prefix_window

    assert validation_prefix_window(None, 256) == [-1, -1]


def test_validation_prefix_window_rejects_a_query_wider_than_the_window() -> None:
    from dgkv.int4_runtime.layout import LayoutError, validation_prefix_window

    with pytest.raises(LayoutError, match="does not fit"):
        validation_prefix_window(256, 256)


# Launch arguments that vary with the request: prompt and query lengths, the
# group count of a causal append, the committed prefix, strides that follow
# them, and the page count of a cache allocation.
PER_REQUEST_KERNEL_ARGUMENTS = frozenset(
    {
        "num_tokens",
        "num_query_tokens",
        "num_groups",
        "prefix_len",
        "stride_lse_h",
        "num_blocks",
        "chunk_index",
        "num_chunks",
    }
)


def _triton_kernels() -> dict[str, tuple[ast.FunctionDef, set[str]]]:
    """Each ``@triton.jit`` function and the arguments it declines to specialize."""
    kernels = {}
    for node in ast.parse(KERNELS.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            if ast.unparse(call.func if call else decorator) != "triton.jit":
                continue
            unspecialized: set[str] = set()
            for keyword in call.keywords if call else ():
                if keyword.arg == "do_not_specialize":
                    assert isinstance(keyword.value, ast.List)
                    unspecialized = {ast.literal_eval(item) for item in keyword.value.elts}
            kernels[node.name] = (node, unspecialized)
    return kernels


def test_per_request_arguments_never_select_a_compiled_kernel_variant() -> None:
    """A new prompt length must not compile new kernels.

    As ``tl.constexpr`` -- or as runtime integers Triton specializes on -- each
    new prompt length compiled fresh variants: 6.4-9.4 s of every INT4 GSM8K
    and HumanEval prefill in smoke run 4, against 0.04 s for the dense arm.
    """
    kernels = _triton_kernels()
    assert {"_direct_prefix_attention_kernel", "_quantize_store_kernel", "_commit_groups_kernel"} <= set(
        kernels
    )
    checked = []
    for name, (kernel, unspecialized) in kernels.items():
        for argument in kernel.args.args:
            if argument.arg not in PER_REQUEST_KERNEL_ARGUMENTS:
                continue
            checked.append(f"{name}.{argument.arg}")
            annotation = ast.unparse(argument.annotation) if argument.annotation else ""
            assert annotation != "tl.constexpr", f"{name}.{argument.arg} is a constexpr"
            assert argument.arg in unspecialized, f"{name}.{argument.arg} is specialized"
    assert len(checked) == 13, checked


def test_direct_reader_launches_exactly_what_the_resource_audit_compiles() -> None:
    kernels = KERNELS.read_text(encoding="utf-8")
    wrapper = kernels.split("def direct_prefix_attention(", maxsplit=1)[1].split(
        "\n\n\n", maxsplit=1
    )[0]
    audit = (ROOT / "scripts" / "audit_triton_kernel_resources.py").read_text(encoding="utf-8")
    backend = BACKEND.read_text(encoding="utf-8")

    assert "launch = direct_reader_launch(head_dim, group_heads)" in wrapper
    assert "grid = (triton.cdiv(num_query_tokens, launch.block_m), num_kv_heads)" in wrapper
    for field in ("block_m", "block_n", "rows", "num_warps", "maxnreg"):
        assert f"{field}=launch.{field}" in wrapper
    # The audit rebuilds the paged cache view with the backend's stride order.
    assert "return (1, 0, 2, 3, 4)" in backend
    assert "KV_CACHE_STRIDE_ORDER = (1, 0, 2, 3, 4)" in audit
    assert 'EXPECTED_TRITON = "3.6.0"' in audit


def test_backend_reports_the_compiled_rebuild_once_per_head_size() -> None:
    backend = BACKEND.read_text(encoding="utf-8")
    kernels = KERNELS.read_text(encoding="utf-8")
    orchestrator = (ROOT / "src" / "dgkv" / "int4_runtime" / "prefix_attention.py").read_text(
        encoding="utf-8"
    )

    assert 'logger = init_logger("vllm.dgkv_int4")' in backend
    assert "_report_reader_resources(self.head_size, packed[2])" in backend
    assert '"n_regs"' in backend and '"n_spills"' in backend
    assert "return _rebuild_prefix_chunk_kernel[" in kernels
    assert "return accumulated, accumulated_lse, handle" in orchestrator


def test_rebuild_poisons_values_only_and_decides_placement_itself() -> None:
    """FA4 drops a split whose softmax sum is NaN, so NaN must travel in V.

    Smoke run h100-fp8-int4-smoke-20260922T020328062992Z failed stage 03 because
    NaN keys vanished with their split; diagnostics/prefix-fail-closed-20260922T095413Z
    showed a NaN value behind a finite key reaching the output with any split count.
    """
    source = KERNELS.read_text(encoding="utf-8")
    kernel = source.split("def _rebuild_prefix_chunk_kernel(", maxsplit=1)[1].split("\ndef ", maxsplit=1)[0]
    body = kernel.split("request_valid = tl.load(request_valid_ptr + slot)", maxsplit=1)[1]

    assert "poison = active & (~key_valid | code_invalid | ~placement_valid | ~request_valid)" in body
    assert "key_low_out = tl.where(keep[:, None], key_rotated_low.to(tl.float32), 0.0)" in body
    assert "key_high_out = tl.where(keep[:, None], key_rotated_high.to(tl.float32), 0.0)" in body
    key_outputs = body.split("value_out = tl.where(", maxsplit=1)[0]
    assert 'float("nan")' not in key_outputs
    assert 'float("nan")' in body.split("value_out = tl.where(", maxsplit=1)[1]
    assert "tl.store(key_count_ptr + 1, tl.minimum(count, workspace_rows))" in kernel


def test_rebuild_exempts_only_the_step_after_an_eos_truncated_canvas() -> None:
    """vLLM's discarded step after an EOS canvas invalidated every quality request.

    diagnostics/quality-invalidation-20260922T105628Z: queries at 366 after a
    110-token prompt whose first canvas committed 214 tokens.
    """
    source = KERNELS.read_text(encoding="utf-8")
    kernel = source.split("def _rebuild_prefix_chunk_kernel(", maxsplit=1)[1].split("\ndef ", maxsplit=1)[0]

    assert "(first_query_position - num_query_tokens == last_group_start)" in kernel
    assert "(committed > last_group_start)" in kernel
    assert "(first_query_position > committed)" in kernel
    assert "& ((first_query_position == committed) | after_eos)" in kernel
    wrapper = source.split("def rebuild_prefix_chunk(", maxsplit=1)[1].split("\n\n\n", maxsplit=1)[0]
    assert "int(metadata.positions.numel())," in wrapper


def test_aggregate_requires_exactly_the_mechanism_cases_the_gate_emits() -> None:
    """A case the gate adds but the aggregate does not expect fails the run at its end."""
    gate = (ROOT / "src" / "dgkv" / "int4_runtime" / "gpu_validation.py").read_text(encoding="utf-8")
    worker = WORKER.read_text(encoding="utf-8")
    required_block = worker.split("required_mechanism_cases = {", maxsplit=1)[1].split("}", maxsplit=1)[0]

    emitted = set(re.findall(r'"case": "([a-z0-9_]+)"', gate))
    required = set(re.findall(r'"([a-z0-9_]+)"', required_block))

    assert emitted == required
    assert {
        "rebuilt_prefix_boundaries",
        "rebuilt_workspace_rewritten_every_call",
        "fa4_zero_length_chunk",
        "rebuilt_prefix_placement_fault",
        "rebuilt_prefix_after_eos_step",
        "rebuilt_prefix_invalid_code_reaches_output",
        "rebuilt_prefix_too_few_chunks_fault",
    } <= required


def test_every_numerical_case_checks_the_rebuilt_prefix() -> None:
    """numerical_error.csv takes its columns from the first row: all rows must match."""
    gate = (ROOT / "src" / "dgkv" / "int4_runtime" / "gpu_validation.py").read_text(encoding="utf-8")
    case = gate.split("def _validate_case(", maxsplit=1)[1].split("\ndef ", maxsplit=1)[0]
    worker = WORKER.read_text(encoding="utf-8")

    for field in (
        "rebuilt_key_max_abs_error",
        "rebuilt_value_max_abs_error",
        "rebuilt_attention_max_abs_error",
        "rebuilt_lse_max_abs_error",
    ):
        assert f'"{field}":' in case
        assert f'"{field}",' in worker
    # A single return statement builds every row.
    assert case.count("    return {") == 1


def test_current_token_attention_passes_the_flag_where_fa4_reads_it() -> None:
    source = BACKEND.read_text(encoding="utf-8")
    current = source.split("def _current_attention(", maxsplit=1)[1].split("\n    def ", maxsplit=1)[0]
    # The rule the patched vLLM backend applies: causal mode for a global layer.
    assert "causal, window = current_attention_mask(self.sliding_window)" in current
    assert "causal=causal," in current and "dynamic_causal=metadata.causal," in current
    assert "causal=False," not in current
    builder = source.split("class DGKVInt4MetadataBuilder", maxsplit=1)[1].split("\nclass ", maxsplit=1)[0]
    assert "metadata.causal.dtype != torch.int32" in builder
