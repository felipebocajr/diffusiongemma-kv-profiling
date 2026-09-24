"""Non-GPU compatibility audit for the pinned H100 release image.

The audit exercises the exact vLLM/DGKV profiler handshake that previously
escaped source-only checks.  It is safe on a CPU-only image-validation runner:
no model is loaded and no CUDA context is created.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import entry_points, version
from pathlib import Path
from typing import Any, get_args

from dgkv.capture_io import atomic_write_json
from dgkv.int4_runtime.config import H100INT4Config, load_h100_int4_config
from dgkv.int4_runtime.layout import CACHE_MODE_VALIDATE

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "h100_fp8_int4.yaml"
VLLM_COMMIT_PATH = PROJECT_ROOT / "VLLM_COMMIT"


class ReleaseAuditError(RuntimeError):
    """Raised when the installed release image violates its pinned contract."""


class _ForbiddenAccess:
    """Fail if a synthetic profiler forward touches inference-only state."""

    def __getattr__(self, name: str) -> Any:
        raise ReleaseAuditError(
            f"metadata-free profiler forward touched inference-only attribute {name!r}"
        )

    def __getitem__(self, key: object) -> Any:
        raise ReleaseAuditError(
            f"metadata-free profiler forward indexed inference-only state {key!r}"
        )


def _source_sha256(source: str) -> str:
    return sha256(source.encode("utf-8")).hexdigest()


def validate_vllm_profile_sources(
    profile_run_source: str,
    flash_forward_source: str,
) -> dict[str, str]:
    """Validate both sides of vLLM's metadata-free profiling contract."""
    required_profile_fragments = ("_dummy_run(", "skip_attn=True", "is_profile=True")
    missing_profile = [
        fragment for fragment in required_profile_fragments if fragment not in profile_run_source
    ]
    if missing_profile:
        raise ReleaseAuditError(
            "pinned vLLM profile_run no longer performs the expected skip-attention "
            f"dummy run; missing {missing_profile}"
        )
    required_flash_fragments = ("if attn_metadata is None:", "return output.fill_(0)")
    missing_flash = [
        fragment for fragment in required_flash_fragments if fragment not in flash_forward_source
    ]
    if missing_flash:
        raise ReleaseAuditError(
            "pinned FlashAttention metadata-free profiler behavior changed; "
            f"missing {missing_flash}"
        )
    return {
        "gpu_model_runner_profile_run_sha256": _source_sha256(profile_run_source),
        "flash_attention_forward_sha256": _source_sha256(flash_forward_source),
    }


def validate_flash_causal_source(flash_forward_source: str) -> None:
    """The FA backend must pass the per-request causal flag where FA4 reads it.

    The pinned vLLM called FA4 with ``causal=False`` in every layer.  The
    windowless non-causal mode never reads ``dynamic_causal``, so each prompt
    prefill and canvas commit attended bidirectionally in the global layers
    (vllm#46659, fixed by patch 0006).
    """
    if "causal = not has_window" not in flash_forward_source:
        raise ReleaseAuditError(
            "installed FlashAttention backend passes the per-request causal flag in a "
            "mode FA4 never reads; patch 0006 (vllm#46659) is missing"
        )


def _read_pinned_vllm_commit(expected: str) -> str:
    if not VLLM_COMMIT_PATH.is_file() or VLLM_COMMIT_PATH.is_symlink():
        raise ReleaseAuditError("release image is missing the regular VLLM_COMMIT file")
    actual = VLLM_COMMIT_PATH.read_text(encoding="utf-8").strip()
    if actual != expected:
        raise ReleaseAuditError(
            f"installed vLLM commit marker differs from config: {actual!r} versus {expected!r}"
        )
    return actual


def run_release_audit(config: H100INT4Config) -> dict[str, Any]:
    """Audit the installed image without loading weights or using a GPU."""
    import torch
    import vllm
    from vllm.config.cache import CacheDType
    from vllm.model_executor.models import diffusion_gemma, gemma4
    from vllm.utils import torch_utils
    from vllm.v1 import kv_cache_interface
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from dgkv.int4_runtime.vllm_backend import DGKVInt4Impl
    from dgkv.int4_runtime.vllm_plugin import register

    installed_vllm = version("vllm")
    if installed_vllm != config.vllm_version or str(vllm.__version__) != config.vllm_version:
        raise ReleaseAuditError(
            f"expected vLLM {config.vllm_version}; found package={installed_vllm}, "
            f"module={vllm.__version__}"
        )
    if str(torch.__version__) != config.torch_version:
        raise ReleaseAuditError(
            f"expected PyTorch {config.torch_version}; found {torch.__version__}"
        )
    if str(torch.version.cuda) != config.torch_cuda_version:
        raise ReleaseAuditError(
            f"expected CUDA {config.torch_cuda_version}; found {torch.version.cuda}"
        )
    vllm_commit = _read_pinned_vllm_commit(config.vllm_revision)

    plugins = {item.name: item.value for item in entry_points(group="vllm.general_plugins")}
    expected_plugin = "dgkv.int4_runtime.vllm_plugin:register"
    if plugins.get("dgkv_int4") != expected_plugin:
        raise ReleaseAuditError("installed wheel is missing the dgkv_int4 vLLM plugin entry point")
    if config.int4_cache_dtype not in get_args(CacheDType):
        raise ReleaseAuditError("installed vLLM CacheDType omits the DGKV cache dtype")
    if diffusion_gemma.DGKV_V1_TEST_TELEMETRY_SCHEMA != 2:
        raise ReleaseAuditError("installed DiffusionGemma telemetry schema is not 2")
    if not hasattr(diffusion_gemma.DiffusionGemmaRequestStates, "initialize_dgkv_int4_metadata"):
        raise ReleaseAuditError("installed DiffusionGemma request state lacks INT4 metadata")
    attention_source = inspect.getsource(gemma4.Gemma4Attention)
    if "dgkv_runtime_counters" not in attention_source:
        raise ReleaseAuditError("installed Gemma4 attention lacks DGKV runtime counters")
    # On CUDA ``ops.rotary_embedding`` rotates its key argument in place.  The
    # INT4 branch must rotate Q alone, or the backend receives post-RoPE K and
    # rotates it again; every mechanism counter stays clean when that happens.
    if "self.rotary_emb(positions, q, None)" not in attention_source:
        raise ReleaseAuditError("installed Gemma4 INT4 branch may rotate K before the DGKV backend")
    if getattr(gemma4, "_DGKV_INT4_VALIDATE_MODE", None) != CACHE_MODE_VALIDATE:
        raise ReleaseAuditError("installed Gemma4 validation-mode name differs from the DGKV layout")
    if config.int4_cache_dtype not in torch_utils.STR_DTYPE_TO_TORCH_DTYPE:
        raise ReleaseAuditError("installed vLLM dtype mapping omits the DGKV cache dtype")
    if kv_cache_interface.get_kv_quant_mode(config.int4_cache_dtype).name != "DGKV_INT4_CANVAS256":
        raise ReleaseAuditError("installed vLLM resolves the wrong DGKV KV quantization mode")

    register()
    backend_path = str(AttentionBackendEnum.CUSTOM.get_path())
    if backend_path != config.int4_backend_class:
        raise ReleaseAuditError(
            f"CUSTOM backend resolves to {backend_path}; expected {config.int4_backend_class}"
        )

    flash_forward_source = inspect.getsource(FlashAttentionImpl.forward)
    source_evidence = validate_vllm_profile_sources(
        inspect.getsource(GPUModelRunner.profile_run),
        flash_forward_source,
    )
    validate_flash_causal_source(flash_forward_source)

    # Exercise the real installed DGKV method, bypassing its GPU-only
    # constructor.  Every inference-only argument explodes on access, proving
    # the profiler guard returns before cache state, metadata, or kernels.
    forbidden = _ForbiddenAccess()
    output = torch.ones((2, 3), dtype=torch.bfloat16, device="cpu")
    returned = DGKVInt4Impl.forward(
        object(),
        forbidden,
        forbidden,
        forbidden,
        forbidden,
        forbidden,
        None,
        output,
    )
    if returned is not output or int(torch.count_nonzero(output).item()) != 0:
        raise ReleaseAuditError(
            "DGKV metadata-free profiler forward did not zero-fill the supplied output"
        )

    return {
        "schema_version": 1,
        "status": "passed",
        "gpu_required": False,
        "model_loaded": False,
        "vllm_version": installed_vllm,
        "vllm_revision": vllm_commit,
        "torch_version": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cache_dtype": config.int4_cache_dtype,
        "activation_dtype": config.model_dtype,
        "attention_backend_path": backend_path,
        "int4_rope_contract": "query_only_rotation_before_backend",
        "attention_causal_contract": "fa4_causal_mode_for_windowless_layers",
        "profile_contract": {
            "vllm_dummy_run_uses_skip_attn": True,
            "flash_attention_zero_fills_without_metadata": True,
            "dgkv_zero_fills_without_metadata": True,
            "inference_state_touched": False,
        },
        "source_evidence": source_evidence,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        config = load_h100_int4_config(Path(args.config))
        payload = run_release_audit(config)
    except Exception as error:
        payload = {
            "schema_version": 1,
            "status": "failed",
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "exception_type": type(error).__name__,
            "message": str(error),
            "gpu_required": False,
            "model_loaded": False,
        }
        if args.output:
            atomic_write_json(Path(args.output), payload)
        print(json.dumps(payload, indent=2, sort_keys=True), file=sys.stderr)
        raise
    if args.output:
        atomic_write_json(Path(args.output), payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
