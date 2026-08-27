from __future__ import annotations

import numpy as np
import pytest

from dgkv.constants import CANVAS_LENGTH
from dgkv.contracts import LAYER_SPECS, ContractError, RawSegment, SegmentMetadata
from tests.helpers import make_raw_segment, metadata_dict


def test_layer_specs_match_requested_labels_and_channels() -> None:
    assert [(layer.index, layer.channels) for layer in LAYER_SPECS] == [(14, 256), (29, 512)]
    assert LAYER_SPECS[0].graph_label == "DiffusionGemma - Layer 15 (idx 14, Sliding Attention)"
    assert LAYER_SPECS[1].graph_label == "DiffusionGemma - Layer 30 (idx 29, Full Attention)"


def test_valid_prompt_and_canvas_metadata_prove_causal_append_only() -> None:
    prompt = SegmentMetadata.from_mapping(metadata_dict("prompt", prompt_tokens=7))
    canvas = SegmentMetadata.from_mapping(metadata_dict("canvas_1", prompt_tokens=7))

    prompt.validate()
    canvas.validate()
    assert prompt.canvas_ids == ()
    assert canvas.canvas_ids == (1,)
    assert canvas.token_count == CANVAS_LENGTH


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"event": "denoiser_refinement"}, "causal persistent-cache"),
        ({"phase": "pkv_decode"}, "denoiser/refinement"),
        ({"batch_index": 1}, "batch 0"),
        ({"kv_head_index": 1}, "KV head 0"),
        ({"cache_storage_dtype": "Q8_0"}, "unquantized F16"),
        ({"cache_valid_after": 1}, "cache_valid_after"),
    ],
)
def test_metadata_rejects_nonpersistent_or_wrong_scope(
    overrides: dict[str, object], message: str
) -> None:
    metadata = SegmentMetadata.from_mapping(metadata_dict("canvas_1", **overrides))
    with pytest.raises(ContractError, match=message):
        metadata.validate()


def test_metadata_rejects_cumulative_or_noncontiguous_slice() -> None:
    data = metadata_dict("canvas_1")
    data["token_position_ids"] = [0, *range(4, 259)]
    metadata = SegmentMetadata.from_mapping(data)
    with pytest.raises(ContractError, match="contiguous new cache slice"):
        metadata.validate()


def test_metadata_requires_full_finalized_canvas() -> None:
    metadata = SegmentMetadata.from_mapping(
        metadata_dict("canvas_2", canvas_tokens=CANVAS_LENGTH - 1)
    )
    with pytest.raises(ContractError, match="256-token finalized canvas"):
        metadata.validate()


def test_raw_segment_rejects_bad_dtype_and_nonfinite_values() -> None:
    segment = make_raw_segment()
    values = dict(segment.values)
    values[(14, "key")] = values[(14, "key")].astype(np.float16)
    invalid_dtype = RawSegment(segment.metadata, values, segment.source_dir)
    with pytest.raises(ContractError, match="float32"):
        invalid_dtype.validate()

    values = dict(segment.values)
    values[(29, "value")] = values[(29, "value")].copy()
    values[(29, "value")][0, 0] = np.nan
    invalid_values = RawSegment(segment.metadata, values, segment.source_dir)
    with pytest.raises(ContractError, match="NaN or Inf"):
        invalid_values.validate()
