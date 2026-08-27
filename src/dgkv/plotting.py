"""Raw, non-normalized 3D KV surface plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .contracts import LAYER_SPECS, RawSegment
from .sampling import sampled_token_positions


def _surface_title(layer_index: int, tensor_kind: str) -> str:
    layer = next(item for item in LAYER_SPECS if item.index == layer_index)
    return f"{layer.graph_label}\nHead 0 {tensor_kind.title()} Cache"


def plot_segment_surface(segment: RawSegment, destination: Path, sample_limit: int = 256) -> Path:
    """Render the four required surfaces for a single new cache slice."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    segment.validate()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    token_positions = np.asarray(segment.metadata.token_position_ids, dtype=np.int64)
    offsets, sampled_positions = sampled_token_positions(token_positions, limit=sample_limit)
    figure = plt.figure(figsize=(24, 6), constrained_layout=True, facecolor="#f3ead7")
    panels = ((14, "key"), (14, "value"), (29, "key"), (29, "value"))
    for panel_index, (layer_index, tensor_kind) in enumerate(panels, start=1):
        layer = next(item for item in LAYER_SPECS if item.index == layer_index)
        axis = figure.add_subplot(1, 4, panel_index, projection="3d")
        axis.set_facecolor("#f3ead7")
        values = segment.values[(layer_index, tensor_kind)][offsets]
        x_grid, y_grid = np.meshgrid(sampled_positions, np.arange(layer.channels, dtype=np.int64))
        z_grid = np.abs(values).T
        axis.plot_surface(
            x_grid,
            y_grid,
            z_grid,
            cmap="coolwarm",
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=False,
            shade=False,
        )
        axis.set_title(_surface_title(layer_index, tensor_kind), fontsize=10)
        axis.set_xlabel("Token")
        axis.set_ylabel("Channel")
        axis.set_zlabel("Absolute Value")
        axis.view_init(elev=25, azim=-60)
    figure.savefig(destination, dpi=200)
    plt.close(figure)
    return destination


def plot_all_segment_surfaces(
    segments: list[RawSegment], output_root: Path, sample_limit: int = 256
) -> list[Path]:
    figure_root = Path(output_root) / "figures"
    return [
        plot_segment_surface(
            segment,
            figure_root / f"kv_surface_{segment.metadata.segment}.png",
            sample_limit=sample_limit,
        )
        for segment in segments
    ]
