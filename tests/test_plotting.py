from __future__ import annotations

import numpy as np

from dgkv.plotting import _surface_title, plot_segment_surface
from tests.helpers import make_raw_segment


def test_surface_titles_are_exact() -> None:
    assert _surface_title(14, "key") == (
        "DiffusionGemma - Layer 15 (idx 14, Sliding Attention)\nHead 0 Key Cache"
    )
    assert _surface_title(29, "value") == (
        "DiffusionGemma - Layer 30 (idx 29, Full Attention)\nHead 0 Value Cache"
    )


def test_surface_plot_uses_absolute_values_all_channels_and_no_auto_downsampling(
    monkeypatch, tmp_path
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    segment = make_raw_segment("prompt", prompt_tokens=4)
    values = dict(segment.values)
    values[(14, "key")] = values[(14, "key")].copy()
    values[(14, "key")][0, 3] = -99.0
    segment = make_raw_segment("prompt", prompt_tokens=4, values=values)

    calls: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]] = []
    saved_figures: list[Figure] = []
    original_surface = Axes3D.plot_surface
    original_savefig = Figure.savefig

    def spy_surface(self, x, y, z, *args, **kwargs):
        calls.append((np.asarray(x), np.asarray(y), np.asarray(z), dict(kwargs)))
        return original_surface(self, x, y, z, *args, **kwargs)

    def spy_savefig(self, *args, **kwargs):
        saved_figures.append(self)
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Axes3D, "plot_surface", spy_surface)
    monkeypatch.setattr(Figure, "savefig", spy_savefig)
    destination = plot_segment_surface(segment, tmp_path / "surface.png", sample_limit=2)

    assert destination.is_file() and destination.stat().st_size > 0
    assert len(calls) == 4
    for (_, y, z, kwargs), channels in zip(calls, (256, 256, 512, 512), strict=True):
        assert y.shape == z.shape == (channels, 2)
        assert kwargs["rstride"] == kwargs["cstride"] == 1
        assert kwargs["cmap"] == "coolwarm"
        assert not {"vmin", "vmax", "norm"}.intersection(kwargs)
        assert np.all(z >= 0)
    assert calls[0][2][3, 0] == 99.0

    axes = saved_figures[0].axes
    assert [axis.get_xlabel() for axis in axes] == ["Token"] * 4
    assert [axis.get_ylabel() for axis in axes] == ["Channel"] * 4
    assert [axis.get_zlabel() for axis in axes] == ["Absolute Value"] * 4
