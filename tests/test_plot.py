"""
Known-answer tests for src/plot.py.
"""

import matplotlib

## non-interactive backend, so the tests run without a display
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.plot


def test_make_centered_levels():
    """Levels are symmetric, evenly spaced, with a band centered on zero."""

    ## dx=1, two levels per side
    levels = src.plot.make_centered_levels(dx=1, nlevs=2)
    np.testing.assert_allclose(levels, [-1.5, -0.5, 0.5, 1.5])

    ## a non-integer spacing gives the same pattern
    levels = src.plot.make_centered_levels(dx=0.4, nlevs=5)

    ## 10 levels, the first positive one at dx/2, evenly spaced
    assert len(levels) == 10
    np.testing.assert_allclose(levels[5], 0.2)
    np.testing.assert_allclose(np.diff(levels), 0.4)


def test_save_fig(tmp_path, monkeypatch):
    """save_fig writes SAVE_FP/<subdir>/<name>.pdf, creating the folder."""

    ## point SAVE_FP at a temporary folder
    monkeypatch.setenv("SAVE_FP", str(tmp_path))

    ## save a small figure
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    ## save it to a subfolder that doesn't exist yet
    fp = src.plot.save_fig(fig, "test-fig", subdir="figs")

    ## free the figure's memory
    plt.close(fig)

    ## the file exists where expected and is a PDF
    assert fp == tmp_path / "figs" / "test-fig.pdf"
    assert fp.read_bytes()[:4] == b"%PDF"


def test_save_fig_png(tmp_path, monkeypatch):
    """With png=True, save_fig also writes <name>.png next to the PDF."""

    ## point SAVE_FP at a temporary folder
    monkeypatch.setenv("SAVE_FP", str(tmp_path))

    ## save a small figure, with the PNG copy
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fp = src.plot.save_fig(fig, "test-fig", subdir="a/b", png=True)

    ## free the figure's memory
    plt.close(fig)

    ## the PDF is returned; the PNG sits next to it and is a PNG
    assert fp == tmp_path / "a" / "b" / "test-fig.pdf"
    assert fp.with_suffix(".png").read_bytes()[:4] == b"\x89PNG"


def test_sample_cmap():
    """sample_cmap returns n colors from the colormap at evenly spaced positions."""

    ## three colors from cmocean's amp, from 0.3 to 0.9
    colors = src.plot.sample_cmap("cmo.amp", 3, start=0.3, stop=0.9)

    ## the colormap at 0.3, 0.6, 0.9
    expected = []
    for x in [0.3, 0.6, 0.9]:
        expected.append(plt.get_cmap("cmo.amp")(x))

    ## same colors, in order
    assert len(colors) == 3
    np.testing.assert_allclose(colors, expected)


def test_plot_member_range():
    """plot_member_range draws one dashed line per quantile, at the quantile."""

    ## 11 members whose values are 0, 1, ..., 10 in each of two windows
    x = xr.DataArray(
        np.tile(np.arange(11.0), (2, 1)).T,
        coords=dict(member=np.arange(11), year=[1870, 1880]),
    )

    ## draw the 10th and 90th percentiles
    fig, ax = plt.subplots()
    src.plot.plot_member_range(ax, x, "k", quantiles=(0.1, 0.9))

    ## two lines
    lines = ax.get_lines()
    assert len(lines) == 2

    ## at 1 and 9 in both windows, dashed
    np.testing.assert_allclose(lines[0].get_ydata(), [1, 1])
    np.testing.assert_allclose(lines[1].get_ydata(), [9, 9])
    assert lines[0].get_linestyle() == "--"

    ## free the figure's memory
    plt.close(fig)


def test_plot_season_window_scatter_panels():
    """
    plot_season_window_scatter: one panel per season and window, and the slope
    printed in each panel matches y = 2x.
    """

    ## monthly data for 2 members, 1850-1909 (enough for windows on 1870 and 1880)
    rng = np.random.default_rng(0)
    time = xr.date_range("1850-01-01", periods=720, freq="MS", use_cftime=True)
    x = xr.DataArray(
        rng.standard_normal((2, 720)), coords=dict(member=[0, 1], time=time)
    )

    ## y exactly twice x, so every panel's slope is 2
    y = 2 * x

    ## two seasons x two windows
    seasons = dict(DJF=12, JJA=6)
    fig = src.plot.plot_season_window_scatter(
        x, y, "x", "y", np.arange(-3, 3.5, 0.5), seasons, [1870, 1880], min_count=5
    )

    ## 4 panels, each with the slope 2 in its text
    axs = fig.get_axes()
    assert len(axs) == 4
    for ax in axs:
        assert "slope = 2.00" in ax.texts[0].get_text()

    ## free the figure's memory
    plt.close(fig)
