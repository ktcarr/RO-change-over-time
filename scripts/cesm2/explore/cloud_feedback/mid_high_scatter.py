import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Mid cloud against high cloud over Niño 3 (CESM2)

    Issue #3 (cloud feedback analysis). Mid\* removes from mid cloud the part that
    follows high cloud *linearly* ($C_\text{mid} - b\,C_\text{high}$). Cloud
    fractions are bounded by 0 and 1, so the dependence may bend near the bounds.
    This scatter of the total fractions is a first look at whether it does.

    - **Cloud fraction**: CAM's `CLDMED`, `CLDHGH` (0-1), averaged over Niño 3,
      **total**: the forced (ensemble mean) part plus the anomaly (as in
      `cloud_scatter.py`), so the bounds are where they are.
    - **Points**: every member (100) and year of the 40-year window. Top row:
      December only. Bottom row: June-December pooled (the season of
      `cloud_response.py`; mixes the months' different means). Colored by the
      Niño 3 SST anomaly $T_3$ (K).
    - **Binned mean** (black dots): mean mid cloud in bins of high cloud (0.02
      wide, bins with at least 50 points).
    - **Linear removal** (black line): what Mid\* assumes, the window mean plus
      $b$ times high cloud's departure from its mean, with $b$ the slope of mid on
      high cloud anomalies (no intercept; ensemble mean and the window's mean for
      each calendar month removed), as in `cloud_response.py` (for June-December:
      the mean of the monthly slopes, around the pooled mean).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_{forced,anom}.nc` (cloud fractions).

    **Output**: `SAVE_FP/cloud_feedback/figs/mid_high_scatter.pdf` (and `.png`).
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Imports
    """
    )
    return


@app.cell
def _():
    ## arrays and labelled arrays
    import numpy as np
    import xarray as xr

    ## plotting and plotting style
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## cmocean colormaps (registers "cmo.*" names with matplotlib)
    import cmocean

    ## this project's modules: data loading, plotting, RO windows
    import src.data
    import src.plot
    import src.ro

    ## older general utilities (indices, windows, EOF reconstruction, Niño 3 average)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Settings
    """
    )
    return


@app.cell
def _():
    ## windows shown, one per column
    YEARS = [1870, 2010, 2080]

    ## rows: December alone, and June-December pooled
    ROWS = dict(dec=[12], jun_dec=[6, 7, 8, 9, 10, 11, 12])
    ROW_LABELS = dict(dec="December", jun_dec="Jun-Dec")

    ## bins of high cloud for the binned mean (fraction), and the fewest points
    ## a bin needs to be shown
    BIN_WIDTH = 0.02
    MIN_COUNT = 50

    ## color limit for T_3 (K), symmetric about 0
    T_LIM = 3
    return BIN_WIDTH, MIN_COUNT, ROWS, ROW_LABELS, T_LIM, YEARS


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Load and prepare the data
    """
    )
    return


@app.cell
def _(src, xr):
    ## EOF scores and patterns of the forced part and the anomalies
    _forced, _anom = src.data.load_eofs(["cldmed", "cldhgh"])

    ## total and anomaly cloud fractions over Niño 3 (0-1), dims (member, time)
    _data = xr.Dataset()
    for _v in ["cldmed", "cldhgh"]:
        ## forced part (ensemble mean), dims (time)
        _f = src.utils.reconstruct_wrapper(
            _forced[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## anomaly from the ensemble mean, dims (member, time)
        _a = src.utils.reconstruct_wrapper(
            _anom[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## total (broadcast over members) and anomaly
        _data[_v] = _f[_v] + _a[_v]
        _data[_v + "_anom"] = _a[_v]

    ## Niño 3 SST anomaly (K), dims (member, time)
    _data["T_3"] = src.utils.load_cesm_indices()["T_3"]

    ## cut into the RO windows, dims (member, year, time); keep full windows
    windowed = src.utils.get_windowed(
        _data, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    windowed = windowed.sel(year=slice(None, src.ro.LAST_YEAR)).load()
    return (windowed,)


@app.cell
def _(windowed):
    ## anomalies centered on each window's mean for each calendar month (over
    ## members and years), as in cloud_response.py
    _anom = windowed[["cldmed_anom", "cldhgh_anom"]]
    _anom = _anom.groupby("time.month") - _anom.groupby("time.month").mean(
        ["time", "member"]
    )

    ## slope of mid on high cloud (no intercept), each window and calendar month,
    ## dims (year, month)
    _xy = (_anom["cldmed_anom"] * _anom["cldhgh_anom"]).groupby("time.month")
    _xx = (_anom["cldhgh_anom"] ** 2).groupby("time.month")
    b = _xy.sum(["member", "time"]) / _xx.sum(["member", "time"])
    return (b,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Figure
    """
    )
    return


@app.cell
def _(
    BIN_WIDTH,
    MIN_COUNT,
    ROWS,
    ROW_LABELS,
    T_LIM,
    YEARS,
    b,
    np,
    plt,
    src,
    windowed,
):
    ## one row per set of months, one column per window
    _fig, _axs = plt.subplots(
        len(ROWS), len(YEARS), figsize=(8, 5.5), layout="constrained"
    )

    ## bin edges of high cloud
    _edges = np.arange(0, 1 + BIN_WIDTH, BIN_WIDTH)

    for _i, (_row, _months) in enumerate(ROWS.items()):
        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## this window's points in these months
            _w = windowed.sel(year=_y)
            _w = _w.sel(time=_w.time.dt.month.isin(_months))

            ## flattened over members and times
            _high = _w["cldhgh"].values.ravel()
            _mid = _w["cldmed"].values.ravel()
            _T = _w["T_3"].values.ravel()

            ## scatter, colored by T_3 (rasterized: tens of thousands of points)
            _sc = _ax.scatter(
                _high,
                _mid,
                c=_T,
                s=0.3,
                linewidths=0,
                cmap="cmo.balance",
                vmin=-T_LIM,
                vmax=T_LIM,
                rasterized=True,
            )

            ## binned mean of mid cloud in bins of high cloud
            _idx = np.digitize(_high, _edges)
            _centers = []
            _means = []
            for _k in np.unique(_idx):
                ## points in this bin; show only well-populated bins
                _in = _idx == _k
                if _in.sum() >= MIN_COUNT:
                    _centers.append(_high[_in].mean())
                    _means.append(_mid[_in].mean())
            _ax.plot(_centers, _means, "o", c="k", mec="w", mew=0.5, ms=4)

            ## linear removal: pooled mean plus b times high cloud's departure,
            ## b averaged over the months
            _b = float(b.sel(year=_y, month=_months).mean())
            _x = np.array([_high.min(), _high.max()])
            _ax.plot(_x, _mid.mean() + _b * (_x - _high.mean()), c="k", lw=1.2)

            ## the slope in the corner
            _ax.text(0.05, 0.92, f"b = {_b:.2f}", transform=_ax.transAxes, va="top")

            ## titles on the top row, x-label on the bottom row
            if _i == 0:
                _ax.set_title(str(_y))
            else:
                _ax.set_xlabel("High cloud fraction")

        ## row label
        _axs[_i, 0].set_ylabel(ROW_LABELS[_row] + "\nMid cloud fraction")

    ## same axes everywhere, starting at 0 to show the lower bound
    for _ax in _axs.ravel():
        _ax.set_xlim(0, None)
        _ax.set_ylim(0, None)
    src.utils.set_lims(_axs.ravel())

    ## colorbar: T_3
    _fig.colorbar(_sc, ax=_axs, label=r"$T_3$ (K)", shrink=0.6)

    ## save PDF and PNG
    src.plot.save_fig(_fig, "mid_high_scatter", subdir="cloud_feedback/figs", png=True)
    _fig
    return


if __name__ == "__main__":
    app.run()
