import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cloud fraction against ENSO's SST anomaly: scatter (CESM2)

    Issue #3 (cloud feedback analysis). Reproduces slide 23 ("Cloud fraction &
    ENSO") of the Jul 16 group meeting (made in `scripts/cesm2/alpha-over-time.py`,
    "Scatter" cells), with a best fit added to each panel.

    - **Cloud fraction** $C$: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (0-1; "vertically
      integrated" cloud within each level's pressure band only), averaged over
      Niño 3 (5°S-5°N, 150°W-90°W). **Total** cloud fraction: the forced (ensemble
      mean) part plus the anomaly, as on the slide (not the anomaly used in the
      fits of `cloud_response.py`).
    - **$T_3$** (K): the Niño 3 SST anomaly (ensemble mean removed), in kelvin.
    - **Points**: every member (100) and year of the 40-year window, in December
      only (as on the slide), so 4000 points per panel. Windows centered on 1870,
      2010 and 2080, as in the other cloud feedback figures.
    - **High\***: high cloud minus the part that follows mid cloud,
      $C_\text{high} - b'\,(C_\text{mid} - \overline{C}_\text{mid})$ (keeping
      high cloud's mean; overbar: the window's December mean), as in
      `alpha_cloud_decomposition.py`; $b'$ is the slope of high on mid cloud
      anomalies (ensemble mean removed, centered on the window's December mean),
      fitted in each window over all members and years. (Earlier versions showed
      Mid\*, mid cloud minus the part that follows high cloud.)
    - **Best fit**: least-squares cubic $C = b_0 + b_1 T_3 + b_2 T_3^2 + b_3 T_3^3$
      for each panel, pooling members and years (the same polynomial order as the
      RO fits, with an intercept because $C$ is the total fraction).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_{forced,anom}.nc` (cloud fractions).

    **Output**: `SAVE_FP/cloud_feedback/figs/cloud_scatter.pdf` (and `.png`).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Imports
    """)
    return


@app.cell
def _():
    ## arrays and labelled arrays
    import numpy as np
    import xarray as xr

    ## plotting and plotting style
    import matplotlib.pyplot as plt
    import seaborn as sns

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
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell
def _(src):
    ## calendar month of the points: December, as on the slide
    MONTH = 12

    ## windows shown, one per row
    YEARS = [1870, 2010, 2080]

    ## display names of the cloud fractions, one per column; High* is high cloud
    ## minus the part that follows mid cloud
    LABELS = dict(
        cldlow="Low cloud",
        cldmed="Mid cloud",
        cldhgh="High cloud",
        cldhgh_star="High*",
    )

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## polynomial order of the best fit (cubic, as in the RO fits)
    FIT_ORDER = 3
    return FIT_ORDER, LABELS, MONTH, YEARS, YEAR_COLORS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and prepare the data
    """)
    return


@app.cell
def _(src, xr):
    ## total cloud fraction over Niño 3 (0-1), dims (member, time)
    cloud = xr.Dataset()

    ## and the anomaly alone (ensemble mean removed), for the slope b' of High*
    cloud_anom = xr.Dataset()

    ## EOF scores and patterns of the forced part and the anomalies
    _forced, _anom = src.data.load_eofs(src.data.CLOUD_VARNAMES)

    ## for each cloud level, reconstruct both parts over Niño 3 and add them
    for _v in src.data.CLOUD_VARNAMES:

        ## forced part (ensemble mean), dims (time)
        _f = src.utils.reconstruct_wrapper(
            _forced[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## anomaly from the ensemble mean, dims (member, time)
        _a = src.utils.reconstruct_wrapper(
            _anom[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## total, broadcast over members
        cloud[_v] = _f[_v] + _a[_v]

        ## anomaly
        cloud_anom[_v] = _a[_v]
    return cloud, cloud_anom


@app.cell
def _(MONTH, cloud, cloud_anom, src, xr):
    ## Niño 3 SST anomaly (K; ensemble mean removed), dims (member, time)
    _T = src.utils.load_cesm_indices()["T_3"]

    ## anomalies renamed with an "_anom" suffix, so they can sit next to the totals
    _anom = cloud_anom.rename({_v: f"{_v}_anom" for _v in cloud_anom})

    ## T, the total cloud fractions and the anomalies together, dims (member, time)
    windowed = xr.merge([_T, cloud, _anom])

    ## cut into the RO windows, dims (member, year, time); keep full windows
    windowed = src.utils.get_windowed(
        windowed, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    windowed = windowed.sel(year=slice(None, src.ro.LAST_YEAR))

    ## keep the chosen calendar month only, and load into memory
    windowed = windowed.sel(time=windowed.time.dt.month == MONTH).load()

    ## mid and high cloud anomalies, centered on each window's mean (as in the fits)
    _mid = windowed["cldmed_anom"] - windowed["cldmed_anom"].mean(["member", "time"])
    _high = windowed["cldhgh_anom"] - windowed["cldhgh_anom"].mean(["member", "time"])

    ## slope b' of high on mid cloud in each window (no intercept), dims (year,)
    b = (_high * _mid).sum(["member", "time"]) / (_mid**2).sum(["member", "time"])
    print(
        "b' (December), 1870/2010/2080:",
        b.sel(year=[1870, 2010, 2080]).values.round(3),
    )

    ## mid cloud's departure from its window mean (total fraction)
    _mid_dev = windowed["cldmed"] - windowed["cldmed"].mean(["member", "time"])

    ## High*: total high cloud minus b' times that departure, so it keeps high
    ## cloud's mean (the decomposition uses anomalies only, so the mean doesn't
    ## matter there), dims (member, year, time)
    windowed["cldhgh_star"] = windowed["cldhgh"] - b * _mid_dev
    return (windowed,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Best fits

    One cubic per window and cloud level, pooling members and years. The
    coefficients $b_0, \dots, b_3$ are printed below (fraction, per K, per K$^2$,
    per K$^3$).
    """)
    return


@app.cell
def _(FIT_ORDER, LABELS, YEARS, np, windowed):
    ## polynomial coefficients, highest power first (np.polyfit's order),
    ## keyed by (window, cloud level)
    fits = dict()

    ## loop over windows and cloud levels
    for _y in YEARS:
        for _v in LABELS:

            ## all members and years of this window, flattened to 1-D
            _x = windowed["T_3"].sel(year=_y).values.ravel()
            _c = windowed[_v].sel(year=_y).values.ravel()

            ## least-squares cubic
            fits[(_y, _v)] = np.polyfit(_x, _c, deg=FIT_ORDER)

            ## print lowest power first: b0, b1, b2, b3
            print(_y, _v, np.round(fits[(_y, _v)][::-1], 4))
    return (fits,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure

    Rows: windows; columns: cloud levels, then High*. Dots: each member and year (December);
    line: the cubic fit, drawn over the range of $T_3$ in that window.
    """)
    return


@app.cell
def _(LABELS, YEARS, YEAR_COLORS, fits, np, plt, src, windowed):
    ## one row per window, one column per cloud level, shared axes
    fig, axs = plt.subplots(
        3, 4, figsize=(8.5, 6), sharex=True, sharey=True, layout="constrained"
    )

    ## loop over windows (rows) and cloud levels (columns)
    for _i, _y in enumerate(YEARS):
        for _j, _v in enumerate(LABELS):
            _ax = axs[_i, _j]

            ## points of this window
            _x = windowed["T_3"].sel(year=_y)
            _c = windowed[_v].sel(year=_y)

            ## scatter, small and slightly transparent (4000 points)
            _ax.scatter(_x, _c, s=3, alpha=0.4, color=YEAR_COLORS[_y], lw=0)

            ## fit, over the range of T in this window
            _xfit = np.linspace(_x.min().item(), _x.max().item(), 100)
            _ax.plot(_xfit, np.polyval(fits[(_y, _v)], _xfit), c="k", lw=1.5)

            ## zero lines
            _ax.axhline(0, ls="--", c="k", lw=0.8)
            _ax.axvline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row
            if _i == 0:
                _ax.set_title(LABELS[_v])

            ## x-label on the bottom row
            if _i == 2:
                _ax.set_xlabel(r"$T_3$ (K)")

        ## y-label and window label on the left column
        axs[_i, 0].set_ylabel(f"{_y}\nCloud fraction")

    ## ticks
    axs[0, 0].set_xticks([-3, 0, 3])
    axs[0, 0].set_yticks([0, 0.4, 0.8])

    ## save PDF and PNG
    src.plot.save_fig(fig, "cloud_scatter", subdir="cloud_feedback/figs", png=True)
    fig
    return


if __name__ == "__main__":
    app.run()
