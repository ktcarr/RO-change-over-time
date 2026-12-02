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
    # Cloud shortwave effect regressed on the low, mid and high cloud fractions (CESM2)

    Issue #3 (cloud feedback analysis). How much shortwave each cloud level blocks
    per % of cloud fraction over Niño 3, in each window and calendar month, as a
    first step towards splitting $\alpha_\text{cloud}$ into the contributions of
    each level. This script shows only the diagnostics of the regression (fit,
    collinearity, stability); the split comes after we've looked at them.

    - **Response**: the surface shortwave cloud effect `swcre = fsns - fsnsc`
      (W m$^{-2}$, positive into the ocean, so negative when clouds block sunlight),
      averaged over Niño 3 (5°S-5°N, 150°W-90°W), anomalies from the ensemble mean.
    - **Predictors**: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` over Niño 3, in %
      (percentage points of cloud fraction), anomalies from the ensemble mean.
      Each counts only the cloud within its own pressure band, so they overlap and
      don't add up to the total cover.
    - **Centering**: each window's mean is removed for each calendar month (over
      members and years), for all variables, as in the other cloud feedback scripts.
    - **Regression**: in each window and calendar month, pooling the 100 members and
      40 years (4000 samples), $\text{swcre} = k_\text{low} C_\text{low} +
      k_\text{mid} C_\text{mid} + k_\text{high} C_\text{high}$ (least squares, no
      intercept; `src.stats.regress_by_month`). $k$ (W m$^{-2}$ %$^{-1}$): the
      change in surface shortwave per % of that level's cloud, the others held
      fixed; expected negative.
    - **Diagnostics**:
        - $R^2$: fraction of swcre's variance explained by the three fractions.
        - Correlation between each pair of fractions, and the variance inflation
          factor (VIF) of each (`src.stats.get_vif_by_month`): 1 means unrelated to
          the other two; above ~5-10, its $k$ is poorly determined and only
          combinations of the $k$'s are meaningful.
        - Stability: the same regression on members 0-49 and on members 50-99. If
          the halves disagree, the split between levels is not robust.

    **Inputs** (under `DATA_FP/cesm`): `consolidated/cldfrac_anom.nc` (cloud
    fractions), `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/swcre_regression_over_time.pdf`,
    `SAVE_FP/cloud_feedback/figs/swcre_regression_over_time_jun-dec.pdf`,
    `SAVE_FP/cloud_feedback/figs/swcre_regression_by_month.pdf` (and `.png`).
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

    ## this project's modules: data loading, plotting, RO windows
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Settings
    """
    )
    return


@app.cell
def _(src):
    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## season of the seasonal over-time figure: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows shown in the by-month figure
    YEARS = [1870, 2010, 2080]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## display names of the cloud fractions
    LABELS = dict(cldlow="Low", cldmed="Mid", cldhgh="High")

    ## one color per cloud level, dark (low) to light (high), from cmocean's
    ## dense_r, as in cloud_climatology.py
    LEVEL_COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )

    ## pairs of cloud levels for the correlations, and their line styles
    PAIRS = [("cldlow", "cldmed"), ("cldlow", "cldhgh"), ("cldmed", "cldhgh")]
    PAIR_STYLES = ["-", "--", ":"]

    ## the two halves of the ensemble, for the stability check
    HALVES = [slice(0, 50), slice(50, 100)]

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]
    return (
        HALVES,
        LABELS,
        LEVEL_COLORS,
        PAIRS,
        PAIR_STYLES,
        REMOVE_MEDIAN,
        SEASON,
        XLINES,
        XTICKS,
        YEARS,
        YEAR_COLORS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Load and prepare the data
    """
    )
    return


@app.cell
def _(REMOVE_MEDIAN, src, xr):
    ## response: cloud shortwave effect over Niño 3 (W m^-2), dims (member, time)
    _data = xr.Dataset()
    _data["swcre"] = src.data.load_F("swcre", region="3")

    ## predictors: cloud fractions over Niño 3, in % (0-100)
    for _v in src.data.CLOUD_VARNAMES:
        _data[_v] = 100 * src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); keep full windows
    _data = src.utils.get_windowed(
        _data, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    _data = _data.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month (over members, years)
    if REMOVE_MEDIAN:
        _center = _data.groupby("time.month").median(["time", "member"])
    else:
        _center = _data.groupby("time.month").mean(["time", "member"])

    ## remove it
    _data = (_data.groupby("time.month") - _center).load()

    ## response, and the predictors along one dim, dims (member, year, time, predictor)
    swcre = _data["swcre"]
    X = _data[src.data.CLOUD_VARNAMES].to_dataarray(dim="predictor")
    X = X.transpose("member", "year", "time", "predictor")
    return X, swcre


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Regression and diagnostics
    """
    )
    return


@app.cell
def _(HALVES, PAIRS, X, src, swcre, xr):
    ## coefficients k (W m^-2 %^-1), dims (year, month, predictor), and R^2, dims
    ## (year, month): all members
    k, r2 = src.stats.regress_by_month(X, swcre)

    ## the same on each half of the ensemble, dims (half, year, month, predictor)
    _k_halves = []
    for _half in HALVES:
        _k_half, _ = src.stats.regress_by_month(
            X.isel(member=_half), swcre.isel(member=_half)
        )
        _k_halves.append(_k_half)
    k_halves = xr.concat(_k_halves, dim="half")

    ## variance inflation factors, dims (year, month, predictor)
    vif = src.stats.get_vif_by_month(X)

    ## correlation of each pair of fractions in each window and month (pooling
    ## members and years), dims (pair, year, month)
    _corr = []
    for _a, _b in PAIRS:

        ## one correlation per month, each with dims (year,)
        _corr_m = []
        for _month in range(1, 13):
            _xa = src.stats.stack_month(X.sel(predictor=_a), _month)
            _xb = src.stats.stack_month(X.sel(predictor=_b), _month)
            _corr_m.append(xr.corr(_xa, _xb, dim="s"))

        ## stack the months, dims (year, month)
        _corr.append(xr.concat(_corr_m, dim="month").assign_coords(month=range(1, 13)))
    corr = xr.concat(_corr, dim="pair").transpose("pair", "year", "month")
    return corr, k, k_halves, r2, vif


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Over time

    Each quantity averaged over some calendar months (all 12, or June-December).
    Panels: $R^2$; the correlation between each pair of fractions; each fraction's
    VIF; and the coefficients $k$ (solid: all members; thin dashed: each half of the
    ensemble).
    """
    )
    return


@app.cell
def _(
    LABELS,
    LEVEL_COLORS,
    PAIRS,
    PAIR_STYLES,
    XLINES,
    XTICKS,
    corr,
    k,
    k_halves,
    plt,
    r2,
    src,
    vif,
):
    def plot_over_time(months):
        """
        Regression diagnostics over time, averaged over some calendar months.

        Args:
            - months (list of int): calendar months (1-12) to average over

        Returns:
            - fig (matplotlib Figure): 1 row x 4 panels (R^2, correlations, VIF, k)
        """

        ## mean over the chosen calendar months
        def mean_months(x):
            """
            Average over the chosen calendar months.

            Args:
                - x (xr.DataArray): dims include month

            Returns:
                - x_mean (xr.DataArray): without the month dim
            """
            return x.sel(month=months).mean("month")

        ## four panels side by side
        fig, axs = plt.subplots(1, 4, figsize=(10, 2.6), layout="constrained")

        ## R^2
        x = mean_months(r2)
        axs[0].plot(x.year, x, c="k")
        axs[0].set_title(r"$R^2$")

        ## full range of R^2, so the fit's quality reads at a glance
        axs[0].set_ylim(0, 1)

        ## correlations between pairs of fractions
        for (a, b), ls in zip(PAIRS, PAIR_STYLES):
            x = mean_months(corr.sel(pair=PAIRS.index((a, b))))
            axs[1].plot(x.year, x, c="k", ls=ls, label=f"{LABELS[a]}-{LABELS[b]}")

        ## zero line, title and legend
        axs[1].axhline(0, c="k", lw=0.8)
        axs[1].set_title("Correlation")
        axs[1].legend(fontsize="small")

        ## VIF of each fraction
        for v, color in LEVEL_COLORS.items():
            x = mean_months(vif.sel(predictor=v))
            axs[2].plot(x.year, x, c=color, label=LABELS[v])
        axs[2].set_title("VIF")
        axs[2].legend(fontsize="small")

        ## k of each fraction: all members, then each half (thin dashed)
        for v, color in LEVEL_COLORS.items():
            x = mean_months(k.sel(predictor=v))
            axs[3].plot(x.year, x, c=color, label=LABELS[v])
            for half in k_halves.half:
                x = mean_months(k_halves.sel(half=half, predictor=v))
                axs[3].plot(x.year, x, c=color, ls="--", lw=0.6)
        axs[3].axhline(0, c="k", lw=0.8)
        axs[3].set_title(r"$k$ (W m$^{-2}$ %$^{-1}$)")

        ## year ticks and the 2010 line
        src.utils.add_vticks(axs, xticks=XTICKS, xlines=XLINES)

        return fig

    return (plot_over_time,)


@app.cell
def _(plot_over_time, src):
    ## annual mean of the monthly values
    _fig = plot_over_time(list(range(1, 13)))
    src.plot.save_fig(
        _fig, "swcre_regression_over_time", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(SEASON, plot_over_time, src):
    ## June-December mean of the monthly values
    _fig = plot_over_time(SEASON)
    src.plot.save_fig(
        _fig,
        "swcre_regression_over_time_jun-dec",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## By calendar month

    $R^2$ and the coefficients $k$ by calendar month, in three windows (solid: all
    members; thin dashed: each half of the ensemble).
    """
    )
    return


@app.cell
def _(LABELS, YEARS, YEAR_COLORS, k, k_halves, plt, r2, src):
    ## R^2, then one panel per cloud level
    _fig, _axs = plt.subplots(1, 4, figsize=(10, 2.6), layout="constrained")

    ## one curve per window
    for _y in YEARS:

        ## R^2
        _axs[0].plot(r2.month, r2.sel(year=_y), c=YEAR_COLORS[_y], label=_y)

        ## k of each level: all members, then each half (thin dashed)
        for _ax, _v in zip(_axs[1:], src.data.CLOUD_VARNAMES):
            _ax.plot(k.month, k.sel(year=_y, predictor=_v), c=YEAR_COLORS[_y])
            for _half in k_halves.half:
                _x = k_halves.sel(half=_half, year=_y, predictor=_v)
                _ax.plot(_x.month, _x, c=YEAR_COLORS[_y], ls="--", lw=0.6)

    ## titles and zero lines
    _axs[0].set_title(r"$R^2$")

    ## full range of R^2, so the fit's quality reads at a glance
    _axs[0].set_ylim(0, 1)
    for _ax, _v in zip(_axs[1:], src.data.CLOUD_VARNAMES):
        _ax.set_title(rf"$k$, {LABELS[_v].lower()} (W m$^{{-2}}$ %$^{{-1}}$)")
        _ax.axhline(0, c="k", lw=0.8)

    ## the k panels share y-limits
    src.utils.set_lims(_axs[1:])

    ## month ticks
    for _ax in _axs:
        _ax.set_xticks([1, 4, 7, 10])
        _ax.set_xlabel("Month")

    ## legend (windows)
    _axs[0].legend(fontsize="small")

    ## save
    src.plot.save_fig(
        _fig, "swcre_regression_by_month", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
