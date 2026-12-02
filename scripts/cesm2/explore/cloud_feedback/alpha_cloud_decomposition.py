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
    # α_cloud split into low, mid and high cloud contributions (CESM2)

    Issue #3 (cloud feedback analysis). The cloud part of ENSO's shortwave feedback
    over Niño 3, $\alpha_\text{cloud}$ (from `sw_clearsky_cloud.py`), split into the
    contributions of the low, mid and high cloud fractions, using the regression of
    `swcre_regression.py`.

    - **Regression** (as in `swcre_regression.py`): in each window and calendar
      month, pooling members and years, $\text{swcre} = \sum_i k_i C_i + r$, with
      $C_i$ the cloud fractions over Niño 3 (%), $k_i$ (W m$^{-2}$ %$^{-1}$) fixed
      within each window and month, and $r$ the residual (what the three fractions
      don't explain: e.g. cloud thickness, overlap between bands).
    - **Contributions**: each part ($k_i C_i$ for each level, and $r$) converted to
      the warming rate of a 50 m mixed layer and fitted on $T$ exactly as
      $\alpha_\text{cloud}$ is (`src.ro.fit_alpha`, cubic, each window and calendar
      month). The fit is linear in the response, so the contributions add up to
      $\alpha_\text{cloud}$ exactly, for each coefficient. Since $k_i$ is fixed
      within each fit, the contribution of level $i$ is $-k_i c_i$ (times the unit
      conversion), with $c_i$ the cloud response of `cloud_response.py`.
    - **Signs**: positive damps $T$ (as $\alpha$). Low cloud decreases over warm
      water ($c < 0$) and $k < 0$, so its linear contribution is negative
      (amplifying).
    - **Fixed $k$**: the same contributions with $k_i$ held at its 1870 value (for
      each calendar month), so that only the cloud response $c_i$ changes over time.
      The gap between the two shows how much of a level's change comes from the
      shortwave blocked per % of its cloud changing.
    - **Units**: linear coefficients $\alpha_1$ in yr$^{-1}$, quadratic $\alpha_2$
      in K$^{-1}$ yr$^{-1}$, as in the other cloud feedback figures.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_over_time.pdf`,
    `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_by_month.pdf` (and
    `.png`).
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

    ## this project's modules: data loading, plotting, RO data and feedback fits
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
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
def _(src):
    ## mixed-layer depth (m) for converting fluxes to warming rates
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## seasons of the over-time figure: all months, and June-December
    SEASONS = {"Annual": list(range(1, 13)), "Jun-Dec": [6, 7, 8, 9, 10, 11, 12]}

    ## windows shown in the by-month figure; the first is the reference for fixed k
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## display names of the parts
    LABELS = dict(
        total=r"$\alpha_\text{cloud}$",
        cldlow="Low",
        cldmed="Mid",
        cldhgh="High",
        resid="Residual",
    )

    ## colors: magenta for the total, so it stands out from the near-black low
    ## cloud ("magenta", not "m": seaborn's palette remaps "m" to pink);
    ## cmocean's dense_r for the levels (as in cloud_climatology.py); grey for
    ## the residual
    COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )
    COLORS["total"] = "magenta"
    COLORS["resid"] = "0.6"

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]
    return (
        COLORS,
        H_ML,
        LABELS,
        REF_YEAR,
        REMOVE_MEDIAN,
        SEASONS,
        XLINES,
        XTICKS,
        YEARS,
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
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


@app.cell
def _(REMOVE_MEDIAN, src, xr):
    ## cloud shortwave effect over Niño 3 (W m^-2), dims (member, time)
    obs = xr.Dataset()
    obs["swcre"] = src.data.load_F("swcre", region="3")

    ## cloud fractions over Niño 3, in % (0-100)
    for _v in src.data.CLOUD_VARNAMES:
        obs[_v] = 100 * src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); keep full windows
    obs = src.utils.get_windowed(
        obs, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    obs = obs.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month (over members, years)
    if REMOVE_MEDIAN:
        _center = obs.groupby("time.month").median(["time", "member"])
    else:
        _center = obs.groupby("time.month").mean(["time", "member"])

    ## remove it
    obs = (obs.groupby("time.month") - _center).load()
    return (obs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Regression and the parts of swcre
    """
    )
    return


@app.cell
def _(REF_YEAR, obs, src):
    ## predictors along one dim, dims (member, year, time, predictor)
    _X = obs[src.data.CLOUD_VARNAMES].to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")

    ## coefficients k (W m^-2 %^-1), dims (year, month, predictor)
    k, _ = src.stats.regress_by_month(_X, obs["swcre"])

    ## the same held at the reference window, dims (month, predictor)
    k_ref = k.sel(year=REF_YEAR, drop=True)

    ## parts of swcre (W m^-2), dims (member, year, time): k_i C_i for each level,
    ## with k for the sample's window and calendar month
    parts = dict()
    parts_ref = dict()
    for _v in src.data.CLOUD_VARNAMES:
        _C = obs[_v].groupby("time.month")
        parts[_v] = (_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

        ## the same with k at the reference window (same k in every window)
        parts_ref[_v] = (_C * k_ref.sel(predictor=_v)).drop_vars(["month", "predictor"])

    ## residual: what the three levels don't explain
    parts["resid"] = obs["swcre"]
    for _v in src.data.CLOUD_VARNAMES:
        parts["resid"] = parts["resid"] - parts[_v]

    ## and the total
    parts["total"] = obs["swcre"]
    return parts, parts_ref


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Fit each part on T

    As for $\alpha_\text{cloud}$: the warming rate of the mixed layer,
    non-dimensional (divided by $T_\text{scale}$), fitted with `fit_alpha` (positive
    damps $T$). The sum of the parts should equal the total to rounding error.
    """
    )
    return


@app.cell
def _(H_ML, T_scale, data, np, parts, parts_ref, src, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    def fit_part(F):
        """
        Feedback coefficients of one part of the cloud shortwave effect, as for
        alpha_cloud.

        Args:
            - F (xr.DataArray): flux (W m^-2, positive into the ocean), dims
              (member, year, time)

        Returns:
            - alpha (xr.DataArray): alpha_1 (yr^-1), alpha_2 (K^-1 yr^-1), alpha_3
              (K^-2 yr^-1), dims (year, cycle, param)
        """

        ## non-dimensional warming rate of the mixed layer, as in load_ro_flux_data
        Q = src.data.flux_to_tendency(F, H=H_ML) / T_scale

        ## cubic fit on non-dimensional T (minus the coefficients)
        alpha = src.ro.fit_alpha(data["T_3"], Q, cycle=cycle)

        ## per kelvin: divide the n-th power's coefficient by T_scale^(n-1)
        scale = xr.DataArray(
            [1.0, T_scale, T_scale**2], coords=dict(param=alpha.param.values)
        )
        return alpha / scale

    ## each part (levels, residual, total), and the levels with k at the reference
    alpha = xr.Dataset()
    for _name, _F in parts.items():
        alpha[_name] = fit_part(_F)

    ## the levels with k held at the reference window
    alpha_ref = xr.Dataset()
    for _name, _F in parts_ref.items():
        alpha_ref[_name] = fit_part(_F)

    ## check: the parts add up to the total
    _sum = alpha["cldlow"] + alpha["cldmed"] + alpha["cldhgh"] + alpha["resid"]
    print("max |sum of parts - total|:", float(abs(_sum - alpha["total"]).max()))
    return alpha, alpha_ref


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Over time

    Linear (top) and quadratic (bottom) coefficients, averaged over the calendar
    months of each season (columns). Solid: the parts; dashed: each level's part
    with $k$ held at 1870.
    """
    )
    return


@app.cell
def _(COLORS, LABELS, SEASONS, XLINES, XTICKS, alpha, alpha_ref, plt, src):
    ## one row per coefficient, one column per season
    _fig, _axs = plt.subplots(
        2, 2, figsize=(7, 5), sharex=True, sharey="row", layout="constrained"
    )

    ## row labels
    _ylabels = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## loop over rows (coefficients) and columns (seasons)
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, (_season, _months) in enumerate(SEASONS.items()):
            _ax = _axs[_i, _j]

            ## each part, averaged over the season's months, dims (year,)
            for _name in LABELS:
                _x = alpha[_name].sel(param=_param, cycle=_months).mean("cycle")
                _ax.plot(_x.year, _x, c=COLORS[_name], label=LABELS[_name])

            ## each level with k at the reference window (dashed)
            for _name in src.data.CLOUD_VARNAMES:
                _x = alpha_ref[_name].sel(param=_param, cycle=_months).mean("cycle")
                _ax.plot(_x.year, _x, c=COLORS[_name], ls="--", lw=1)

            ## zero line; season as the column title
            _ax.axhline(0, ls="--", c="k", lw=0.8)
            if _i == 0:
                _ax.set_title(_season)

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_param])

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)

    ## legend outside, to the right of the top row
    _axs[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")

    ## save
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_over_time",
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

    Linear (top) and quadratic (bottom) coefficients by calendar month, in three
    windows (columns).
    """
    )
    return


@app.cell
def _(COLORS, LABELS, YEARS, alpha, plt, src):
    ## one row per coefficient, one column per window
    _fig, _axs = plt.subplots(
        2, 3, figsize=(8.5, 5), sharex=True, sharey="row", layout="constrained"
    )

    ## row labels
    _ylabels = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## loop over rows (coefficients) and columns (windows)
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## each part by calendar month
            for _name in LABELS:
                _x = alpha[_name].sel(param=_param, year=_y)
                _ax.plot(_x.cycle, _x, c=COLORS[_name], label=LABELS[_name])

            ## zero line; window as the column title
            _ax.axhline(0, ls="--", c="k", lw=0.8)
            if _i == 0:
                _ax.set_title(_y)

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_param])

    ## month ticks and labels on the bottom row
    for _ax in _axs[1]:
        _ax.set_xticks([1, 4, 7, 10])
        _ax.set_xlabel("Month")

    ## legend outside, to the right of the top row
    _axs[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")

    ## save
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_by_month",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
