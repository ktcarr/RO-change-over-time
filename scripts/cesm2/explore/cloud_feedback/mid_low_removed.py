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
    # Mid cloud with low cloud removed as well (CESM2)

    Issue #3 (cloud feedback analysis). In `cloud_response.py`, most of the rise
    after 2010 in the June-December asymmetry $\alpha_2$ of $\alpha_\text{cloud}$
    is carried by Mid\* ($C_\text{mid} - b\,C_\text{high}$). Here mid cloud also
    loses the part that follows low cloud, and we check how the attribution
    changes.

    - **Mid\*** (as in `cloud_response.py`): $C_\text{mid} - b_h C_\text{high}$,
      $b_h$ the least-squares slope (no intercept) of mid on high cloud.
    - **Mid\*\***: $C_\text{mid} - b_h' C_\text{high} - b_l' C_\text{low}$, with
      $b_h'$, $b_l'$ from the multiple regression of mid on high and low cloud,
      so Mid\*\* is uncorrelated with both.
    - Both slopes are fitted in each window and calendar month, pooling members
      and years, on the Niño 3 averages, centered on each window's mean for each
      calendar month (as in `cloud_response.py`).
    - **Each level's part** $\alpha^*_i$: $-k_i C_i$ as a warming rate, fitted on
      $T$ like $\alpha_\text{cloud}$, with $k$ from the regression of $-$swcre on
      (low, mid version, high) in each window and calendar month (as in
      `cloud_response.py`). **Residual**: swcre minus the three parts, fitted the
      same way; the four add up to $\alpha_\text{cloud}$.
    - Low, Mid\* and high span the same space as low, Mid\*\* and high, so the
      regression's fit, and so the residual, is the same in both versions: only
      the split among the three levels changes. $k_\text{mid}$ is the same too;
      low cloud's $k$ becomes $k_\text{low} + k_\text{mid} b_l'$, and high
      cloud's $k_\text{high} + k_\text{mid} b_h'$.
    - Ensemble fits only (no member ranges, for this first comparison).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output** (`.pdf` and `.png`, in `SAVE_FP/cloud_feedback/figs/`):
    `mid_low_removed_alpha` (each part's change since 1870, both versions) and
    `mid_low_removed_b` (the slopes over time).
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

    ## this project's modules: data loading, plotting, RO data and feedback fits
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month (b, k)
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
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
def _():
    ## mixed-layer depth (m) for converting the cloud shortwave effect to a
    ## warming rate
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## season averaged: June-December, as in cloud_response.py
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## reference window for the changes over time
    YEAR0 = 1870

    ## windows printed in the summary
    YEARS = [1870, 2010, 2080]

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## the two versions of mid cloud: names and line colors
    VERSIONS = dict(mid_star="Mid*", mid_2star="Mid**")
    VERSION_COLORS = dict(mid_star="k", mid_2star="C1")

    ## the parts of alpha_cloud: names
    PARTS = dict(
        cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High cloud", resid="Residual"
    )
    return (
        H_ML,
        PARTS,
        REMOVE_MEDIAN,
        SEASON,
        VERSIONS,
        VERSION_COLORS,
        XLINES,
        XTICKS,
        YEAR0,
        YEARS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and prepare the data
    """)
    return


@app.cell
def _(H_ML, REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)

    ## cloud shortwave effect as a non-dimensional warming rate (yr^-1), windowed
    ## and centered like T, dims (member, year, time)
    _Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=["swcre"], H=H_ML, remove_median=REMOVE_MEDIAN
    )
    swcre = _Q["swcre"].load()
    return T_scale, data, swcre


@app.cell
def _(REMOVE_MEDIAN, src, xr):
    ## cloud fraction anomalies over Niño 3 (0-1), dims (member, time)
    cloud = xr.Dataset()
    for _v in src.data.CLOUD_VARNAMES:
        cloud[_v] = src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); keep full windows
    cloud = src.utils.get_windowed(
        cloud, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    cloud = cloud.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month, over members and
    ## years
    if REMOVE_MEDIAN:
        _center = cloud.groupby("time.month").median(["time", "member"])
    else:
        _center = cloud.groupby("time.month").mean(["time", "member"])

    ## remove it
    cloud = (cloud.groupby("time.month") - _center).load()
    return (cloud,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The two versions of mid cloud
    """)
    return


@app.cell
def _(cloud, src):
    ## Mid*: mid minus its slope on high cloud times high cloud, as in
    ## cloud_response.py; b_h dims (year, month)
    mid_star, b_h = src.stats.remove_regression_by_month(
        cloud["cldmed"], cloud["cldhgh"]
    )

    ## Mid**: multiple regression of mid on high and low cloud, dims
    ## (year, month, predictor)
    _X = cloud[["cldhgh", "cldlow"]].to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")
    b_2, _ = src.stats.regress_by_month(_X, cloud["cldmed"])

    ## the fitted part, sum_j b_j C_j, with each sample's window and calendar
    ## month, dims (member, year, time)
    _fit = (_X.groupby("time.month") * b_2).sum("predictor").drop_vars("month")

    ## remove it
    mid_2star = cloud["cldmed"] - _fit
    return b_2, b_h, mid_2star, mid_star


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit each part of $\alpha_\text{cloud}$
    """)
    return


@app.cell
def _(VERSIONS, cloud, data, mid_2star, mid_star, np, src, swcre, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## the mid cloud of each version
    _mids = dict(mid_star=mid_star, mid_2star=mid_2star)

    ## alpha_cloud itself (same in both versions), dims (year, cycle, param)
    alpha_cloud = src.ro.fit_alpha(data["T_3"], swcre, cycle=cycle)

    ## for each version: k, each part's coefficients, mid's response beta
    coef = dict()
    k = dict()
    beta_mid = dict()
    for _name in VERSIONS:
        ## the three fractions (%), with this version's mid cloud
        _C = cloud.assign(cldmed=_mids[_name]) * 100

        ## k: -swcre (warming rate) regressed on the fractions, dims
        ## (year, month, predictor); positive
        _X = _C.to_dataarray(dim="predictor")
        _X = _X.transpose("member", "year", "time", "predictor")
        k[_name], _ = src.stats.regress_by_month(_X, -swcre)

        ## each level's part of swcre, -k_i C_i, and the residual (swcre minus the
        ## three parts), dims (member, year, time)
        _parts = xr.Dataset()
        for _v in src.data.CLOUD_VARNAMES:
            _kC = (_C[_v].groupby("time.month") * k[_name].sel(predictor=_v)).drop_vars(
                ["month", "predictor"]
            )
            _parts[_v] = -_kC
        _parts["resid"] = swcre - _parts.to_dataarray(dim="part").sum("part")

        ## fit each part like the feedback (sign kept: positive damps T), dims
        ## (year, cycle, param)
        coef[_name] = xr.Dataset()
        for _p in _parts:
            coef[_name][_p] = src.ro.fit_alpha(data["T_3"], _parts[_p], cycle=cycle)

        ## mid cloud's response (fraction per unit T; sign flipped: positive is
        ## more cloud), dims (year, cycle, param)
        beta_mid[_name] = -src.ro.fit_alpha(
            data["T_3"], _C["cldmed"] / 100, cycle=cycle
        )
    return alpha_cloud, beta_mid, coef, k


@app.cell
def _(SEASON, T_scale, alpha_cloud, coef):
    def season_alpha(x, param):
        """
        June-December mean of one coefficient of a fitted feedback, per kelvin.

        Args:
            - x (xr.DataArray): fit coefficients (fit_alpha's sign), dims
              (year, cycle, param)
            - param (str): "T1" (linear) or "T2" (quadratic coefficient)

        Returns:
            - x_season (xr.DataArray): alpha_1 in yr^-1 or alpha_2 in K^-1 yr^-1,
              dims (year,)
        """

        ## the fit's T is non-dimensional (T_kelvin / T_scale): the quadratic
        ## coefficient gains one factor 1 / T_scale per kelvin; linear stays yr^-1
        if param == "T1":
            factor = 1.0
        else:
            factor = 1 / T_scale

        ## mean over the season's calendar months
        x_season = factor * x.sel(param=param, cycle=SEASON).mean("cycle")

        return x_season

    ## check: the four parts add up to alpha_cloud (both versions; max abs error
    ## over windows and months, all three coefficients)
    for _name, _c in coef.items():
        _sum = _c.to_dataarray(dim="part").sum("part")
        print(
            _name,
            "max |sum of parts - alpha_cloud|:",
            float(abs(_sum - alpha_cloud).max()),
        )
    return (season_alpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change since 1870, Jun-Dec

    Rows: linear $\Delta\alpha_1$ (yr$^{-1}$) and quadratic $\Delta\alpha_2$
    (K$^{-1}$ yr$^{-1}$), change since the 1870 window. Columns:
    $\alpha_\text{cloud}$, then each level's part and the residual. Black: Mid\*
    (as in `cloud_response.py`); orange: Mid\*\*.
    """)
    return


@app.cell
def _(
    PARTS,
    VERSIONS,
    VERSION_COLORS,
    XLINES,
    XTICKS,
    YEAR0,
    alpha_cloud,
    coef,
    plt,
    season_alpha,
    src,
):
    ## columns: alpha_cloud, then the parts
    _titles = dict(total=r"$\alpha_\text{cloud}$", **PARTS)

    ## rows: linear and quadratic coefficients
    _ylabels = dict(
        T1=r"$\Delta\alpha_1$ (yr$^{-1}$)", T2=r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## one row per coefficient, one column per part
    _fig, _axs = plt.subplots(2, 5, figsize=(10.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_ylabels):
        for _j, _p in enumerate(_titles):
            _ax = _axs[_i, _j]

            ## one curve per version
            for _name in VERSIONS:
                ## this part (alpha_cloud: the same for both), Jun-Dec mean
                if _p == "total":
                    _x = season_alpha(alpha_cloud, _param)
                else:
                    _x = season_alpha(coef[_name][_p], _param)

                ## change since 1870
                _dx = _x - _x.sel(year=YEAR0)
                _ax.plot(_dx.year, _dx, c=VERSION_COLORS[_name], label=VERSIONS[_name])

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row
            if _i == 0:
                _ax.set_title(_titles[_p])

            ## y-tick labels only on the left column (each row shares its y-axis)
            if _j > 0:
                _ax.tick_params(labelleft=False)

        ## same y-limits within a row
        src.utils.set_lims(_axs[_i])

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_param])

    ## year ticks and the 2010 line; no year labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## legend (versions) in the mid cloud panel
    _axs[0, 2].legend(loc="upper left")

    ## save
    src.plot.save_fig(
        _fig, "mid_low_removed_alpha", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The slopes and mid cloud's response, Jun-Dec

    Left: the slopes of mid on high cloud ($b_h$, Mid\*; $b_h'$, Mid\*\*) and on
    low cloud ($b_l'$, Mid\*\*), Jun-Dec mean (% per %). Middle and right: the
    response $\beta$ of each version of mid cloud, linear (% K$^{-1}$) and
    quadratic (% K$^{-2}$).
    """)
    return


@app.cell
def _(
    SEASON,
    T_scale,
    VERSIONS,
    VERSION_COLORS,
    XLINES,
    XTICKS,
    b_2,
    b_h,
    beta_mid,
    plt,
    src,
):
    ## slopes, then mid cloud's linear and quadratic response
    _fig, _axs = plt.subplots(1, 3, figsize=(9, 2.6), layout="constrained")

    ## slopes, Jun-Dec mean, dims (year,)
    _b_h = b_h.sel(month=SEASON).mean("month")
    _b_2 = b_2.sel(month=SEASON).mean("month")

    ## Mid*'s slope on high cloud
    _axs[0].plot(_b_h.year, _b_h, c=VERSION_COLORS["mid_star"], label=r"$b_h$ (Mid*)")

    ## Mid**'s slope on high cloud (solid)
    _axs[0].plot(
        _b_2.year,
        _b_2.sel(predictor="cldhgh"),
        c=VERSION_COLORS["mid_2star"],
        label=r"$b_h'$ (Mid**)",
    )

    ## Mid**'s slope on low cloud (dashed)
    _axs[0].plot(
        _b_2.year,
        _b_2.sel(predictor="cldlow"),
        c=VERSION_COLORS["mid_2star"],
        ls="--",
        label=r"$b_l'$ (Mid**)",
    )

    ## zero line, title and legend
    _axs[0].axhline(0, ls="--", c="k", lw=0.8)
    _axs[0].set_title("Slopes of mid cloud")
    _axs[0].legend(fontsize=8)

    ## mid cloud's response in each version: % per K (linear), % per K^2
    ## (quadratic); the fit's T is T_kelvin / T_scale
    for _j, _param in enumerate(["T1", "T2"]):
        _ax = _axs[_j + 1]
        _power = 1 if _param == "T1" else 2

        ## one curve per version, Jun-Dec mean
        for _name in VERSIONS:
            _beta = beta_mid[_name].sel(param=_param, cycle=SEASON).mean("cycle")
            _beta = 100 * _beta / T_scale**_power
            _ax.plot(_beta.year, _beta, c=VERSION_COLORS[_name], label=VERSIONS[_name])
        _ax.axhline(0, ls="--", c="k", lw=0.8)

    ## titles
    _axs[1].set_title(r"Mid $\beta_1$ (% K$^{-1}$)")
    _axs[2].set_title(r"Mid $\beta_2$ (% K$^{-2}$)")
    _axs[1].legend(fontsize=8)

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(_fig, "mid_low_removed_b", subdir="cloud_feedback/figs", png=True)
    _fig
    return


@app.cell
def _(PARTS, SEASON, VERSIONS, YEARS, alpha_cloud, coef, k, season_alpha):
    ## summary: Jun-Dec alpha_2 (K^-1 yr^-1) of each part in the shown windows,
    ## and k (non-dimensional warming rate per %), both versions
    print(
        "alpha_cloud alpha_2:",
        season_alpha(alpha_cloud, "T2").sel(year=YEARS).values.round(3),
    )
    for _name in VERSIONS:
        for _p in PARTS:
            ## alpha_1 and alpha_2 of this part in the shown windows
            _a1 = season_alpha(coef[_name][_p], "T1").sel(year=YEARS).values.round(3)
            _a2 = season_alpha(coef[_name][_p], "T2").sel(year=YEARS).values.round(3)
            print(VERSIONS[_name], _p, "alpha_1:", _a1, "alpha_2:", _a2)

        ## k, Jun-Dec mean
        _k = k[_name].sel(month=SEASON, year=YEARS).mean("month")
        print(VERSIONS[_name], "k:", _k.round(4).values.tolist())
    return


if __name__ == "__main__":
    app.run()
