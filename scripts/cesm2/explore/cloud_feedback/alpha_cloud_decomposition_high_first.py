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
    # α_cloud by cloud level, with high cloud credited for what it shares with mid cloud (CESM2)

    Issue #3 (cloud feedback analysis). A second attribution of the decomposition in
    `alpha_cloud_decomposition.py`. There, swcre $= \sum_i k_i C_i + r$, and each
    $k_i$ is the shortwave effect of cloud level $i$ with the other two held fixed.
    Mid and high cloud move together (correlation 0.75-0.8 over Niño 3: one deep
    convective cloud fills both bands), so $k_\text{high}$ measures only high cloud
    without mid cloud (thin cirrus, detached anvils), and the shading by the shared
    part ends up in mid cloud's term.

    - **High first**: remove from mid cloud the part that follows high cloud,
      $C_\text{mid}^\perp = C_\text{mid} - b\,C_\text{high}$, with $b$ the slope of
      $C_\text{mid}$ on $C_\text{high}$ (fitted in each window and calendar month,
      pooling members and years, no intercept). Then regress swcre on $C_\text{low}$,
      $C_\text{high}$ and $C_\text{mid}^\perp$.
    - **What changes**: only the credit. The fitted swcre, the residual $r$ and
      $R^2$ are unchanged; $k_\text{high}$ becomes $k_\text{high} + b\,k_\text{mid}$,
      while $k_\text{mid}$ and $k_\text{low}$ stay the same (checked below). So
      high cloud's contribution here is its largest share, and in
      `alpha_cloud_decomposition.py` its smallest; mid cloud's the other way round.
      Low cloud's contribution is the same in both.
    - **Contributions**: each part converted to the warming rate of a 50 m mixed
      layer and fitted on $T$ exactly as $\alpha_\text{cloud}$ (`src.ro.fit_alpha`),
      as in `alpha_cloud_decomposition.py`; positive damps $T$. Linear coefficients
      $\alpha_1$ in yr$^{-1}$, quadratic $\alpha_2$ in K$^{-1}$ yr$^{-1}$.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_high_first_k.pdf`,
    `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_high_first_over_time.pdf`,
    `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_high_first_by_month.pdf` (and
    `.png`).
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

    ## regressions by window and calendar month
    import src.stats

    ## older general utilities (windows, vertical lines)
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
    ## mixed-layer depth (m) for converting fluxes to warming rates
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## seasons of the over-time figures: all months, and June-December
    SEASONS = {"Annual": list(range(1, 13)), "Jun-Dec": [6, 7, 8, 9, 10, 11, 12]}

    ## windows shown in the by-month figure; the first is the reference for changes
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## display names: levels in the high-first attribution, and the original mid
    ## and high terms (as in alpha_cloud_decomposition.py)
    LABELS = dict(
        cldlow="Low",
        cldmed="Mid, high-cloud part removed",
        cldhgh="High, with shared part",
        cldmed_orig="Mid (original)",
        cldhgh_orig="High (original)",
    )

    ## colors: cmocean's dense_r for the levels, as in alpha_cloud_decomposition.py
    COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )

    ## the original terms in the same colors as their level (drawn dashed)
    COLORS["cldmed_orig"] = COLORS["cldmed"]
    COLORS["cldhgh_orig"] = COLORS["cldhgh"]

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
    mo.md(r"""
    ## Load and prepare the data

    As in `alpha_cloud_decomposition.py`.
    """)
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
    mo.md(r"""
    ## Regressions

    The original regression (as in `alpha_cloud_decomposition.py`), the slope $b$ of
    mid cloud on high cloud, and the high-first regression.
    """)
    return


@app.cell
def _(obs, src):
    ## original predictors along one dim, dims (member, year, time, predictor)
    _X = obs[src.data.CLOUD_VARNAMES].to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")

    ## original coefficients (W m^-2 %^-1), dims (year, month, predictor)
    k_orig, _ = src.stats.regress_by_month(_X, obs["swcre"])

    ## slope b of mid cloud on high cloud (% per %), dims (year, month)
    _X_high = obs["cldhgh"].expand_dims(predictor=["cldhgh"], axis=-1)
    b, _ = src.stats.regress_by_month(_X_high, obs["cldmed"])
    b = b.sel(predictor="cldhgh", drop=True)

    ## mid cloud minus the part that follows high cloud (%), dims (member, year, time)
    _b_C_high = (obs["cldhgh"].groupby("time.month") * b).drop_vars("month")
    obs_hf = obs.copy()
    obs_hf["cldmed"] = obs["cldmed"] - _b_C_high

    ## high-first predictors (same names, mid replaced), dims (..., predictor)
    _X_hf = obs_hf[src.data.CLOUD_VARNAMES].to_dataarray(dim="predictor")
    _X_hf = _X_hf.transpose("member", "year", "time", "predictor")

    ## high-first coefficients, dims (year, month, predictor)
    k, _ = src.stats.regress_by_month(_X_hf, obs["swcre"])

    ## check: k_high = k_high_orig + b k_mid_orig, and k_low, k_mid unchanged
    _k_expected = k_orig.copy()
    _k_expected.loc[dict(predictor="cldhgh")] = k_orig.sel(
        predictor="cldhgh"
    ) + b * k_orig.sel(predictor="cldmed")
    print("max |k - expected k| (W m^-2 %^-1):", float(abs(k - _k_expected).max()))
    return b, k, k_orig, obs_hf


@app.cell
def _(k, k_orig, obs, obs_hf, src):
    ## parts of swcre (W m^-2), dims (member, year, time): k_i C_i for each level
    parts = dict()
    for _v in src.data.CLOUD_VARNAMES:
        _C = obs_hf[_v].groupby("time.month")
        parts[_v] = (_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

    ## the original mid and high terms, for comparison
    for _v in ["cldmed", "cldhgh"]:
        _C = obs[_v].groupby("time.month")
        _part = (_C * k_orig.sel(predictor=_v)).drop_vars(["month", "predictor"])
        parts[_v + "_orig"] = _part
    return (parts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit each part on T

    As in `alpha_cloud_decomposition.py`. Check: mid plus high is the same in both
    attributions, to rounding error.
    """)
    return


@app.cell
def _(H_ML, T_scale, data, np, parts, src, xr):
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

    ## each part
    alpha = xr.Dataset()
    for _name, _F in parts.items():
        alpha[_name] = fit_part(_F)

    ## check: mid + high is the same in both attributions
    _sum_hf = alpha["cldmed"] + alpha["cldhgh"]
    _sum_orig = alpha["cldmed_orig"] + alpha["cldhgh_orig"]
    print(
        "max |mid + high, high first - original|:",
        float(abs(_sum_hf - _sum_orig).max()),
    )
    return (alpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Coefficients k and the slope b over time

    Annual mean over calendar months. Left: $k$ for each level, high first (solid)
    and original (dashed; low and mid are the same in both). Right: $b$, the slope
    of mid cloud on high cloud, annual mean and June-December.
    """)
    return


@app.cell
def _(COLORS, SEASONS, XLINES, XTICKS, b, k, k_orig, plt, src):
    ## two panels: k, and b
    _fig, _axs = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")

    ## k of each level, high first (solid), annual mean, dims (year,)
    for _v, _label in zip(src.data.CLOUD_VARNAMES, ["Low", "Mid", "High, high first"]):
        _k = k.sel(predictor=_v).mean("month")
        _axs[0].plot(_k.year, _k, c=COLORS[_v], label=_label)

    ## original k_high (dashed)
    _k = k_orig.sel(predictor="cldhgh").mean("month")
    _axs[0].plot(_k.year, _k, c=COLORS["cldhgh"], ls="--", label="High, original")

    ## zero line and labels
    _axs[0].axhline(0, ls="--", c="k", lw=0.8)
    _axs[0].set_ylabel(r"$k$ (W m$^{-2}$ %$^{-1}$)")
    _axs[0].legend(fontsize="small")

    ## b, seasonal means, dims (year,)
    for _season, _ls in zip(SEASONS, ["-", "--"]):
        _b = b.sel(month=SEASONS[_season]).mean("month")
        _axs[1].plot(_b.year, _b, c="k", ls=_ls, label=_season)

    ## labels
    _axs[1].set_ylabel(r"$b$ (% mid per % high)")
    _axs[1].legend(fontsize="small")

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_high_first_k",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time

    Change since the 1870 window of the linear (top) and quadratic (bottom)
    contributions, averaged over the calendar months of each season (columns).
    Solid: high first; dashed: original mid and high terms.
    """)
    return


@app.cell
def _(COLORS, LABELS, REF_YEAR, SEASONS, XLINES, XTICKS, alpha, plt, src):
    def get_change(x, param, months):
        """
        Seasonal mean of one coefficient, minus its value in REF_YEAR.

        Args:
            - x (xr.DataArray): coefficients, dims (year, cycle, param)
            - param (str): coefficient ("T1" or "T2")
            - months (list of int): calendar months (1-12) to average over

        Returns:
            - dx (xr.DataArray): change, dims (year,)
        """

        ## seasonal mean of the coefficient, dims (year,)
        x_mean = x.sel(param=param, cycle=months).mean("cycle")

        ## minus the reference window's value
        return x_mean - x_mean.sel(year=REF_YEAR)

    ## one row per coefficient, one column per season
    _fig, _axs = plt.subplots(
        2, 2, figsize=(7.5, 5), sharex=True, sharey="row", layout="constrained"
    )

    ## row labels
    _ylabels = dict(
        T1=r"$\Delta$ lin. $\alpha$ (yr$^{-1}$)",
        T2=r"$\Delta$ quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)",
    )

    ## loop over rows (coefficients) and columns (seasons)
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, (_season, _months) in enumerate(SEASONS.items()):
            _ax = _axs[_i, _j]

            ## the three levels, high first (solid)
            for _name in src.data.CLOUD_VARNAMES:
                _dx = get_change(alpha[_name], _param, _months)
                _ax.plot(_dx.year, _dx, c=COLORS[_name], label=LABELS[_name])

            ## the original mid and high terms (dashed)
            for _name in ["cldmed_orig", "cldhgh_orig"]:
                _dx = get_change(alpha[_name], _param, _months)
                _ax.plot(
                    _dx.year, _dx, c=COLORS[_name], ls="--", lw=1, label=LABELS[_name]
                )

            ## zero line; season as the column title
            _ax.axhline(0, ls=":", c="k", lw=0.8)
            if _i == 0:
                _ax.set_title(_season)

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_param])

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)

    ## legend outside, to the right of the top row
    _axs[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_high_first_over_time",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By calendar month

    Linear (top) and quadratic (bottom) contributions by calendar month (values,
    not changes), in three windows (columns). Solid: high first; dashed: original
    mid and high terms.
    """)
    return


@app.cell
def _(COLORS, LABELS, YEARS, alpha, plt, src):
    ## one row per coefficient, one column per window
    _fig, _axs = plt.subplots(
        2, 3, figsize=(9, 5), sharex=True, sharey="row", layout="constrained"
    )

    ## row labels
    _ylabels = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## loop over rows (coefficients) and columns (windows)
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## the three levels, high first (solid)
            for _name in src.data.CLOUD_VARNAMES:
                _x = alpha[_name].sel(param=_param, year=_y)
                _ax.plot(_x.cycle, _x, c=COLORS[_name], label=LABELS[_name])

            ## the original mid and high terms (dashed)
            for _name in ["cldmed_orig", "cldhgh_orig"]:
                _x = alpha[_name].sel(param=_param, year=_y)
                _ax.plot(
                    _x.cycle, _x, c=COLORS[_name], ls="--", lw=1, label=LABELS[_name]
                )

            ## zero line; window as the column title
            _ax.axhline(0, ls=":", c="k", lw=0.8)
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

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_high_first_by_month",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
