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
    `alpha_cloud_decomposition.py`. There, swcre $= -\sum_i k_i C_i + r$, and each
    $k_i$ (positive) is the shortwave blocked of cloud level $i$ with the other two held fixed.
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

    **Outputs** (under `SAVE_FP/cloud_feedback/figs`, PDF and PNG):
    `alpha_cloud_decomposition_high_first_k` ($k$ as change since 1870, and $b$, over
    time) and `alpha_cloud_decomposition_high_first_k_by_month` ($k$ and $b$ by
    calendar month in three windows). The contributions over time and by month, with Mid\*, are in
    `alpha_cloud_decomposition.py`; here they are only fitted for the check that mid +
    high is the same in both attributions.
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

    ## seasons of b in the figure: all months, and June-December
    SEASONS = {"Annual": list(range(1, 13)), "Jun-Dec": [6, 7, 8, 9, 10, 11, 12]}

    ## display names of the levels; Mid* is mid cloud minus its high-cloud part
    LABELS = dict(
        cldlow="Low",
        cldmed="Mid*",
        cldhgh="High",
    )

    ## colors: cmocean's dense_r for the levels, as in alpha_cloud_decomposition.py
    COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## windows shown by calendar month; k over time is shown as change since the
    ## first
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## one color per window, dark (early) to light (late), as in cloud_scatter.py
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))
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
        YEAR_COLORS,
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

    ## original coefficients (W m^-2 %^-1), dims (year, month, predictor); fitted
    ## on -swcre so that k > 0 is the shortwave blocked per % of cloud
    k_orig, _ = src.stats.regress_by_month(_X, -obs["swcre"])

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
    k, _ = src.stats.regress_by_month(_X_hf, -obs["swcre"])

    ## check: k_high = k_high_orig + b k_mid_orig, and k_low, k_mid unchanged
    _k_expected = k_orig.copy()
    _k_expected.loc[dict(predictor="cldhgh")] = k_orig.sel(
        predictor="cldhgh"
    ) + b * k_orig.sel(predictor="cldmed")
    print("max |k - expected k| (W m^-2 %^-1):", float(abs(k - _k_expected).max()))
    return b, k, k_orig, obs_hf


@app.cell
def _(k, k_orig, obs, obs_hf, src):
    ## parts of swcre (W m^-2), dims (member, year, time): -k_i C_i for each level
    parts = dict()
    for _v in src.data.CLOUD_VARNAMES:
        _C = obs_hf[_v].groupby("time.month")
        parts[_v] = -(_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

    ## the original mid and high terms, for the check below (not plotted)
    for _v in ["cldmed", "cldhgh"]:
        _C = obs[_v].groupby("time.month")
        _part = -(_C * k_orig.sel(predictor=_v)).drop_vars(["month", "predictor"])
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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Coefficients k and the slope b over time

    Annual mean over calendar months. Left: change in $k$ since 1870 for each level
    (W m$^{-2}$ %$^{-1}$), high first; $k$ is positive (the shortwave blocked per % of
    cloud), so a positive change means more shading per % of cloud. Right: $b$,
    the slope of mid cloud on high cloud, annual mean and June-December.
    """)
    return


@app.cell
def _(COLORS, LABELS, REF_YEAR, SEASONS, XLINES, XTICKS, b, k, plt, src):
    ## two panels: k, and b
    _fig, _axs = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")

    ## change in k of each level since REF_YEAR, high first, annual mean, dims (year,)
    for _v in src.data.CLOUD_VARNAMES:
        _k = k.sel(predictor=_v).mean("month")
        _dk = _k - _k.sel(year=REF_YEAR)
        _axs[0].plot(_dk.year, _dk, c=COLORS[_v], label=LABELS[_v])

    ## zero line and labels
    _axs[0].axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
    _axs[0].set_ylabel(r"$\Delta k$ (W m$^{-2}$ %$^{-1}$)")
    _axs[0].legend(fontsize="small")

    ## b, seasonal means, dims (year,)
    for _season, _ls in zip(SEASONS, ["-", "--"]):
        _b = b.sel(month=SEASONS[_season]).mean("month")
        _axs[1].plot(_b.year, _b, c="k", ls=_ls, label=_season)

    ## labels
    _axs[1].set_ylabel(r"$b$ (% mid per % high)")
    _axs[1].legend(fontsize="small")

    ## year ticks
    src.utils.add_vticks(_axs, xticks=XTICKS)

    ## the 2010 line: thin, solid, gray and behind the curves, so it isn't
    ## confused with the dashed (Jun-Dec) curves
    for _ax in _axs:
        for _x0 in XLINES:
            _ax.axvline(_x0, ls="-", c="gray", lw=0.5, zorder=0.1)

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
    ## Coefficients k and the slope b by calendar month

    $k$ (W m$^{-2}$ %$^{-1}$, high first) by calendar month, one panel per level,
    and $b$ (% mid per % high) in the last panel, in three windows (colors).
    """)
    return


@app.cell
def _(LABELS, YEARS, YEAR_COLORS, b, k, plt, src):
    ## one panel per level (shared y-axis for k), then one for b (own y-axis)
    _fig, _axs = plt.subplots(
        1, 4, figsize=(9.5, 2.6), sharex=True, layout="constrained"
    )

    ## the second and third k panels share the first's y-axis, without tick labels
    for _ax in _axs[1:3]:
        _ax.sharey(_axs[0])
        _ax.tick_params(labelleft=False)

    ## loop over levels (panels) and windows (colors)
    for _ax, _v in zip(_axs, src.data.CLOUD_VARNAMES):
        for _y in YEARS:

            ## k of this level and window by calendar month, dims (month,)
            _k = k.sel(predictor=_v, year=_y)
            _ax.plot(_k.month, _k, c=YEAR_COLORS[_y], label=_y)

        ## zero line, behind the curves; level as the title
        _ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
        _ax.set_title(LABELS[_v])

        ## month ticks and label
        _ax.set_xticks([1, 4, 7, 10])
        _ax.set_xlabel("Month")

    ## b by calendar month in each window, dims (month,)
    for _y in YEARS:
        _b = b.sel(year=_y)
        _axs[3].plot(_b.month, _b, c=YEAR_COLORS[_y], label=_y)

    ## b panel: title and month ticks, as in the k panels
    _axs[3].set_title("Mid on high")
    _axs[3].set_xticks([1, 4, 7, 10])

    ## its own axis labels (b has different units from k)
    _axs[3].set_xlabel("Month")
    _axs[3].set_ylabel(r"$b$ (% mid per % high)")

    ## y-label of k and legend
    _axs[0].set_ylabel(r"$k$ (W m$^{-2}$ %$^{-1}$)")
    _axs[3].legend(fontsize="small")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_high_first_k_by_month",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
