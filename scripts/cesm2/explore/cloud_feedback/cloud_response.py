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
    # Low, mid and high cloud response to ENSO's SST anomaly (CESM2)

    Issue #3 (cloud feedback analysis). How much the low, mid and high cloud
    fractions over Niño 3 change with the Niño 3 SST anomaly $T$, in each 40-year
    window of the RO fits (centered every 10 years, 1870-2080), next to the cloud
    part of the shortwave feedback $\alpha_\text{cloud}$ (from
    `sw_clearsky_cloud.py`).

    - **Cloud fraction** $C$: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (0-1; "vertically
      integrated" cloud within each level's pressure band only, so cloud at one
      level can lie under cloud at another and the three don't add up to the total
      cover), averaged over Niño 3 (5°S-5°N, 150°W-90°W), anomalies from the
      ensemble mean.
    - **High\***: high cloud enters as $C_\text{high} - b'\,C_\text{mid}$, with
      $b'$ the slope of high on mid cloud in each window and calendar month
      (`src.stats.remove_regression_by_month`), as in
      `alpha_cloud_decomposition.py`, so that its response matches the
      decomposition's high-level part (mid cloud is credited with the deep
      convective cloud the two bands share; mid cloud enters as is).
    - **Centering**: as for $T$ and the fluxes, each window's mean is removed from
      $C$ for each calendar month (over members and years).
    - **Fit**: in each window and calendar month, the cubic fit
      $C = \beta_1 T + \beta_2 T^2 + \beta_3 T^3$ (least squares, pooling the 100 members and 40
      years; `src.ro.fit_alpha` with the sign flipped), with $T$ non-dimensional
      (divided by its standard deviation over all months, 1.23 K), like the
      feedback fits.
    - **Response** $\beta(T) = C(T)/T = \beta_1 + \beta_2 T + \beta_3 T^2$: the change in cloud
      fraction per kelvin of $T$ for an anomaly of size $T$ (in % K$^{-1}$,
      converting $T$ back to kelvin). Shown as its linear coefficient $\beta_1$
      (% K$^{-1}$; the response to small anomalies) and quadratic coefficient
      $\beta_2$ (% K$^{-2}$; the asymmetry), June-December means.
    - **Signs**: $\beta > 0$ means more cloud when $T$ is warm (and less when it is
      cold, for the linear part). More cloud blocks more sunlight, so $\beta > 0$ goes
      with a damping $\alpha_\text{cloud} > 0$, if the cloud's shortwave effect per
      unit fraction is the same at every level (it is not: high and low clouds
      differ in thickness and albedo).
    - **Each level's part of $\alpha_\text{cloud}$**: $\alpha^*_i = k_i \beta_i /
      (\rho c_p H)$, with $k_i$ (positive) the shortwave blocked per % of level $i$'s
      cloud, from the regression of $-$swcre on the three fractions in each window
      and calendar month (as in `alpha_cloud_decomposition.py`). Computed by fitting
      $-k_i C_i$, as a warming rate, on $T$ like $\alpha_\text{cloud}$ (which gives
      the same result); the single-member ranges use the ensemble's $k$. These
      parts plus the residual's (not shown) add up to $\alpha_\text{cloud}$.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output** (each `.pdf` and `.png`, in `SAVE_FP/cloud_feedback/figs/`):
    `cloud_response_alpha_jun-dec` ($\alpha_\text{cloud}$ and each level's part,
    change since 1870), `cloud_response_{low,mid,high}_jun-dec` (each level's
    $\alpha^*_i$, $k_i$ and $\beta_i$), and by calendar month
    `cloud_response_alpha_by_month`, `cloud_response_k_by_month` and
    `cloud_response_by_month` ($\beta$).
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

    ## regressions by window and calendar month (High*)
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
    import src.utils

    ## plotting style used for the paper figures; "r" and "b" are the
    ## colorblind palette's red and blue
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
    ## mixed-layer depth (m) for converting the cloud shortwave effect to a
    ## warming rate (alpha_cloud and each level's part of it)
    H_ML = 50

    ## center each window and calendar month on its mean, as in the revised RO fits
    REMOVE_MEDIAN = False

    ## uncertainty: quantiles of the spread over single-member fits (the bootstrap
    ## over members, src.ro.fit_alpha_bootstrap, is left out for now: it is slow)
    QUANTILES = [0.1, 0.9]

    ## display names of the cloud fractions
    LABELS = dict(cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High* cloud")

    ## season averaged in the over-time figures: June-December, as in the change
    ## in cloud climatology
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows shown in the by-month figure
    YEARS = [1870, 2010, 2080]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## reference window for the changes over time
    YEAR0 = 1870

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]
    return (
        H_ML,
        LABELS,
        QUANTILES,
        REMOVE_MEDIAN,
        SEASON,
        XLINES,
        XTICKS,
        YEAR0,
        YEARS,
        YEAR_COLORS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and prepare the data
    """)
    return


@app.cell
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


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

    ## each window's mean for each calendar month (over members and years)
    if REMOVE_MEDIAN:
        _center = cloud.groupby("time.month").median(["time", "member"])
    else:
        _center = cloud.groupby("time.month").mean(["time", "member"])

    ## remove it
    cloud = (cloud.groupby("time.month") - _center).load()

    ## High*: high cloud minus the part that follows mid cloud (b': slope of high
    ## on mid cloud in each window and calendar month), in place of high cloud, as
    ## in alpha_cloud_decomposition.py
    cloud["cldhgh"], _ = src.stats.remove_regression_by_month(
        cloud["cldhgh"], cloud["cldmed"]
    )
    return (cloud,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit the responses

    `fit_alpha` returns minus the fit's coefficients (a feedback damps $T$), so the
    cloud response is minus its output.
    """)
    return


@app.cell
def _(H_ML, REMOVE_MEDIAN, T_scale, cloud, data, np, src, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## responses to fit: the cloud fractions, and the cloud shortwave effect as a
    ## warming rate, as in sw_clearsky_cloud.py (yr^-1)
    _Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=["swcre"], H=H_ML, remove_median=REMOVE_MEDIAN
    )
    _responses = cloud.assign(swcre=_Q["swcre"].load())

    ## sign: fit_alpha returns minus the fit's coefficients; keep that for the
    ## feedback (positive damps T), flip it for the clouds (positive: more cloud)
    _signs = dict(swcre=1)
    for _v in src.data.CLOUD_VARNAMES:
        _signs[_v] = -1

    ## k: -swcre (as a warming rate) regressed on the cloud fractions (%), in each
    ## window and calendar month, dims (year, month, predictor); k > 0
    _X = (100 * cloud).to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")
    k, _ = src.stats.regress_by_month(_X, -_responses["swcre"])

    ## the same regression on each member alone (40 years per window and month),
    ## for the spread over members, dims (member, year, month, predictor)
    _k_list = []
    for _m in range(_X.sizes["member"]):
        ## keep the member dim (length 1) so the regression pools nothing else
        _k_m, _ = src.stats.regress_by_month(
            _X.isel(member=[_m]), -_responses["swcre"].isel(member=[_m])
        )
        _k_list.append(_k_m)
    _k_member = xr.concat(_k_list, dim="member")

    ## k in W m^-2 per %: the response was a non-dimensional warming rate,
    ## F * flux_to_tendency(1) / T_scale, so undo that factor
    _to_wm2 = T_scale / src.data.flux_to_tendency(1.0, H=H_ML)
    k_wm2 = k * _to_wm2
    k_wm2_member = _k_member * _to_wm2

    ## each level's part of swcre, -k_i C_i (warming rate), fitted like the
    ## feedback (sign kept: positive damps T)
    for _v in src.data.CLOUD_VARNAMES:
        ## -k_i C_i, with k for each sample's window and calendar month
        _C = (100 * cloud[_v]).groupby("time.month")
        _part = -(_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

        ## add it to the responses, fitted as a feedback
        _responses["alpha_" + _v] = _part
        _signs["alpha_" + _v] = 1

    ## coefficients (beta_1, beta_2, beta_3, or alpha_1, alpha_2, alpha_3), fitted on all
    ## members (dims (year, cycle, param)) and on each member alone (dims
    ## (member, year, cycle, param))
    coef = dict()
    coef_member = dict()
    for _v, _sign in _signs.items():
        ## predictor T and the response, dims (member, year, time)
        _T, _y = data["T_3"], _responses[_v]

        ## all members pooled
        coef[_v] = _sign * src.ro.fit_alpha(_T, _y, cycle=cycle)

        ## each member alone
        coef_member[_v] = _sign * src.ro.fit_alpha_by_member(_T, _y, cycle=cycle)
    return coef, coef_member, k_wm2, k_wm2_member


@app.cell
def _(T_scale, coef, coef_member, src):
    def coef_factor(v, param):
        """
        Factor converting a fitted coefficient to units per kelvin of T.

        The fit's T is T_kelvin / T_scale, so the linear coefficient is divided by
        T_scale once and the quadratic twice. alpha's coefficients are already in
        yr^-1 per unit T, with T multiplying the quadratic term once more.

        Args:
            - v (str): fitted variable: "swcre" (alpha_cloud), a cloud fraction
              ("cldlow", "cldmed", "cldhgh"; its response beta), or "alpha_" plus a
              cloud fraction (that level's part of alpha_cloud)
            - param (str): "T1" (linear) or "T2" (quadratic coefficient)

        Returns:
            - factor (float): alpha to yr^-1 (linear) or K^-1 yr^-1 (quadratic);
              beta to % K^-1 or % K^-2
        """

        ## power of T multiplying the coefficient
        power = 1 if param == "T1" else 2

        ## cloud fraction (0-1) -> %, then per K^power
        if v in src.data.CLOUD_VARNAMES:
            factor = 100 / T_scale**power

        ## alpha: linear stays in yr^-1, quadratic per K
        else:
            factor = 1 / T_scale ** (power - 1)

        return factor

    def get_season_coef(v, param, months):
        """
        One coefficient of one fitted variable, averaged over some calendar months,
        in units per kelvin of T, for the ensemble fit and for each member's fit.

        Args:
            - v (str): fitted variable (see coef_factor)
            - param (str): "T1" (linear) or "T2" (quadratic coefficient)
            - months (list of int): calendar months (1-12) to average over

        Returns:
            - x (xr.DataArray): ensemble fit, dims (year,); units as in coef_factor
            - x_member (xr.DataArray): same for each member's fit, dims
              (member, year)
        """

        ## factor to units per kelvin
        factor = coef_factor(v, param)

        ## mean over the months, ensemble fit, dims (year,)
        x = factor * coef[v].sel(param=param, cycle=months).mean("cycle")

        ## same for each member's fit, dims (member, year)
        x_member = factor * coef_member[v].sel(param=param, cycle=months).mean("cycle")

        return x, x_member

    return coef_factor, get_season_coef


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## $\alpha_\text{cloud}$ over time

    June-December mean (the months of the change in cloud climatology,
    `cloud_climatology.py`: when ENSO events grow and peak). Rows: the linear
    coefficient $\alpha_1$ (yr$^{-1}$; the feedback on small anomalies, the same for
    warm and cold) and the quadratic coefficient $\alpha_2$ (K$^{-1}$ yr$^{-1}$; the
    asymmetry: $\alpha(+T) - \alpha(-T) = 2\alpha_2 T$). Columns:
    $\alpha_\text{cloud}$ and each level's part of it, $\alpha^*_i$. Each panel is
    the **change since the 1870 window**, all panels of a row on one y-axis. The
    residual's part (not shown) makes up the difference between
    $\alpha_\text{cloud}$ and the sum of the three levels.

    Uncertainty (thin dashed, 10th-90th percentiles): the spread of the fits to each
    member alone (40 years each), minus the same ensemble 1870 value: how far one
    40-year record could stray from the ensemble fit, in each window. The
    levels' ranges use the ensemble's $k$, so they are narrower than
    $\alpha_\text{cloud}$'s. The sampling uncertainty of the ensemble fit itself (a
    bootstrap over members) was about the width of the lines (Dec 2); it is left
    out for now because it is slow (`src.ro.fit_alpha_bootstrap`).
    """)
    return


@app.cell
def _(
    LABELS,
    QUANTILES,
    SEASON,
    XLINES,
    XTICKS,
    YEAR0,
    get_season_coef,
    plt,
    src,
):
    ## columns: alpha_cloud, then each level's part of it, with their titles
    _panels = dict(swcre=r"$\alpha_\text{cloud}$")
    for _v in src.data.CLOUD_VARNAMES:
        _panels["alpha_" + _v] = r"$\alpha^*$, " + LABELS[_v]

    ## rows: linear and quadratic coefficients, with their row labels
    _params = dict(
        T1=r"$\Delta\alpha_1$ (yr$^{-1}$)", T2=r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## one row per coefficient, one column per variable
    _fig, _axs = plt.subplots(2, 4, figsize=(9, 4.5), layout="constrained")
    for _i, _param in enumerate(_params):
        for _j, _v in enumerate(_panels):
            _ax = _axs[_i, _j]

            ## Jun-Dec mean of the coefficient, ensemble and each member
            _x, _x_member = get_season_coef(_v, _param, SEASON)

            ## change since 1870: ensemble and each member both from the
            ## ensemble's 1870 value, so the members' spread stays visible in 1870
            _x0 = _x.sel(year=YEAR0)
            _dx = _x - _x0
            _dx_member = _x_member - _x0

            ## ensemble change, and the range over single-member changes
            _ax.plot(_dx.year, _dx, c="k")
            src.plot.plot_member_range(_ax, _dx_member, "k", QUANTILES)

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row
            if _i == 0:
                _ax.set_title(_panels[_v])

            ## y-tick labels only on the left column (each row shares its y-axis)
            if _j > 0:
                _ax.tick_params(labelleft=False)

        ## same y-limits within a row (all in the same units)
        src.utils.set_lims(_axs[_i])

        ## row label
        _axs[_i, 0].set_ylabel(_params[_param])

    ## year ticks and the 2010 line; no year labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_alpha_jun-dec", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each level: $\alpha^*_i$, $k_i$ and $\beta_i$

    One figure per cloud level, June-December mean, each panel as its **fractional
    change since the 1870 window**, $x(t)/x(1870) - 1$, so all panels of a row
    share one (unitless) y-axis. Left: the level's part of $\alpha_\text{cloud}$,
    $\alpha^*_i$. Middle: $k_i$, the shortwave blocked per % of the level's cloud,
    from the regression of $-$swcre on the three fractions in each window and
    calendar month (the same $k$ as in `alpha_cloud_decomposition.py`); one value
    per window and month, so the same in both rows. Right: the cloud fraction response
    $\beta_i$. Top row: linear coefficients; bottom row: quadratic.

    In each month $\alpha^*_i = k_i \beta_i / (\rho c_p H)$ exactly, so the ratios
    multiply: $\alpha^*(t)/\alpha^*(1870) = [k(t)/k(1870)]\,[\beta(t)/\beta(1870)]$,
    i.e. the fractional changes combine as $(1 + f_k)(1 + f_\beta) - 1 = f_k +
    f_\beta + f_k f_\beta$ (about their sum while they are small). Grey dashed in the
    $\alpha^*$ panels: this product of the Jun-Dec $k$ and $\beta$ changes; it
    differs from $\alpha^*$ only because a Jun-Dec mean of products is not the
    product of Jun-Dec means.

    Thin dashed: spread over single-member fits, as above (for $\alpha^*_i$ with the
    ensemble's $k$; for $k$, the same regression on each member alone), each
    divided by the ensemble's 1870 value. A fractional change is large wherever the
    1870 value is near 0.
    """)
    return


@app.cell
def _(
    LABELS,
    QUANTILES,
    SEASON,
    XLINES,
    XTICKS,
    YEAR0,
    get_season_coef,
    k_wm2,
    k_wm2_member,
    plt,
    src,
):
    def frac_change(x, x_member):
        """
        Fractional change since the reference window, x(t)/x(YEAR0) - 1, for the
        ensemble and for each member (both divided by the ensemble's value).

        Args:
            - x (xr.DataArray): ensemble value, dims (year,)
            - x_member (xr.DataArray): each member's value, dims (member, year)

        Returns:
            - fx (xr.DataArray): fractional change of x, dims (year,)
            - fx_member (xr.DataArray): same for each member, dims (member, year)
        """

        ## the ensemble's value in the reference window (1870)
        x0 = x.sel(year=YEAR0)

        ## ensemble and members relative to it (unitless)
        fx = x / x0 - 1
        fx_member = x_member / x0 - 1

        return fx, fx_member

    def plot_level(v):
        """
        One cloud level's part of alpha_cloud, its k and its cloud fraction
        response, June-December mean, as fractional changes since 1870.

        Args:
            - v (str): cloud fraction ("cldlow", "cldmed" or "cldhgh" (High*))

        Returns:
            - fig (matplotlib Figure): 2 rows (linear, quadratic coefficient) x 3
              columns (alpha*_i, k_i, beta_i); k is the same in both rows (it has
              one coefficient); each row on one y-axis
        """

        ## one row per coefficient; columns alpha*, k, beta
        fig, axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")

        ## k: Jun-Dec mean of the monthly values, ensemble (year,) and each
        ## member (member, year), as fractional changes
        k_season = k_wm2.sel(predictor=v, month=SEASON).mean("month")
        k_season_member = k_wm2_member.sel(predictor=v, month=SEASON).mean("month")
        fk, fk_member = frac_change(k_season, k_season_member)

        ## one row per coefficient
        for i, param in enumerate(["T1", "T2"]):
            ## alpha*: Jun-Dec mean of the coefficient, fractional change
            fa, fa_member = frac_change(*get_season_coef("alpha_" + v, param, SEASON))

            ## beta: same
            fb, fb_member = frac_change(*get_season_coef(v, param, SEASON))

            ## each column: ensemble and the range over single-member fits (k is
            ## the same in both rows, since alpha*_2 = k beta_2 / (rho c_p H) too)
            columns = [(fa, fa_member), (fk, fk_member), (fb, fb_member)]
            for j, (fx, fx_member) in enumerate(columns):
                axs[i, j].plot(fx.year, fx, c="k")
                src.plot.plot_member_range(axs[i, j], fx_member, "k", QUANTILES)

                ## zero line
                axs[i, j].axhline(0, ls="--", c="k", lw=0.8)

                ## y-tick labels only on the left column (one y-axis per row)
                if j > 0:
                    axs[i, j].tick_params(labelleft=False)

            ## alpha* from the product of the k and beta changes (grey dashed):
            ## (1 + f_k)(1 + f_beta) - 1
            fa_prod = (1 + fk) * (1 + fb) - 1
            axs[i, 0].plot(fa_prod.year, fa_prod, c="gray", ls="--")

            ## same y-limits within the row
            src.utils.set_lims(axs[i])

        ## row labels
        axs[0, 0].set_ylabel("Lin.")
        axs[1, 0].set_ylabel("Quad.")

        ## column titles
        axs[0, 0].set_title(r"$\alpha^*$")
        axs[0, 1].set_title(r"$k$")
        axs[0, 2].set_title(r"$\beta$")

        ## figure title: the level
        fig.suptitle(LABELS[v] + ", fractional change over time")

        ## year ticks and the 2010 line; no year labels on the top row
        src.utils.add_vticks(axs.ravel(), xticks=XTICKS, xlines=XLINES)
        for ax in axs[0]:
            ax.tick_params(labelbottom=False)

        return fig

    return (plot_level,)


@app.cell
def _(plot_level, src):
    ## low cloud
    _fig = plot_level("cldlow")

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_low_jun-dec", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(plot_level, src):
    ## mid cloud
    _fig = plot_level("cldmed")

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_mid_jun-dec", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(plot_level, src):
    ## High* cloud
    _fig = plot_level("cldhgh")

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_high_jun-dec", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By calendar month

    The figures above show Jun-Dec changes; these show the absolute values and the
    seasonal cycle, in the 1870, 2010 and 2080 windows (one curve each). Three
    figures, in the order of the definitions: the level parts of
    $\alpha_\text{cloud}$, $k$, and the cloud fraction responses $\beta$.

    - **$\alpha$**: rows $\alpha_1$ (yr$^{-1}$) and $\alpha_2$ (K$^{-1}$
      yr$^{-1}$); columns $\alpha_\text{cloud}$ and each level's part $\alpha^*_i$;
      one y-axis per row.
    - **$k$** (W m$^{-2}$ %$^{-1}$): one panel per level, one y-axis.
    - **$\beta$**: rows $\beta_1$ (% K$^{-1}$; the response to small anomalies) and
      $\beta_2$ (% K$^{-2}$; the asymmetry: $\beta(+T) - \beta(-T) = 2 \beta_2 T$,
      so $\beta_2 > 0$ means a larger response per kelvin to warm anomalies);
      columns: cloud levels; one y-axis per row.

    All per kelvin of $T$. The cubic coefficients are not shown. Ensemble fits only
    (no member ranges, to keep three curves readable).
    """)
    return


@app.cell
def _(LABELS, YEARS, YEAR_COLORS, coef, coef_factor, plt, src):
    def plot_coef_by_month(titles, ylabels):
        """
        Linear and quadratic coefficients of some fitted variables by calendar
        month, one curve per window in YEARS.

        Args:
            - titles (dict of str): fitted variable (see coef_factor) -> column
              title, in column order
            - ylabels (dict of str): "T1" and "T2" -> row label (with units)

        Returns:
            - fig (matplotlib Figure): 2 rows (coefficients) x one column per
              variable; each row on one y-axis
        """

        ## one row per coefficient, one column per variable
        ncol = len(titles)
        fig, axs = plt.subplots(
            2, ncol, figsize=(2.5 * ncol, 4.5), layout="constrained", squeeze=False
        )
        for i, param in enumerate(ylabels):
            for j, v in enumerate(titles):
                ax = axs[i, j]

                ## coefficient in units per kelvin, dims (year, cycle)
                x = coef_factor(v, param) * coef[v].sel(param=param)

                ## one curve per window
                for y in YEARS:
                    ax.plot(x.cycle, x.sel(year=y), c=YEAR_COLORS[y], label=y)

                ## zero line, month ticks
                ax.axhline(0, ls="--", c="k", lw=0.8)
                ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])

                ## column titles on the top row (month labels only on the bottom)
                if i == 0:
                    ax.set_title(titles[v])
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("Month")

                ## y-tick labels only on the left column (each row shares its y-axis)
                if j > 0:
                    ax.tick_params(labelleft=False)

            ## same y-limits within a row
            src.utils.set_lims(axs[i])

            ## row label
            axs[i, 0].set_ylabel(ylabels[param])

        ## legend once
        axs[0, -1].legend(fontsize=8)

        return fig

    ## column titles shared by the alpha and beta figures
    alpha_titles = dict(swcre=r"$\alpha_\text{cloud}$")
    beta_titles = dict()
    for _v in src.data.CLOUD_VARNAMES:
        alpha_titles["alpha_" + _v] = r"$\alpha^*$, " + LABELS[_v]
        beta_titles[_v] = LABELS[_v]
    return alpha_titles, beta_titles, plot_coef_by_month


@app.cell
def _(alpha_titles, plot_coef_by_month, src):
    ## alpha_cloud and each level's part of it
    _fig = plot_coef_by_month(
        alpha_titles,
        dict(T1=r"$\alpha_1$ (yr$^{-1}$)", T2=r"$\alpha_2$ (K$^{-1}$ yr$^{-1}$)"),
    )

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_alpha_by_month", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(LABELS, YEARS, YEAR_COLORS, k_wm2, plt, src):
    ## one panel per cloud level
    _fig, _axs = plt.subplots(1, 3, figsize=(7.5, 2.4), layout="constrained")
    for _j, _v in enumerate(src.data.CLOUD_VARNAMES):
        _ax = _axs[_j]

        ## one curve per window, dims (month,)
        for _y in YEARS:
            _k = k_wm2.sel(predictor=_v, year=_y)
            _ax.plot(_k.month, _k, c=YEAR_COLORS[_y], label=_y)

        ## month ticks and labels, column title
        _ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
        _ax.set_xlabel("Month")
        _ax.set_title(LABELS[_v])

        ## y-tick labels only on the left panel (one shared y-axis)
        if _j > 0:
            _ax.tick_params(labelleft=False)

    ## same y-limits in every panel (same units), from 0
    src.utils.set_lims(_axs)
    for _ax in _axs:
        _ax.set_ylim(0, None)

    ## row label and legend
    _axs[0].set_ylabel(r"$k$ (W m$^{-2}$ %$^{-1}$)")
    _axs[-1].legend(fontsize=8)

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_k_by_month", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(beta_titles, plot_coef_by_month, src):
    ## cloud fraction responses beta
    _fig = plot_coef_by_month(
        beta_titles,
        dict(T1=r"Lin. $\beta$ (% K$^{-1}$)", T2=r"Quad. $\beta$ (% K$^{-2}$)"),
    )

    ## save
    src.plot.save_fig(
        _fig, "cloud_response_by_month", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
