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
    - **Centering**: as for $T$ and the fluxes, each window's mean is removed from
      $C$ for each calendar month (over members and years).
    - **Fit**: in each window and calendar month, the cubic fit
      $C = c_1 T + c_2 T^2 + c_3 T^3$ (least squares, pooling the 100 members and 40
      years; `src.ro.fit_alpha` with the sign flipped), with $T$ non-dimensional
      (divided by its standard deviation over all months, 1.23 K), like the
      feedback fits.
    - **Response** $c(T) = C(T)/T = c_1 + c_2 T + c_3 T^2$: the change in cloud
      fraction per kelvin of $T$ for an anomaly of size $T$ (in % K$^{-1}$,
      converting $T$ back to kelvin). Evaluated at $T = +1.5\sigma$, $0$,
      $-1.5\sigma$ ($\sigma$: standard deviation of $T$ for that calendar month,
      averaged over windows), as for $\alpha$. At $T = 0$ it is the linear response
      $c_1$.
    - **Signs**: $c > 0$ means more cloud when $T$ is warm (and less when it is
      cold, for the linear part). More cloud blocks more sunlight, so $c > 0$ goes
      with a damping $\alpha_\text{cloud} > 0$, if the cloud's shortwave effect per
      unit fraction is the same at every level (it is not: high and low clouds
      differ in thickness and albedo).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/cloud_response_over_time.pdf`,
    `SAVE_FP/cloud_feedback/cloud_response_over_time_coefs.pdf`,
    `SAVE_FP/cloud_feedback/cloud_response_by_month.pdf`.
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
def _():
    ## mixed-layer depth (m) for converting the cloud shortwave effect to a
    ## warming rate (only for the alpha_cloud panel)
    H_ML = 50

    ## center each window and calendar month on its mean, as in the revised RO fits
    REMOVE_MEDIAN = False

    ## anomaly size for warm and cold events, in standard deviations
    N_SIGMA = 1.5

    ## uncertainty: bootstrap samples (members drawn with replacement), and the
    ## quantiles shown for the bootstrap and for the spread over members
    N_BOOT = 200
    QUANTILES = [0.1, 0.9]

    ## display names of the cloud fractions
    LABELS = dict(cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High cloud")

    ## anomaly sizes (in N_SIGMA units), their names and colors
    CASES = dict(warm=1, neutral=0, cold=-1)
    COLORS = dict(warm="r", neutral="k", cold="b")

    ## windows shown in the by-month figure
    YEARS = [1870, 2010, 2080]

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]
    return (
        CASES,
        COLORS,
        H_ML,
        LABELS,
        N_BOOT,
        N_SIGMA,
        QUANTILES,
        REMOVE_MEDIAN,
        XLINES,
        XTICKS,
        YEARS,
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
def _(H_ML, N_BOOT, REMOVE_MEDIAN, T_scale, cloud, data, np, src, xr):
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

    ## coefficients (c_1, c_2, c_3, or alpha_1, alpha_2, alpha_3), fitted on all
    ## members (dims (year, cycle, param)), on each member alone (dims (member,
    ## ...)), and on bootstrap samples of the members (dims (sample, ...))
    coef = dict()
    coef_member = dict()
    coef_boot = dict()
    for _v, _sign in _signs.items():
        ## predictor T and the response, dims (member, year, time)
        _T, _y = data["T_3"], _responses[_v]

        ## all members pooled
        coef[_v] = _sign * src.ro.fit_alpha(_T, _y, cycle=cycle)

        ## each member alone
        coef_member[_v] = _sign * src.ro.fit_alpha_by_member(_T, _y, cycle=cycle)

        ## bootstrap samples of the members
        coef_boot[_v] = _sign * src.ro.fit_alpha_bootstrap(
            _T, _y, cycle=cycle, n_boot=N_BOOT
        )
    return coef, coef_boot, coef_member


@app.cell
def _(CASES, N_SIGMA, T_scale, coef, coef_boot, coef_member, data, src, xr):
    def _get_cases(coefs):
        """
        Response (or feedback) on warm, neutral and cold anomalies, annual mean of
        the monthly values; clouds converted to % per kelvin of T.

        Args:
            - coefs (dict of xr.DataArray): coefficients of each variable, dims
              (..., year, cycle, param)

        Returns:
            - at (xr.Dataset): one variable per key, dims (case, ..., year)
        """

        ## each variable at each anomaly size, dims (case, ..., year, cycle)
        at = xr.Dataset()
        for v, c in coefs.items():
            cases = []
            for sign in CASES.values():
                cases.append(src.ro.get_alpha_at(c, data, n_sigma=sign * N_SIGMA))
            at[v] = xr.concat(cases, dim="case")
        at = at.assign_coords(case=list(CASES))

        ## clouds in % per kelvin of T: fraction per unit T / T_scale (K), x 100
        for v in src.data.CLOUD_VARNAMES:
            at[v] = 100 * at[v] / T_scale

        ## annual mean of the monthly values
        return at.mean("cycle")

    ## all members, each member, bootstrap samples
    coef_at = _get_cases(coef)
    coef_at_member = _get_cases(coef_member)
    coef_at_boot = _get_cases(coef_boot)
    return coef_at, coef_at_boot, coef_at_member


@app.cell
def _(QUANTILES):
    def plot_bounds(ax, x_boot, x_member, color):
        """
        Uncertainty of one curve: the bootstrap range shaded, the range over
        members as thin dashed lines (QUANTILES of each).

        Args:
            - ax (matplotlib Axes): panel to draw in
            - x_boot (xr.DataArray): bootstrap values, dims (sample, year)
            - x_member (xr.DataArray): per-member values, dims (member, year)
            - color (str): color of the shading and lines

        Returns:
            - None
        """

        ## bootstrap range, shaded
        q_boot = x_boot.quantile(QUANTILES, dim="sample")
        ax.fill_between(
            q_boot.year, q_boot[0], q_boot[1], color=color, alpha=0.25, lw=0
        )

        ## range over members, thin dashed lines
        q_member = x_member.quantile(QUANTILES, dim="member")
        for q in q_member:
            ax.plot(q.year, q, c=color, ls="--", lw=0.6)

    return (plot_bounds,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time

    Each panel: the response on warm, neutral and cold anomalies, averaged over the
    12 calendar months. Left: the cloud part of the shortwave feedback
    $\alpha_\text{cloud}$ (yr$^{-1}$; positive damps $T$). Others: the cloud
    fraction responses $c(T)$ (% K$^{-1}$; positive means more cloud over warm
    water), sharing one y-axis.

    Uncertainty (10th-90th percentiles): shaded, the bootstrap over members (the
    100 members drawn with replacement and refitted, 200 times: the sampling
    uncertainty of the solid curve); thin dashed, the spread of the fits to each
    member alone (40 years each: how far one 40-year record could stray from the
    ensemble fit).
    """)
    return


@app.cell
def _(
    CASES,
    COLORS,
    LABELS,
    N_SIGMA,
    XLINES,
    XTICKS,
    coef_at,
    coef_at_boot,
    coef_at_member,
    plot_bounds,
    plt,
    src,
):
    ## panels: alpha_cloud, then one per cloud level
    _panels = ["swcre"] + src.data.CLOUD_VARNAMES
    _titles = dict(swcre=r"$\alpha_\text{cloud}$", **LABELS)

    ## one curve per anomaly size, with its uncertainty
    _fig, _axs = plt.subplots(1, 4, figsize=(9, 2.5), layout="constrained")
    for _ax, _v in zip(_axs, _panels):
        for _case, _sign in CASES.items():
            ## ensemble fit (annual mean), dims (year,)
            _label = rf"$T={_sign * N_SIGMA:+g}\sigma$" if _sign else "$T=0$"
            _x = coef_at[_v].sel(case=_case)
            _ax.plot(_x.year, _x, c=COLORS[_case], label=_label)

            ## bootstrap and per-member ranges
            plot_bounds(
                _ax,
                coef_at_boot[_v].sel(case=_case),
                coef_at_member[_v].sel(case=_case),
                COLORS[_case],
            )

        ## title and zero line
        _ax.set_title(_titles[_v])
        _ax.axhline(0, ls="--", c="k", lw=0.8)

    ## the cloud panels share y-limits; tick labels only on the first of them
    src.utils.set_lims(_axs[1:])
    for _ax in _axs[2:]:
        _ax.tick_params(labelleft=False)

    ## y-labels and legend
    _axs[0].set_ylabel(r"Feedback (yr$^{-1}$)")
    _axs[1].set_ylabel(r"Response (% K$^{-1}$)")
    _axs[-1].legend(fontsize=8)

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(_fig, "cloud_response_over_time", subdir="cloud_feedback")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time: linear and quadratic coefficients

    The same as above, split into coefficients instead of anomaly sizes. Rows: the
    linear coefficient (the response to small anomalies, the same for warm and
    cold) and the quadratic coefficient (the asymmetry: the response to $+T$ minus
    that to $-T$ is twice the quadratic coefficient times $T$), each averaged over
    the 12 calendar months. Left column: $\alpha_\text{cloud}$ ($\alpha_1$ in
    yr$^{-1}$, $\alpha_2$ in K$^{-1}$ yr$^{-1}$); others: the cloud fractions
    ($c_1$ in % K$^{-1}$, $c_2$ in % K$^{-2}$), sharing one y-axis per row. All
    per kelvin of $T$ (the fit's non-dimensional $T$ divided by $T_\text{scale}$ =
    1.23 K). Uncertainty as above: shaded, bootstrap over members; thin dashed,
    spread over single-member fits (10th-90th percentiles).
    """)
    return


@app.cell
def _(
    LABELS,
    T_scale,
    XLINES,
    XTICKS,
    coef,
    coef_boot,
    coef_member,
    plot_bounds,
    plt,
    src,
):
    ## panels: alpha_cloud, then one per cloud level
    _panels = ["swcre"] + src.data.CLOUD_VARNAMES
    _titles = dict(swcre=r"$\alpha_\text{cloud}$", **LABELS)

    ## factors to units per kelvin: alpha in yr^-1 (alpha_2 per K); clouds in %
    _factors = dict()
    for _v in _panels:
        if _v == "swcre":
            _factors[_v] = dict(T1=1.0, T2=1.0 / T_scale)
        else:
            _factors[_v] = dict(T1=100 / T_scale, T2=100 / T_scale**2)

    ## row labels: for alpha (left column) and for the clouds (second column)
    _ylabels = dict(
        T1=[r"Lin. $\alpha$ (yr$^{-1}$)", r"Lin. $c$ (% K$^{-1}$)"],
        T2=[r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)", r"Quad. $c$ (% K$^{-2}$)"],
    )

    ## one row per coefficient, one column per panel
    _fig, _axs = plt.subplots(2, 4, figsize=(9, 4.5), layout="constrained")
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, _v in enumerate(_panels):
            _ax = _axs[_i, _j]

            ## annual mean of the monthly coefficient (ensemble fit), dims (year,)
            _f = _factors[_v][_param]
            _x = _f * coef[_v].sel(param=_param).mean("cycle")
            _ax.plot(_x.year, _x, c="k")

            ## bootstrap and per-member ranges of the same
            plot_bounds(
                _ax,
                _f * coef_boot[_v].sel(param=_param).mean("cycle"),
                _f * coef_member[_v].sel(param=_param).mean("cycle"),
                "k",
            )

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row (year labels only on the bottom row)
            if _i == 0:
                _ax.set_title(_titles[_v])

        ## the cloud panels share y-limits; tick labels only on the first of them
        src.utils.set_lims(_axs[_i, 1:])
        for _ax in _axs[_i, 2:]:
            _ax.tick_params(labelleft=False)

        ## row labels
        _axs[_i, 0].set_ylabel(_ylabels[_param][0])
        _axs[_i, 1].set_ylabel(_ylabels[_param][1])

    ## year ticks and the 2010 line; no year labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## save
    src.plot.save_fig(_fig, "cloud_response_over_time_coefs", subdir="cloud_feedback")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By calendar month

    Rows: the linear coefficient $c_1$ (% K$^{-1}$; the response to small
    anomalies, the same for warm and cold) and the quadratic coefficient $c_2$
    (% K$^{-2}$; the asymmetry: $c(+T) - c(-T) = 2 c_2 T$, so $c_2 > 0$ means a
    larger response per kelvin to warm anomalies). Both converted to kelvin of $T$
    (divided by $T_\text{scale}$ = 1.23 K once and twice). Columns: cloud levels;
    one curve per window (1870, 2010, 2080). The cubic coefficient $c_3$ is not
    shown. The matching rows for $\alpha_\text{cloud}$ are in
    `sw_clearsky_cloud_by_month.pdf`.
    """)
    return


@app.cell
def _(LABELS, T_scale, YEARS, coef, plt, src):
    ## rows: linear and quadratic coefficients, with their row labels
    _params = dict(T1=r"Lin. $c$ (% K$^{-1}$)", T2=r"Quad. $c$ (% K$^{-2}$)")

    ## factors to % per kelvin: c_1 multiplies T / T_scale, c_2 (T / T_scale)^2
    _factors = dict(T1=100 / T_scale, T2=100 / T_scale**2)

    ## one row per coefficient, one column per cloud level
    _fig, _axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_params):
        for _j, _v in enumerate(src.data.CLOUD_VARNAMES):
            _ax = _axs[_i, _j]

            ## one curve per window
            for _y in YEARS:
                _ax.plot(
                    coef[_v].cycle,
                    _factors[_param] * coef[_v].sel(param=_param, year=_y),
                    label=_y,
                )

            ## zero line, month ticks
            _ax.axhline(0, ls="--", c="k", lw=0.8)
            _ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])

            ## column titles on the top row (month labels only on the bottom row)
            if _i == 0:
                _ax.set_title(LABELS[_v])
                _ax.tick_params(labelbottom=False)
            else:
                _ax.set_xlabel("Month")

            ## y-tick labels only on the left column (each row shares its y-axis)
            if _j > 0:
                _ax.tick_params(labelleft=False)

        ## same y-limits within a row (the two coefficients have different units)
        src.utils.set_lims(_axs[_i])

        ## row label
        _axs[_i, 0].set_ylabel(_params[_param])

    ## legend once
    _axs[0, -1].legend(fontsize=8)

    ## save
    src.plot.save_fig(_fig, "cloud_response_by_month", subdir="cloud_feedback")
    _fig
    return


if __name__ == "__main__":
    app.run()
