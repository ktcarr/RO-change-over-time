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

    - **Cloud fraction** $C$: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (0-1, as seen from
      above, so high cloud hides lower cloud), averaged over Niño 3 (5°S-5°N,
      150°W-90°W), anomalies from the ensemble mean.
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
        N_SIGMA,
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
def _(H_ML, REMOVE_MEDIAN, T_scale, cloud, data, np, src, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## cloud response coefficients c_1, c_2, c_3 (fraction per unit non-dimensional
    ## T), dims (year, cycle, param)
    coef = dict()
    for _v in src.data.CLOUD_VARNAMES:
        coef[_v] = -src.ro.fit_alpha(data["T_3"], cloud[_v], cycle=cycle)

    ## cloud part of the shortwave feedback, as in sw_clearsky_cloud.py (yr^-1)
    _Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=["swcre"], H=H_ML, remove_median=REMOVE_MEDIAN
    )
    coef["swcre"] = src.ro.fit_alpha(data["T_3"], _Q["swcre"], cycle=cycle)
    return (coef,)


@app.cell
def _(CASES, N_SIGMA, T_scale, coef, data, src, xr):
    ## response (or feedback) on warm, neutral and cold anomalies,
    ## dims (case, year, cycle)
    coef_at = xr.Dataset()
    for _v, _coef in coef.items():
        _cases = []
        for _case, _sign in CASES.items():
            _cases.append(src.ro.get_alpha_at(_coef, data, n_sigma=_sign * N_SIGMA))
        coef_at[_v] = xr.concat(_cases, dim="case")
    coef_at = coef_at.assign_coords(case=list(CASES))

    ## clouds in % per kelvin of T: fraction per unit T / T_scale (K), times 100
    for _v in src.data.CLOUD_VARNAMES:
        coef_at[_v] = 100 * coef_at[_v] / T_scale
    return (coef_at,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time

    Each panel: the response on warm, neutral and cold anomalies, averaged over the
    12 calendar months. Left: the cloud part of the shortwave feedback
    $\alpha_\text{cloud}$ (yr$^{-1}$; positive damps $T$). Others: the cloud
    fraction responses $c(T)$ (% K$^{-1}$; positive means more cloud over warm
    water), sharing one y-axis.
    """)
    return


@app.cell
def _(CASES, COLORS, LABELS, N_SIGMA, XLINES, XTICKS, coef_at, plt, src):
    ## annual mean of the monthly responses, dims (case, year)
    _ann = coef_at.mean("cycle")

    ## panels: alpha_cloud, then one per cloud level
    _panels = ["swcre"] + src.data.CLOUD_VARNAMES
    _titles = dict(swcre=r"$\alpha_\text{cloud}$", **LABELS)

    ## one curve per anomaly size
    _fig, _axs = plt.subplots(1, 4, figsize=(9, 2.5), layout="constrained")
    for _ax, _v in zip(_axs, _panels):
        for _case, _sign in CASES.items():
            _label = rf"$T={_sign * N_SIGMA:+g}\sigma$" if _sign else "$T=0$"
            _ax.plot(_ann.year, _ann[_v].sel(case=_case), c=COLORS[_case], label=_label)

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
    1.23 K).
    """)
    return


@app.cell
def _(LABELS, T_scale, XLINES, XTICKS, coef, plt, src):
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

            ## annual mean of the monthly coefficient, dims (year,)
            _x = _factors[_v][_param] * coef[_v].sel(param=_param).mean("cycle")
            _ax.plot(_x.year, _x, c="k")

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
