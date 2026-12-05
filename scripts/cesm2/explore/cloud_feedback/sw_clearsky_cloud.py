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
    # Shortwave feedback: clear-sky and cloud parts (CESM2)

    Issue #3 (cloud feedback analysis). Splits ENSO's shortwave feedback
    $\alpha_\text{SW}$ over Niño 3 into the part from clear-sky shortwave and the
    part from clouds, in each 40-year window of the RO fits (centered every 10
    years, 1870-2080).

    - **Fluxes** (Niño 3 average, anomalies from the ensemble mean, positive into the
      ocean): all-sky net shortwave `fsns`; clear-sky net shortwave `fsnsc` (the
      shortwave if there were no clouds); the cloud effect `swcre` = `fsns` - `fsnsc`
      (negative where clouds block sunlight).
    - **Feedback** $\alpha$: each flux $F$ is converted to the warming rate it gives a
      50 m mixed layer, $Q = F / (\rho c_p H)$, and divided by the standard deviation
      of $T$ (the Niño 3 SST index), like $dT/dt$ in the RO. In each window and
      calendar month, the cubic fit $Q = -(\alpha_1 T + \alpha_2 T^2 + \alpha_3 T^3)$
      (least squares, pooling the 100 members and 40 years; `src.ro.fit_alpha`) gives
      the feedback $\alpha(T) = \alpha_1 + \alpha_2 T + \alpha_3 T^2$, in yr$^{-1}$.
      Positive $\alpha$ damps $T$. Same fit as `fig:RO-experiments_alpha`, but with
      each window's mean (not median) removed from $T$ and the fluxes for each
      calendar month, as in the revised RO fits (#1: the RO's mean state then
      matches CESM2's).
    - **Warm, neutral, cold**: $\alpha(T)$ at $T = +1.5\sigma$, $0$, $-1.5\sigma$,
      where $\sigma$ is the standard deviation of $T$ for that calendar month
      (averaged over windows), as in `fig:gr-over-time`. At $T = 0$ it is the linear
      feedback $\alpha_1$.
    - The fit and the mean removal are linear in the flux, so $\alpha_\text{SW} =
      \alpha_\text{clear} + \alpha_\text{cloud}$ (checked below).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/sw_clearsky_cloud_over_time.pdf` (and `.png`),
    `SAVE_FP/cloud_feedback/figs/sw_clearsky_cloud_over_time_coefs.pdf` (and `.png`),
    `SAVE_FP/cloud_feedback/figs/sw_clearsky_cloud_by_month.pdf` (and `.png`).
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

    ## this project's modules: plotting, RO data and feedback fits
    import src.plot
    import src.ro

    ## older general utilities (axis limits, vertical lines)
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
    ## mixed-layer depth (m) for converting the fluxes to warming rates
    H_ML = 50

    ## center each window and calendar month on its mean (False) or median (True);
    ## the mean, as in the revised RO fits (#1)
    REMOVE_MEDIAN = False

    ## anomaly size for warm and cold events, in standard deviations
    N_SIGMA = 1.5

    ## quantiles of the spread over single-member fits
    QUANTILES = [0.1, 0.9]

    ## fluxes: all-sky shortwave, clear-sky shortwave, cloud effect
    FLUX_TYPES = ["fsns", "fsnsc", "swcre"]
    LABELS = dict(fsns="All-sky SW", fsnsc="Clear-sky SW", swcre="Cloud SW effect")

    ## anomaly sizes (in N_SIGMA units), their names and colors
    CASES = dict(warm=1, neutral=0, cold=-1)
    COLORS = dict(warm="r", neutral="k", cold="b")

    ## windows shown in the by-month figure
    YEARS = [1870, 2010, 2080]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## calendar months of the June-December mean (the RO's growth season)
    SEASON = [6, 7, 8, 9, 10, 11, 12]
    return (
        CASES,
        COLORS,
        FLUX_TYPES,
        H_ML,
        LABELS,
        N_SIGMA,
        QUANTILES,
        REMOVE_MEDIAN,
        SEASON,
        XLINES,
        XTICKS,
        YEARS,
        YEAR_COLORS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit the feedbacks
    """)
    return


@app.cell
def _(FLUX_TYPES, H_ML, REMOVE_MEDIAN, np, src, xr):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)

    ## shortwave fluxes over Niño 3 in the same units, windows and centering as T
    Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=FLUX_TYPES, H=H_ML, remove_median=REMOVE_MEDIAN
    )

    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## feedback of each flux: alpha_1, alpha_2, alpha_3, fitted on all members
    ## (dims (year, cycle, param)) and on each member alone (dims (member, ...))
    alpha = dict()
    alpha_member = dict()
    for _flux_type in FLUX_TYPES:
        ## the flux, in memory (the member fits read it 100 times)
        _Q = Q[_flux_type].load()

        ## all members pooled
        alpha[_flux_type] = src.ro.fit_alpha(data["T_3"], _Q, cycle=cycle)

        ## each member alone
        alpha_member[_flux_type] = src.ro.fit_alpha_by_member(
            data["T_3"], _Q, cycle=cycle
        )
    return T_scale, alpha, alpha_member, data


@app.cell
def _(alpha, mo, np):
    ## mismatch of the split: all-sky minus (clear-sky + cloud), each coefficient
    _mismatch = alpha["fsns"] - (alpha["fsnsc"] + alpha["swcre"])

    ## largest mismatch, against the largest all-sky coefficient (yr^-1)
    _max_mismatch = float(np.abs(_mismatch).max())
    _max_alpha = float(np.abs(alpha["fsns"]).max())

    ## report
    mo.md(
        f"Largest |α_SW − (α_clear + α_cloud)| over windows, months and "
        f"coefficients: {_max_mismatch:.2e} yr⁻¹ (largest |α_SW| coefficient: "
        f"{_max_alpha:.2f} yr⁻¹)."
    )
    return


@app.cell
def _(CASES, FLUX_TYPES, N_SIGMA, alpha, data, src, xr):
    ## feedback on warm, neutral and cold anomalies, dims (case, year, cycle)
    alpha_at = xr.Dataset()
    for _flux_type in FLUX_TYPES:
        _cases = []
        for _case, _sign in CASES.items():
            _cases.append(
                src.ro.get_alpha_at(alpha[_flux_type], data, n_sigma=_sign * N_SIGMA)
            )
        alpha_at[_flux_type] = xr.concat(_cases, dim="case")
    alpha_at = alpha_at.assign_coords(case=list(CASES))
    return (alpha_at,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time

    Each panel: one flux's feedback on warm, neutral and cold anomalies, averaged
    over the 12 calendar months.
    """)
    return


@app.cell
def _(
    CASES,
    COLORS,
    FLUX_TYPES,
    LABELS,
    N_SIGMA,
    XLINES,
    XTICKS,
    alpha_at,
    plt,
    src,
):
    ## annual mean of the monthly feedbacks, dims (case, year)
    _alpha_ann = alpha_at.mean("cycle")

    ## one panel per flux, one curve per anomaly size
    _fig, _axs = plt.subplots(1, 3, figsize=(7.5, 2.5), layout="constrained")
    for _ax, _flux_type in zip(_axs, FLUX_TYPES):
        for _case, _sign in CASES.items():
            _label = rf"$T={_sign * N_SIGMA:+g}\sigma$" if _sign else "$T=0$"
            _ax.plot(
                _alpha_ann.year,
                _alpha_ann[_flux_type].sel(case=_case),
                c=COLORS[_case],
                label=_label,
            )

        ## title and zero line
        _ax.set_title(LABELS[_flux_type])
        _ax.axhline(0, ls="--", c="k", lw=0.8)

    ## same y-limits in every panel; y-label on the first, legend on the last
    src.utils.set_lims(_axs)
    _axs[0].set_ylabel(r"Feedback $\alpha$ (yr$^{-1}$)")
    _axs[-1].legend(fontsize=8)

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(
        _fig, "sw_clearsky_cloud_over_time", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time: linear and quadratic coefficients

    The same as above, split into coefficients instead of anomaly sizes. Rows: the
    linear coefficient $\alpha_1$ (yr$^{-1}$; the feedback on small anomalies, the
    same for warm and cold) and the quadratic coefficient $\alpha_2$
    (K$^{-1}$ yr$^{-1}$; the asymmetry, $\alpha(+T) - \alpha(-T) = 2\alpha_2 T$),
    each averaged over the 12 calendar months; one y-axis per row. $\alpha_2$ is per
    kelvin of $T$ (the fit's coefficient divided by $T_\text{scale}$ = 1.23 K).
    Thin dashed: 10th-90th percentiles of the same fit to each member alone (40
    years each: how far one 40-year record could stray from the ensemble fit).
    """)
    return


@app.cell
def _(
    FLUX_TYPES,
    LABELS,
    QUANTILES,
    T_scale,
    XLINES,
    XTICKS,
    alpha,
    alpha_member,
    plt,
    src,
):
    ## rows: linear and quadratic coefficients, with their row labels
    _params = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## factors to dimensional units: alpha_2 multiplies T / T_scale, so dividing by
    ## T_scale (K) makes it per kelvin
    _factors = dict(T1=1.0, T2=1.0 / T_scale)

    ## one row per coefficient, one column per flux
    _fig, _axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_params):
        for _j, _flux_type in enumerate(FLUX_TYPES):
            _ax = _axs[_i, _j]

            ## annual mean of the monthly coefficient, dims (year,)
            _x = _factors[_param] * alpha[_flux_type].sel(param=_param).mean("cycle")
            _ax.plot(_x.year, _x, c="k")

            ## spread over single-member fits of the same, dims (member, year)
            _x_member = alpha_member[_flux_type].sel(param=_param).mean("cycle")
            src.plot.plot_member_range(
                _ax, _factors[_param] * _x_member, "k", QUANTILES
            )

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row
            if _i == 0:
                _ax.set_title(LABELS[_flux_type])

            ## y-tick labels only on the left column (each row shares its y-axis)
            if _j > 0:
                _ax.tick_params(labelleft=False)

        ## same y-limits within a row (the two coefficients have different units)
        src.utils.set_lims(_axs[_i])

        ## row label
        _axs[_i, 0].set_ylabel(_params[_param])

    ## year ticks and the 2010 line; no year labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## save
    src.plot.save_fig(
        _fig,
        "sw_clearsky_cloud_over_time_coefs",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Over time: coefficients, June-December mean

    As above, with each coefficient averaged over the June-December fits instead of
    all 12 calendar months (the season in which ENSO grows).
    """)
    return


@app.cell
def _(
    FLUX_TYPES,
    LABELS,
    QUANTILES,
    SEASON,
    T_scale,
    XLINES,
    XTICKS,
    alpha,
    alpha_member,
    plt,
    src,
):
    ## rows: linear and quadratic coefficients, with their row labels
    _params = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## factors to dimensional units: alpha_2 multiplies T / T_scale, so dividing by
    ## T_scale (K) makes it per kelvin
    _factors = dict(T1=1.0, T2=1.0 / T_scale)

    ## one row per coefficient, one column per flux
    _fig, _axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_params):
        for _j, _flux_type in enumerate(FLUX_TYPES):
            _ax = _axs[_i, _j]

            ## June-December mean of the monthly coefficient, dims (year,)
            _alpha = alpha[_flux_type].sel(param=_param, cycle=SEASON)
            _x = _factors[_param] * _alpha.mean("cycle")
            _ax.plot(_x.year, _x, c="k")

            ## spread over single-member fits of the same, dims (member, year)
            _alpha_member = alpha_member[_flux_type].sel(param=_param, cycle=SEASON)
            src.plot.plot_member_range(
                _ax, _factors[_param] * _alpha_member.mean("cycle"), "k", QUANTILES
            )

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row
            if _i == 0:
                _ax.set_title(LABELS[_flux_type])

            ## y-tick labels only on the left column (each row shares its y-axis)
            if _j > 0:
                _ax.tick_params(labelleft=False)

        ## same y-limits within a row (the two coefficients have different units)
        src.utils.set_lims(_axs[_i])

        ## row label
        _axs[_i, 0].set_ylabel(_params[_param])

    ## year ticks and the 2010 line; no year labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=XTICKS, xlines=XLINES)
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## save
    src.plot.save_fig(
        _fig,
        "sw_clearsky_cloud_over_time_coefs_jun-dec",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By calendar month

    Rows: the linear coefficient $\alpha_1$ (the feedback on small anomalies, the
    same for warm and cold) and the quadratic coefficient $\alpha_2$ (the asymmetry:
    the feedback on $+T$ minus that on $-T$ is $2\alpha_2 T$, so $\alpha_2 > 0$
    means stronger damping of warm anomalies). The fit uses non-dimensional $T$
    (divided by the standard deviation of $T$ over all months, 1.23 K); here
    $\alpha_2$ is divided by that standard deviation, so it is per kelvin of $T$
    (K$^{-1}$ yr$^{-1}$). Columns: fluxes; one curve per window (1870, 2010, 2080).
    The cubic coefficient $\alpha_3$ (symmetric) is not shown.
    """)
    return


@app.cell
def _(FLUX_TYPES, LABELS, T_scale, YEARS, YEAR_COLORS, alpha, plt, src):
    ## rows: linear and quadratic coefficients, with their row labels
    _params = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## factors to dimensional units: alpha_1 is already in yr^-1; alpha_2 multiplies
    ## T / T_scale, so dividing by T_scale (K) makes it per kelvin
    _factors = dict(T1=1.0, T2=1.0 / T_scale)

    ## one row per coefficient, one column per flux
    _fig, _axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_params):
        for _j, _flux_type in enumerate(FLUX_TYPES):
            _ax = _axs[_i, _j]

            ## one curve per window
            for _y in YEARS:
                _ax.plot(
                    alpha[_flux_type].cycle,
                    _factors[_param] * alpha[_flux_type].sel(param=_param, year=_y),
                    c=YEAR_COLORS[_y],
                    label=_y,
                )

            ## zero line, month ticks
            _ax.axhline(0, ls="--", c="k", lw=0.8)
            _ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])

            ## column titles on the top row (month labels only on the bottom row)
            if _i == 0:
                _ax.set_title(LABELS[_flux_type])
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
    src.plot.save_fig(
        _fig, "sw_clearsky_cloud_by_month", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
