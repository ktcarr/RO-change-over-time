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
    # Cloud fraction response to ENSO's SST anomaly along the equator (CESM2)

    Issue #3 (cloud feedback analysis). The linear and quadratic coefficients of the
    low, mid and high cloud response to the Niño 3 SST anomaly $T$, at each
    longitude along the equator, in the 1870, 2010 and 2080 windows: the
    counterpart of the climatology profiles of `cloud_climatology.py` (Figure 1).

    - **Cloud fraction** $C$: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (0-1; "vertically
      integrated" cloud within each level's pressure band only), anomalies from the
      ensemble mean, averaged over 5°S-5°N at each longitude (120°E-80°W).
    - **Centering**: each window's mean is removed for each calendar month (over
      members and years), for $T$ and $C$, as in `cloud_response.py`.
    - **Fit**: at each longitude, in each window and calendar month, the cubic fit
      $C = c_1 T + c_2 T^2 + c_3 T^3$ on the Niño 3 $T$ (the same $T$ at every
      longitude), pooling the 100 members and 40 years, with $T$ non-dimensional
      (divided by $T_\text{scale}$ = 1.23 K; `src.ro.fit_alpha` with the sign
      flipped). Converted to kelvin: $c_1$ in % K$^{-1}$, $c_2$ in % K$^{-2}$.
    - **Season**: the June-December mean of the monthly coefficients, as in
      Figure 1.
    - **Signs**: $c_1 > 0$: more cloud over warm water; $c_2 > 0$: the cloud
      increase on warm anomalies is larger than the decrease on cold ones (or the
      cloud decrease on warm anomalies smaller than the increase on cold ones).
    - **Second figure**: the total response $c(T) = c_1 + c_2 T + c_3 T^2$
      (% K$^{-1}$) at $T = +1.5\sigma$, $0$, $-1.5\sigma$ ($\sigma$: standard
      deviation of $T$ for each calendar month, averaged over windows, as in
      `cloud_response.py`), in the 2010 window, next to the cloud part of the
      shortwave feedback $\alpha_\text{cloud}(T)$ (yr$^{-1}$; the same fit to the
      surface shortwave cloud effect `fsns - fsnsc` as a warming rate of a 50 m
      mixed layer, positive damps $T$) at each longitude. $\alpha_\text{cloud} < 0$
      means the clouds amplify $T$ there.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/cloud_response_profiles.pdf` and
    `SAVE_FP/cloud_feedback/figs/cloud_response_profiles_cases.pdf` (and `.png`).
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

    ## this project's modules: data loading, plotting, RO fits
    import src.data
    import src.plot
    import src.ro

    ## equatorial profiles (5°S-5°N average at each longitude)
    import src.indices

    ## older general utilities (windows, EOF reconstruction, axis limits, lines)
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
    ## longitudes of the equatorial profile (degrees east), as in Figure 1
    LONS_PROFILE = (120, 280)

    ## Niño 3's longitudes (degrees east), marked on the panels
    LONS_EAST = (210, 270)

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## calendar months averaged: June-December, as in Figure 1
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows shown
    YEARS = [1870, 2010, 2080]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## display names of the cloud fractions
    LABELS = dict(cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High cloud")

    ## mixed-layer depth (m) for converting the cloud shortwave effect to a
    ## warming rate (alpha_cloud)
    H_ML = 50

    ## anomaly size for warm and cold events, in standard deviations
    N_SIGMA = 1.5

    ## anomaly sizes (in N_SIGMA units), their names and colors
    CASES = dict(warm=1, neutral=0, cold=-1)
    COLORS = dict(warm="r", neutral="k", cold="b")

    ## window of the warm/neutral/cold figure
    CASE_YEAR = 2010
    return (
        CASES,
        CASE_YEAR,
        COLORS,
        H_ML,
        LABELS,
        LONS_EAST,
        LONS_PROFILE,
        N_SIGMA,
        REMOVE_MEDIAN,
        SEASON,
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
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


@app.cell
def _(LONS_PROFILE, REMOVE_MEDIAN, src):
    ## cloud fraction anomalies: EOF scores and patterns
    _, _anom = src.data.load_eofs(src.data.CLOUD_VARNAMES)

    ## equatorial profiles (5°S-5°N average at each longitude), dims
    ## (member, time, longitude); reconstructed from the patterns' profiles
    cloud = src.utils.reconstruct_wrapper(
        _anom, fn=lambda x: src.indices.get_eq_profile(x, lons=LONS_PROFILE)
    )

    ## cut into the RO windows, dims (member, year, time, longitude); full windows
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


@app.cell
def _(H_ML, LONS_PROFILE, REMOVE_MEDIAN, T_scale, src):
    ## all-sky and clear-sky net surface shortwave anomalies: EOF scores, patterns
    _, _anom = src.data.load_eofs(["fsns", "fsnsc"])

    ## equatorial profiles (W m^-2, positive into the ocean, as in
    ## src.data.load_F), dims (member, time, longitude)
    _sw = src.utils.reconstruct_wrapper(
        _anom, fn=lambda x: src.indices.get_eq_profile(x, lons=LONS_PROFILE)
    )

    ## cloud shortwave effect, as the non-dimensional warming rate of the mixed
    ## layer (yr^-1), as in src.ro.load_ro_flux_data
    swcre = src.data.flux_to_tendency(_sw["fsns"] - _sw["fsnsc"], H=H_ML) / T_scale

    ## cut into the RO windows, dims (member, year, time, longitude); full windows
    swcre = src.utils.get_windowed(
        swcre, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    swcre = swcre.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month
    if REMOVE_MEDIAN:
        _center = swcre.groupby("time.month").median(["time", "member"])
    else:
        _center = swcre.groupby("time.month").mean(["time", "member"])

    ## remove it
    swcre = (swcre.groupby("time.month") - _center).load()
    return (swcre,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Fit the responses

    `fit_alpha` fits every longitude at once on the same $T$ and returns minus the
    coefficients, so the cloud response is minus its output.
    """
    )
    return


@app.cell
def _(SEASON, T_scale, YEARS, cloud, data, np, src, swcre, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## coefficients c_1, c_2, c_3 (non-dimensional T), dims
    ## (year, cycle, param, longitude); sign flipped for the clouds (positive:
    ## more cloud), kept for alpha_cloud (positive damps T)
    coef = xr.Dataset()
    for _v in src.data.CLOUD_VARNAMES:
        coef[_v] = -src.ro.fit_alpha(data["T_3"], cloud[_v], cycle=cycle)
    coef["swcre"] = src.ro.fit_alpha(data["T_3"], swcre, cycle=cycle)

    ## clouds only, June-December mean in the shown windows, dims
    ## (year, param, longitude)
    _coef = coef[src.data.CLOUD_VARNAMES].sel(cycle=SEASON, year=YEARS).mean("cycle")

    ## per kelvin, in %: c_1 in % K^-1, c_2 in % K^-2
    c1 = 100 * _coef.sel(param="T1") / T_scale
    c2 = 100 * _coef.sel(param="T2") / T_scale**2
    return c1, c2, coef


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Figure

    Top: linear coefficient $c_1$; bottom: quadratic coefficient $c_2$; one column
    per cloud level, one curve per window. Dashed lines: Niño 3's longitudes.
    """
    )
    return


@app.cell
def _(LABELS, LONS_EAST, YEARS, YEAR_COLORS, c1, c2, plt, src):
    ## one row per coefficient, one column per cloud level
    _fig, _axs = plt.subplots(2, 3, figsize=(7.5, 4.5), layout="constrained")

    ## coefficients and row labels
    _rows = [c1, c2]
    _ylabels = [r"Lin. $c$ (% K$^{-1}$)", r"Quad. $c$ (% K$^{-2}$)"]

    ## loop over rows (coefficients) and columns (cloud levels)
    for _i, _c in enumerate(_rows):
        for _j, _v in enumerate(src.data.CLOUD_VARNAMES):
            _ax = _axs[_i, _j]

            ## one curve per window
            for _y in YEARS:
                _ax.plot(_c.longitude, _c[_v].sel(year=_y), c=YEAR_COLORS[_y], label=_y)

            ## zero line
            _ax.axhline(0, ls="--", c="k", lw=0.8)

            ## column titles on the top row, longitude label on the bottom row
            if _i == 0:
                _ax.set_title(LABELS[_v])
            else:
                _ax.set_xlabel("Longitude (°E)")

        ## same y-limits across each row; tick labels only on the first panel
        src.utils.set_lims(_axs[_i])
        for _ax in _axs[_i, 1:]:
            _ax.set_yticklabels([])

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_i])

    ## mark Niño 3's longitudes; no longitude labels on the top row
    src.utils.add_vticks(_axs.ravel(), xticks=list(LONS_EAST), xlines=list(LONS_EAST))
    for _ax in _axs[0]:
        _ax.tick_params(labelbottom=False)

    ## legend (windows) in the empty lower right of the top mid-cloud panel
    _axs[0, 1].legend(loc="lower right")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "cloud_response_profiles", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Warm, neutral and cold anomalies, 2010

    Left: $\alpha_\text{cloud}(T)$ (yr$^{-1}$; positive damps $T$, negative
    amplifies it). Others: $c(T)$ (% K$^{-1}$; positive: more cloud over warm
    water), sharing one y-axis. June-December mean, 2010 window; one curve per
    anomaly size.
    """
    )
    return


@app.cell
def _(CASES, CASE_YEAR, N_SIGMA, SEASON, T_scale, coef, data, src, xr):
    ## each variable at each anomaly size, in the chosen window, dims
    ## (case, cycle, longitude)
    cases = xr.Dataset()
    for _v in coef:
        _at = []
        for _sign in CASES.values():
            _c = coef[_v].sel(year=CASE_YEAR)
            _at.append(src.ro.get_alpha_at(_c, data, n_sigma=_sign * N_SIGMA))
        cases[_v] = xr.concat(_at, dim="case")
    cases = cases.assign_coords(case=list(CASES))

    ## clouds in % per kelvin of T: fraction per unit T / T_scale (K), x 100
    for _v in src.data.CLOUD_VARNAMES:
        cases[_v] = 100 * cases[_v] / T_scale

    ## June-December mean, dims (case, longitude)
    cases = cases.sel(cycle=SEASON).mean("cycle")
    return (cases,)


@app.cell
def _(CASES, CASE_YEAR, COLORS, LABELS, LONS_EAST, N_SIGMA, cases, plt, src):
    ## alpha_cloud, then one panel per cloud level
    _panels = ["swcre"] + src.data.CLOUD_VARNAMES
    _titles = dict(swcre=r"$\alpha_\text{cloud}$", **LABELS)
    _fig, _axs = plt.subplots(1, 4, figsize=(9, 2.6), layout="constrained")

    ## one curve per anomaly size
    for _ax, _v in zip(_axs, _panels):
        for _case, _sign in CASES.items():
            ## label: the anomaly size in standard deviations ("0" when neutral)
            if _sign == 0:
                _label = "0"
            else:
                _label = rf"{_sign * N_SIGMA:+.1f}$\sigma$"
            _ax.plot(
                cases.longitude,
                cases[_v].sel(case=_case),
                c=COLORS[_case],
                label=_label,
            )

        ## zero line, title, x-label
        _ax.axhline(0, ls="--", c="k", lw=0.8)
        _ax.set_title(_titles[_v])
        _ax.set_xlabel("Longitude (°E)")

    ## the cloud panels share y-limits; tick labels only on the first
    src.utils.set_lims(_axs[1:])
    for _ax in _axs[2:]:
        _ax.set_yticklabels([])

    ## y-labels, and the window in the first panel's label
    _axs[0].set_ylabel(rf"{CASE_YEAR}" + "\n" + r"$\alpha$ (yr$^{-1}$)")
    _axs[1].set_ylabel(r"$c$ (% K$^{-1}$)")

    ## mark Niño 3's longitudes
    src.utils.add_vticks(_axs, xticks=list(LONS_EAST), xlines=list(LONS_EAST))

    ## legend (anomaly sizes) in the empty upper right of the low cloud panel
    _axs[1].legend(loc="upper right")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "cloud_response_profiles_cases", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
