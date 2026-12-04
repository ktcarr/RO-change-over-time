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
    # Mid cloud with a nonlinear function of high cloud removed (CESM2)

    Issue #3 (cloud feedback analysis). Over Niño 3, mid cloud depends on high
    cloud convexly (`mid_high_scatter.py`): it flattens near its lower bound when
    high cloud is low (cold events) and steepens when high cloud is high (warm
    events). Mid\* removes only the linear part, so it may keep a convex function
    of high cloud, and so of $T$: part of its rising asymmetry $\alpha_2$ could be
    high cloud's. Here mid cloud loses a polynomial in high cloud instead.

    - **Anomalies** $C$ over Niño 3 (0-1), centered on each window's mean for each
      calendar month, as in `cloud_response.py`.
    - **Removal**: in each window and calendar month, $f(H) = \sum_{j=1}^{d} b_j
      \left(H^j - \overline{H^j}\right)$ (overbar: the window and month's mean over
      members and years, so $f$ has zero mean), least squares of mid cloud on
      these $d$ predictors, pooling members and years. $H$: high cloud anomaly.
      Degrees $d$ = 1 (Mid\*, as in `cloud_response.py`), 2 and 3. Mid
      cloud's own part: $M_d = C_\text{mid} - f(H)$.
    - **k**: $-$swcre regressed on the low, mid and high cloud fractions (mid
      cloud itself, not $M_d$), in each window and calendar month. Then
      $-\text{swcre} = k_l L + k_m M_d + (k_h H + k_m f(H)) + \text{residual}$:
      **high cloud's part** is everything that is a function of $H$,
      $k_h H + k_m f(H)$; mid cloud's is $k_m M_d$. For $d = 1$ this is the same
      split as with Mid\*. The regression, and so the residual, is the same for
      every $d$; only the credit between mid and high cloud changes.
    - **Each part** of $\alpha_\text{cloud}$: minus the part as a warming rate,
      fitted on $T$ like $\alpha_\text{cloud}$ (`src.ro.fit_alpha`); the four add
      up to $\alpha_\text{cloud}$. Ensemble fits only.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output** (`.pdf` and `.png`, in `SAVE_FP/cloud_feedback/figs/`):
    `mid_nonlinear_removed_alpha` (each part's change since 1870) and
    `mid_nonlinear_removed_beta` (mid cloud's own part's response over time, and
    the fitted $f(H)$).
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

    ## regressions by window and calendar month (f, k)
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
def _(src):
    ## mixed-layer depth (m) for converting the cloud shortwave effect to a
    ## warming rate
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## season averaged: June-December, as in cloud_response.py
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## reference window for the changes over time
    YEAR0 = 1870

    ## windows printed in the summary and shown in the f(H) panels
    YEARS = [1870, 2010, 2080]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## polynomial degrees of the removal, their names and line colors
    DEGREES = dict([(1, "linear (Mid*)"), (2, "quadratic"), (3, "cubic")])
    DEGREE_COLORS = {1: "k", 2: "C1", 3: "C2"}

    ## the parts of alpha_cloud: names
    PARTS = dict(
        cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High cloud", resid="Residual"
    )

    ## calendar month of the f(H) panels (December: the peak of ENSO events)
    F_MONTH = 12
    return (
        DEGREES,
        DEGREE_COLORS,
        F_MONTH,
        H_ML,
        PARTS,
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
    ## Remove a polynomial in high cloud from mid cloud
    """)
    return


@app.cell
def _(DEGREES, cloud, src, xr):
    def get_powers(H, degree):
        """
        Powers of high cloud, each centered on its window and calendar month's mean
        (over members and years), as predictors of a regression without intercept.

        Args:
            - H (xr.DataArray): high cloud anomaly (0-1), dims (member, year, time)
            - degree (int): highest power

        Returns:
            - X (xr.DataArray): H^j minus its mean, j = 1..degree, dims
              (member, year, time, predictor), predictor labelled 1..degree
        """

        ## one centered power at a time
        powers = []
        for j in range(1, degree + 1):
            ## H^j and its mean for each window and calendar month
            Hj = H**j
            Hj_mean = Hj.groupby("time.month").mean(["member", "time"])

            ## centered, so the regression needs no intercept
            powers.append((Hj.groupby("time.month") - Hj_mean).drop_vars("month"))

        ## stack along the predictor dim, last
        X = xr.concat(powers, dim="predictor").assign_coords(
            predictor=list(range(1, degree + 1))
        )
        X = X.transpose("member", "year", "time", "predictor")

        return X

    ## for each degree: the coefficients b_j (dims (year, month, predictor)) and
    ## f(H) (dims (member, year, time))
    b_poly = dict()
    f_high = dict()
    for _d in DEGREES:
        ## predictors and the least-squares fit of mid cloud on them
        _X = get_powers(cloud["cldhgh"], _d)
        b_poly[_d], _ = src.stats.regress_by_month(_X, cloud["cldmed"])

        ## f(H), with each sample's window and calendar month
        _bX = _X.groupby("time.month") * b_poly[_d]
        f_high[_d] = _bX.sum("predictor").drop_vars("month")
    return b_poly, f_high


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit each part of $\alpha_\text{cloud}$
    """)
    return


@app.cell
def _(DEGREES, cloud, data, f_high, np, src, swcre, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## alpha_cloud itself (the same for every degree), dims (year, cycle, param)
    alpha_cloud = src.ro.fit_alpha(data["T_3"], swcre, cycle=cycle)

    ## k: -swcre (warming rate) regressed on the low, mid and high cloud
    ## fractions (%), dims (year, month, predictor); the same for every degree
    _X = (100 * cloud).to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")
    k, _ = src.stats.regress_by_month(_X, -swcre)

    def times_k(x, v):
        """
        A cloud fraction anomaly (0-1) times level v's k, with each sample's
        window and calendar month, as a warming rate.

        Args:
            - x (xr.DataArray): cloud fraction anomaly, dims (member, year, time)
            - v (str): predictor whose k is used ("cldlow", "cldmed", "cldhgh")

        Returns:
            - kx (xr.DataArray): k_v * 100 x, dims (member, year, time)
        """

        ## k for each sample's window and calendar month
        kx = (100 * x).groupby("time.month") * k.sel(predictor=v)

        ## drop the labels the groupby added
        kx = kx.drop_vars(["month", "predictor"])

        return kx

    ## for each degree: each part's coefficients (dims (year, cycle, param)), and
    ## mid cloud's own response beta (fraction per unit T)
    coef = dict()
    beta_mid = dict()
    for _d in DEGREES:
        ## mid cloud's own part, M_d = mid - f(H)
        _M = cloud["cldmed"] - f_high[_d]

        ## the parts of swcre (warming rate): minus each level's shortwave
        ## blocked; high cloud gets everything that is a function of H
        _parts = xr.Dataset()

        ## low cloud, and mid cloud's own part
        _parts["cldlow"] = -times_k(cloud["cldlow"], "cldlow")
        _parts["cldmed"] = -times_k(_M, "cldmed")

        ## high cloud: its own k times H, plus mid cloud's k times f(H)
        _parts["cldhgh"] = -(
            times_k(cloud["cldhgh"], "cldhgh") + times_k(f_high[_d], "cldmed")
        )

        ## residual: swcre minus the three parts
        _parts["resid"] = swcre - _parts.to_dataarray(dim="part").sum("part")

        ## fit each part like the feedback (sign kept: positive damps T)
        coef[_d] = xr.Dataset()
        for _p in _parts:
            coef[_d][_p] = src.ro.fit_alpha(data["T_3"], _parts[_p], cycle=cycle)

        ## mid cloud's own response (sign flipped: positive is more cloud)
        beta_mid[_d] = -src.ro.fit_alpha(data["T_3"], _M, cycle=cycle)
    return alpha_cloud, beta_mid, coef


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

    ## check: the four parts add up to alpha_cloud (max abs error over windows,
    ## months and coefficients)
    for _d, _c in coef.items():
        _sum = _c.to_dataarray(dim="part").sum("part")
        _err = float(abs(_sum - alpha_cloud).max())
        print("degree", _d, "max |sum of parts - alpha_cloud|:", _err)
    return (season_alpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change since 1870, Jun-Dec

    Rows: linear $\Delta\alpha_1$ (yr$^{-1}$) and quadratic $\Delta\alpha_2$
    (K$^{-1}$ yr$^{-1}$), change since the 1870 window. Columns:
    $\alpha_\text{cloud}$, then each level's part and the residual. One curve per
    degree of the removal (black: linear, the Mid\* of `cloud_response.py`).
    """)
    return


@app.cell
def _(
    DEGREES,
    DEGREE_COLORS,
    PARTS,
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

            ## one curve per degree
            for _d in DEGREES:
                ## this part (alpha_cloud: the same for all), Jun-Dec mean
                if _p == "total":
                    _x = season_alpha(alpha_cloud, _param)
                else:
                    _x = season_alpha(coef[_d][_p], _param)

                ## change since 1870
                _dx = _x - _x.sel(year=YEAR0)
                _ax.plot(_dx.year, _dx, c=DEGREE_COLORS[_d], label=DEGREES[_d])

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

    ## legend (degrees) in the mid cloud panel
    _axs[0, 2].legend(loc="upper left", fontsize=8)

    ## save
    src.plot.save_fig(
        _fig, "mid_nonlinear_removed_alpha", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mid cloud's own part, and the fitted $f(H)$

    Left, middle: Jun-Dec response of $M_d$, linear $\beta_1$ (% K$^{-1}$) and
    quadratic $\beta_2$ (% K$^{-2}$), one curve per degree. Right: December mid
    cloud anomaly against high cloud anomaly (%), binned means (dots, bins of 2%
    with at least 50 points) and the cubic $f(H)$ (lines), in the 1870, 2010 and
    2080 windows.
    """)
    return


@app.cell
def _(
    DEGREES,
    DEGREE_COLORS,
    F_MONTH,
    SEASON,
    T_scale,
    XLINES,
    XTICKS,
    YEARS,
    YEAR_COLORS,
    b_poly,
    beta_mid,
    cloud,
    np,
    plt,
    src,
):
    ## mid cloud's own response (two panels), then f(H)
    _fig, _axs = plt.subplots(1, 3, figsize=(9.5, 2.8), layout="constrained")

    ## mid cloud's own response, % per K (linear) and % per K^2 (quadratic);
    ## the fit's T is T_kelvin / T_scale
    for _j, _param in enumerate(["T1", "T2"]):
        _ax = _axs[_j]
        _power = 1 if _param == "T1" else 2

        ## one curve per degree, Jun-Dec mean
        for _d in DEGREES:
            _beta = beta_mid[_d].sel(param=_param, cycle=SEASON).mean("cycle")
            _beta = 100 * _beta / T_scale**_power
            _ax.plot(_beta.year, _beta, c=DEGREE_COLORS[_d], label=DEGREES[_d])

        ## zero line and year ticks
        _ax.axhline(0, ls="--", c="k", lw=0.8)
        src.utils.add_vticks([_ax], xticks=XTICKS, xlines=XLINES)

    ## titles and legend
    _axs[0].set_title(r"Mid $\beta_1$ (% K$^{-1}$)")
    _axs[1].set_title(r"Mid $\beta_2$ (% K$^{-2}$)")
    _axs[1].legend(fontsize=8)

    ## f(H) in December: the cubic, against the binned means, one color per window
    _ax = _axs[2]
    _dmax = max(DEGREES)
    for _y in YEARS:
        ## this window's December samples
        _c = cloud.sel(year=_y)
        _c = _c.sel(time=_c.time.dt.month == F_MONTH)

        ## flattened over members and years (%)
        _H = 100 * _c["cldhgh"].values.ravel()
        _mid = 100 * _c["cldmed"].values.ravel()

        ## binned means of mid cloud in 2% bins of high cloud (at least 50 points)
        _edges = np.arange(_H.min(), _H.max() + 2, 2)
        _idx = np.digitize(_H, _edges)

        ## bin centers and means, one per kept bin
        _xb = []
        _yb = []
        for _k in np.unique(_idx):
            ## points in this bin; keep well-populated bins only
            _in = _idx == _k
            if _in.sum() >= 50:
                _xb.append(_H[_in].mean())
                _yb.append(_mid[_in].mean())
        _ax.plot(_xb, _yb, "o", c=YEAR_COLORS[_y], ms=3)

        ## the cubic f on a grid of H: its centered powers use this window and
        ## month's means, taken from the samples' powers
        _Hs = _c["cldhgh"]
        _grid = np.linspace(float(_Hs.min()), float(_Hs.max()), 50)
        _f = 0 * _grid
        for _j in range(1, _dmax + 1):
            ## b_j times the centered power on the grid
            _bj = float(b_poly[_dmax].sel(year=_y, month=F_MONTH, predictor=_j))
            _f = _f + _bj * (_grid**_j - float((_Hs**_j).mean()))
        _ax.plot(100 * _grid, 100 * _f, c=YEAR_COLORS[_y], label=str(_y))

    ## title
    _ax.set_title(f"Mid vs high, month {F_MONTH} (cubic)")

    ## axis labels and legend
    _ax.set_xlabel("High cloud anomaly (%)")
    _ax.set_ylabel("Mid cloud anomaly (%)")
    _ax.legend(fontsize=8)

    ## save
    src.plot.save_fig(
        _fig, "mid_nonlinear_removed_beta", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(DEGREES, PARTS, YEARS, alpha_cloud, coef, season_alpha):
    ## summary: Jun-Dec alpha_1 (yr^-1) and alpha_2 (K^-1 yr^-1) of each part in
    ## the shown windows, for each degree
    _a2 = season_alpha(alpha_cloud, "T2").sel(year=YEARS).values.round(3)
    print("alpha_cloud alpha_2:", _a2)
    for _d in DEGREES:
        for _p in PARTS:
            ## alpha_1 and alpha_2 of this part in the shown windows
            _x1 = season_alpha(coef[_d][_p], "T1").sel(year=YEARS).values.round(3)
            _x2 = season_alpha(coef[_d][_p], "T2").sel(year=YEARS).values.round(3)
            print("degree", _d, _p, "alpha_1:", _x1, "alpha_2:", _x2)
    return


if __name__ == "__main__":
    app.run()
