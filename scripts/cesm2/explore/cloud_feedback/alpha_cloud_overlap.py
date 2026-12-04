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
    # $\alpha_\text{cloud}$ split with a random-overlap model of cloud shading (CESM2)

    Issue #3 (cloud feedback analysis). `alpha_cloud_nonlinear_k.py` let a
    flexible polynomial $k(L, H)$ carry the cloud shading without mid cloud. Here the
    nonlinearity has a physical form with the bounds built in: each cloud layer
    $i$ (low $L$, mid $M$, high $H$; total fractions, 0-1) removes a fraction
    $a_i$ ($0 \le a_i < 1$) of the sunlight reaching the part of the sky it
    covers, and the layers overlap randomly:

    $$F_\text{SW} = F_\text{SW,clear} \prod_i (1 - a_i C_i), \qquad
    Q^* = F_\text{SW} - F_\text{SW,clear},$$

    with $F_\text{SW}$, $F_\text{SW,clear}$ the all-sky and clear-sky net surface
    shortwave (`fsns`, `fsnsc`, W m$^{-2}$, positive into the ocean) and $Q^*$
    the cloud shortwave effect (swcre). The model holds for one column; applied
    to Niño 3 averages it is an approximation.

    - **Data**: total fields (forced + anomaly) averaged over Niño 3, cut into
      the RO windows.
    - **Fit**: $a_i$ by bounded nonlinear least squares on $F_\text{SW}$ (W
      m$^{-2}$), in each window and calendar month, pooling members and years
      (`scipy.optimize.least_squares`), in two ways:
        - **total**: no intercept, so the model must match the mean shading as
          well as its variations;
        - **variability only**: the misfit's ensemble mean in each year is removed
          before squaring (a free intercept for each year of the window), so
          only the anomalies are fitted, the same anomalies the parts, $R^2$ and
          the linear regression use.
    - **Models**: low and high cloud only ($a_M = 0$), or all three layers,
      each fitted both ways.
    - **Effective $k_i$** (W m$^{-2}$ %$^{-1}$, positive when more cloud blocks
      more sunlight): $-\partial Q^*/\partial C_i =
      a_i F_\text{SW,clear} \prod_{j \ne i} (1 - a_j C_j)$, averaged over the
      window and month's samples; against the linear regression's $k_i$
      (on anomalies, as in `alpha_cloud_nonlinear_k.py`).
    - **Parts** of $Q^*$: the log terms $\ell_i = \log(1 - a_i C_i)$ add up
      to $\log(F_\text{SW}/F_\text{SW,clear})$, so the modelled $Q^*$ is split in
      proportion to them (part $i$ = $Q^*_\text{model}\,\ell_i / \sum_j \ell_j$;
      all $\ell_i \le 0$); residual = $Q^*$ minus the model. Each part: ensemble
      mean removed, then each window's mean for each calendar month (as for
      $\alpha_\text{cloud}$ in `cloud_response.py`), converted to a
      non-dimensional warming rate (50 m mixed layer), and fitted on $T$
      (`src.ro.fit_alpha`); the parts add up to $\alpha_\text{cloud}$.
    - **Reference**: the linear regression on low and high cloud anomalies
      ("linear, no mid" in `alpha_cloud_nonlinear_k.py`).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_{forced,anom}.nc`,
    `consolidated/flux_{forced,anom}_with_clearsky.nc`.

    **Output** (`.pdf` and `.png`, in `SAVE_FP/cloud_feedback/figs/`):
    `alpha_cloud_overlap_a` (fitted $a_i$ and $R^2$), `alpha_cloud_overlap_k`
    (effective $k$ against the linear $k$), `alpha_cloud_overlap` (each part's
    change since 1870, Jun-Dec), `alpha_cloud_overlap_scatter` ($Q^*$ against
    each model's reconstruction).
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

    ## bounded nonlinear least squares
    import scipy.optimize

    ## plotting and plotting style
    import matplotlib
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## cmocean colormaps (registers "cmo.*" names with matplotlib)
    import cmocean

    ## this project's modules: data loading, plotting, RO data and feedback fits
    import src.data
    import src.plot
    import src.ro

    ## linear regressions by window and calendar month (reference k)
    import src.stats

    ## older general utilities (windows, Niño 3 average, axis limits)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return matplotlib, np, plt, scipy, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell
def _():
    ## mixed-layer depth (m) for converting fluxes to warming rates
    H_ML = 50

    ## season averaged: June-December, as in cloud_response.py
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## reference window for the changes over time
    YEAR0 = 1870

    ## windows printed in the summary
    YEARS = [1870, 2010, 2080]

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## the cloud layers: variable names and labels
    LAYERS = dict(cldlow="Low", cldmed="Mid", cldhgh="High")

    ## upper bound on a_i (keeps log(1 - a C) finite)
    A_MAX = 0.999

    ## the overlap models: label, layers fitted (the others get a = 0), and
    ## whether only the variability is fitted
    MODELS = dict(
        LH="overlap, L H",
        LMH="overlap, L M H",
        LH_var="overlap, L H, variability",
        LMH_var="overlap, L M H, variability",
    )
    MODEL_LAYERS = dict(
        LH=["cldlow", "cldhgh"],
        LMH=["cldlow", "cldmed", "cldhgh"],
        LH_var=["cldlow", "cldhgh"],
        LMH_var=["cldlow", "cldmed", "cldhgh"],
    )
    MODEL_VAR = dict(LH=False, LMH=False, LH_var=True, LMH_var=True)

    ## line colors (layers fitted) and styles (total: solid, variability only:
    ## dashed); the linear reference in gray
    MODEL_COLORS = dict(LH="C0", LMH="C1", LH_var="C0", LMH_var="C1", lin="gray")
    MODEL_STYLES = dict(LH="-", LMH="-", LH_var="--", LMH_var="--", lin="-")
    LIN_LABEL = "linear, no mid"
    return (
        A_MAX,
        H_ML,
        LAYERS,
        LIN_LABEL,
        MODELS,
        MODEL_COLORS,
        MODEL_LAYERS,
        MODEL_STYLES,
        MODEL_VAR,
        SEASON,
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
def _(LAYERS, src, xr):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time), each
    ## window's mean for each calendar month removed (as in cloud_response.py)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=False)

    ## EOF scores and patterns of the forced part and the anomalies
    _names = list(LAYERS) + ["fsns", "fsnsc"]
    _forced, _anom = src.data.load_eofs(_names)

    ## total fields over Niño 3 (fractions 0-1; fluxes W m^-2, positive
    ## downward, i.e. into the ocean), dims (member, time)
    total = xr.Dataset()
    for _v in _names:
        ## forced part (ensemble mean), dims (time)
        _f = src.utils.reconstruct_wrapper(
            _forced[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## anomaly from the ensemble mean, dims (member, time)
        _a = src.utils.reconstruct_wrapper(
            _anom[[_v, f"{_v}_comp"]], fn=src.utils.get_nino3
        )

        ## total (broadcast over members)
        total[_v] = _f[_v] + _a[_v]
    total = total.load()

    ## cut into the RO windows, dims (member, year, time); keep full windows
    windowed = src.utils.get_windowed(
        total, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    windowed = windowed.sel(year=slice(None, src.ro.LAST_YEAR)).load()
    return T_scale, data, windowed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit the overlap models
    """)
    return


@app.cell
def _(A_MAX, np, scipy):
    def fit_overlap(C, S, S0, variability_only):
        """
        Shading fractions a_i of the random-overlap model
        S = S0 prod_i (1 - a_i C_i), by bounded nonlinear least squares on S.

        Args:
            - C (np.ndarray): cloud fractions (0-1), shape
              (n_layer, n_member, n_year)
            - S (np.ndarray): all-sky net surface shortwave (W m^-2), shape
              (n_member, n_year)
            - S0 (np.ndarray): clear-sky net surface shortwave (W m^-2), shape
              (n_member, n_year)
            - variability_only (bool): if True, remove the misfit's ensemble
              mean in each year before squaring (a free intercept per year), so
              only the anomalies from the ensemble mean are fitted

        Returns:
            - a (np.ndarray): shading fractions, in [0, A_MAX], shape (n_layer,)
        """

        def resid(a):
            """
            Model minus all-sky shortwave.

            Args:
                - a (np.ndarray): shading fractions, shape (n_layer,)

            Returns:
                - r (np.ndarray): residual (W m^-2), shape (n_member * n_year,)
            """

            ## transmitted fraction of each layer, multiplied over the layers
            transmission = np.prod(1 - a[:, None, None] * C, axis=0)

            ## modelled all-sky shortwave minus the actual, (n_member, n_year)
            misfit = S0 * transmission - S

            ## variability only: minus its ensemble mean in each year; else all
            ## of it; flattened to one sample axis
            if variability_only:
                r = (misfit - misfit.mean(axis=0, keepdims=True)).ravel()
            else:
                r = misfit.ravel()

            return r

        ## start inside the bounds, away from them
        a0 = np.full(C.shape[0], 0.3)

        ## bounded least squares (trust-region reflective)
        result = scipy.optimize.least_squares(resid, x0=a0, bounds=(0, A_MAX))
        a = result.x

        return a

    def stack_samples(x, names):
        """
        Stack the named variables into one array, members first.

        Args:
            - x (xr.Dataset): variables with dims (member, time)
            - names (list of str): variables to stack

        Returns:
            - arr (np.ndarray): shape (len(names), n_member, n_time)
        """

        ## one (member, time) block per variable
        rows = []
        for n in names:
            rows.append(x[n].transpose("member", "time").values)
        arr = np.stack(rows)

        return arr

    return fit_overlap, stack_samples


@app.cell
def _(
    LAYERS,
    MODELS,
    MODEL_LAYERS,
    MODEL_VAR,
    fit_overlap,
    np,
    stack_samples,
    windowed,
    xr,
):
    ## fitted a_i for each model, dims (year, month, layer); layers a model
    ## leaves out get a = 0 (no shading), so every model has all three
    a = dict()
    for _model in MODELS:
        ## layers fitted in this model
        _layers = MODEL_LAYERS[_model]

        ## a_i, start at 0 for every window, month and layer
        _a = xr.DataArray(
            np.zeros([len(windowed.year), 12, len(LAYERS)]),
            dims=["year", "month", "layer"],
            coords=dict(year=windowed.year, month=np.arange(1, 13), layer=list(LAYERS)),
        )

        for _m in range(1, 13):
            ## this calendar month's samples
            _xm = windowed.sel(time=windowed.time.dt.month == _m)
            for _y in windowed.year.values:
                ## this window's samples (members x years), fitted
                _x = _xm.sel(year=_y)
                _fit = fit_overlap(
                    stack_samples(_x, _layers),
                    _x["fsns"].transpose("member", "time").values,
                    _x["fsnsc"].transpose("member", "time").values,
                    MODEL_VAR[_model],
                )
                _a.loc[dict(year=_y, month=_m, layer=_layers)] = _fit
        a[_model] = _a
    return (a,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model, parts, effective $k$
    """)
    return


@app.cell
def _(LAYERS, MODELS, a, np, src, windowed, xr):
    def anomaly(x):
        """
        Remove the ensemble mean, then each window's mean for each calendar
        month (over members and years), as for alpha_cloud in cloud_response.py.

        Args:
            - x (xr.DataArray): dims (member, year, time)

        Returns:
            - x_anom (xr.DataArray): same dims
        """

        ## anomaly from the ensemble mean (the forced response)
        x_anom = x - x.mean("member")

        ## minus the window and month mean; drop the month label the groupby adds
        x_mean = x_anom.groupby("time.month").mean(["member", "time"])
        x_anom = (x_anom.groupby("time.month") - x_mean).drop_vars("month")

        return x_anom

    ## cloud fractions stacked along a layer dim, dims (member, year, time, layer)
    _C = windowed[list(LAYERS)].to_dataarray(dim="layer")
    _C = _C.transpose("member", "year", "time", "layer")

    ## clear-sky shortwave and the cloud shortwave effect Q* (W m^-2)
    _S0 = windowed["fsnsc"]
    swcre_total = windowed["fsns"] - _S0

    ## each sample's calendar month, to pick its a_i
    _month = windowed.time.dt.month

    ## for each model: Q* parts (W m^-2), R^2 of the anomalies, effective k
    parts = dict()
    r2 = dict()
    k_eff = dict()
    for _model in MODELS:
        ## a for each sample's window and month, dims (year, time, layer)
        _a = a[_model].sel(month=_month).drop_vars("month")

        ## log transmission of each layer (<= 0), dims (member, year, time, layer)
        _ell = np.log(1 - _a * _C)

        ## modelled Q*: clear sky times (total transmission - 1)
        _sum = _ell.sum("layer")
        _model_swcre = _S0 * (np.exp(_sum) - 1)

        ## split in proportion to the log terms (0/0 only without any cloud:
        ## set to 0)
        _share = (_ell / _sum).fillna(0)
        _p = (_model_swcre * _share).to_dataset(dim="layer")

        ## residual: Q* minus the model
        _p["resid"] = swcre_total - _model_swcre
        parts[_model] = _p

        ## R^2 of the model on the anomalies (ensemble mean and window-month
        ## mean removed), each window and calendar month, dims (year, month)
        _q = anomaly(swcre_total)
        _r = anomaly(_p["resid"])

        ## sums of squares over members and years, and their ratio
        _ss_res = (_r**2).groupby("time.month").sum(["member", "time"])
        _ss_tot = (_q**2).groupby("time.month").sum(["member", "time"])
        r2[_model] = 1 - _ss_res / _ss_tot

        ## effective k_i = -dQ*/dC_i = a_i S0 prod_{j != i}(1 - a_j C_j), per %
        ## (factor 1/100), mean over each window and month's samples, dims
        ## (year, month, layer)
        _trans = np.exp(_sum)
        _k = _a * _S0 * _trans / (1 - _a * _C) / 100
        k_eff[_model] = _k.groupby("time.month").mean(["member", "time"])

    ## linear reference: regression of -Q* anomalies on low and high cloud
    ## anomalies (%), dims (year, month, predictor) and (year, month)
    _X = xr.concat(
        [100 * anomaly(windowed["cldlow"]), 100 * anomaly(windowed["cldhgh"])],
        dim="predictor",
    ).assign_coords(predictor=["cldlow", "cldhgh"])
    _X = _X.transpose("member", "year", "time", "predictor")
    k_lin, r2["lin"] = src.stats.regress_by_month(_X, -anomaly(swcre_total))

    ## its parts of Q* (W m^-2): -k_i C_i, residual the rest
    _terms = (_X.groupby("time.month") * k_lin).drop_vars("month")
    parts["lin"] = (-_terms).to_dataset(dim="predictor")
    parts["lin"]["resid"] = anomaly(swcre_total) + _terms.sum("predictor")
    return anomaly, k_eff, k_lin, parts, r2, swcre_total


@app.cell
def _(H_ML, T_scale, anomaly, data, np, parts, src, swcre_total, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## W m^-2 to non-dimensional warming rate (yr^-1), as in load_ro_flux_data
    _to_rate = src.data.flux_to_tendency(1.0, H=H_ML) / T_scale

    ## alpha_cloud: Q* anomalies fitted on T, dims (year, cycle, param)
    alpha_cloud = src.ro.fit_alpha(
        data["T_3"], _to_rate * anomaly(swcre_total), cycle=cycle
    )

    ## each model's parts, fitted the same way (sign kept: positive damps T)
    coef = dict()
    for _model, _p in parts.items():
        coef[_model] = xr.Dataset()
        for _v in _p:
            ## anomaly (linear reference: already one) as a warming rate
            _x = _to_rate * anomaly(_p[_v])
            coef[_model][_v] = src.ro.fit_alpha(data["T_3"], _x, cycle=cycle)

    ## check: the parts add up to alpha_cloud (max abs error)
    for _model, _c in coef.items():
        _sum = _c.to_dataarray(dim="part").sum("part")
        _err = float(abs(_sum - alpha_cloud).max())
        print(_model, "max |sum of parts - alpha_cloud|:", _err)

    ## check: Q* anomalies here against the swcre used in the other scripts
    ## (anomaly fields only; differ by the EOF reconstruction of the forced part)
    _swcre_ro = src.ro.load_ro_flux_data(
        T_scale, flux_types=["swcre"], H=H_ML, remove_median=False
    )["swcre"]

    ## its fitted feedback, and the largest differences per coefficient
    _alpha_ro = src.ro.fit_alpha(data["T_3"], _swcre_ro, cycle=cycle)

    ## print the differences next to the size of alpha_cloud itself
    print("max |alpha_cloud - alpha_cloud(other scripts)|:")
    print(abs(alpha_cloud - _alpha_ro).max(["year", "cycle"]).values)
    print("max |alpha_cloud|:", abs(alpha_cloud).max(["year", "cycle"]).values)
    return alpha_cloud, coef


@app.cell
def _(SEASON, T_scale):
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

    return (season_alpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fitted shading fractions and fraction of $Q^*$ explained

    Jun-Dec mean of $a_i$ in each window, and the
    Jun-Dec mean $R^2$ of the $Q^*$ anomalies, with the linear regression on low
    and high cloud for reference.
    """)
    return


@app.cell
def _(
    LAYERS,
    LIN_LABEL,
    MODELS,
    MODEL_COLORS,
    MODEL_LAYERS,
    MODEL_STYLES,
    SEASON,
    XLINES,
    XTICKS,
    a,
    plt,
    r2,
    src,
):
    ## one panel per layer's a, and one for R^2
    _fig, _axs = plt.subplots(1, 4, figsize=(10, 2.8), layout="constrained")
    for _j, _layer in enumerate(LAYERS):
        _ax = _axs[_j]

        ## one curve per model that fits this layer
        for _model in MODELS:
            if _layer in MODEL_LAYERS[_model]:
                ## Jun-Dec mean, dims (year,)
                _x = a[_model].sel(layer=_layer, month=SEASON).mean("month")
                _ax.plot(
                    _x.year,
                    _x,
                    c=MODEL_COLORS[_model],
                    ls=MODEL_STYLES[_model],
                    label=MODELS[_model],
                )

        ## title: the layer
        _ax.set_title(r"$a$, " + LAYERS[_layer] + " cloud")

    ## same y-limits for the three a panels, starting at 0
    src.utils.set_lims(_axs[:3])
    for _ax in _axs[:3]:
        _ax.set_ylim(0, None)

    ## R^2: the overlap models and the linear reference
    for _model in list(MODELS) + ["lin"]:
        ## label: overlap model or the linear reference
        if _model == "lin":
            _label = LIN_LABEL
        else:
            _label = MODELS[_model]

        ## Jun-Dec mean, dims (year,)
        _x = r2[_model].sel(month=SEASON).mean("month")
        _axs[3].plot(
            _x.year, _x, c=MODEL_COLORS[_model], ls=MODEL_STYLES[_model], label=_label
        )
    _axs[3].set_title(r"$R^2$ of $Q^*$ anomalies")

    ## legend, year ticks and the 2010 line
    _axs[3].legend(fontsize=7, loc="lower left")
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_overlap_a", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Effective $k$ against the linear $k$

    Jun-Dec mean of each layer's effective $k_i$ (W m$^{-2}$ %$^{-1}$), and the
    linear regression's $k$ on low and high cloud.
    """)
    return


@app.cell
def _(
    LAYERS,
    LIN_LABEL,
    MODELS,
    MODEL_COLORS,
    MODEL_LAYERS,
    MODEL_STYLES,
    SEASON,
    XLINES,
    XTICKS,
    k_eff,
    k_lin,
    plt,
    src,
):
    ## one panel per layer
    _fig, _axs = plt.subplots(1, 3, figsize=(8, 2.8), layout="constrained")
    for _j, _layer in enumerate(LAYERS):
        _ax = _axs[_j]

        ## one curve per model that fits this layer
        for _model in MODELS:
            if _layer in MODEL_LAYERS[_model]:
                ## Jun-Dec mean, dims (year,)
                _x = k_eff[_model].sel(layer=_layer, month=SEASON).mean("month")
                _ax.plot(
                    _x.year,
                    _x,
                    c=MODEL_COLORS[_model],
                    ls=MODEL_STYLES[_model],
                    label=MODELS[_model],
                )

        ## linear reference, where it has this layer
        if _layer in k_lin.predictor:
            _x = k_lin.sel(predictor=_layer, month=SEASON).mean("month")
            _ax.plot(_x.year, _x, c=MODEL_COLORS["lin"], label=LIN_LABEL)

        ## title: the layer
        _ax.set_title(LAYERS[_layer] + " cloud")

    ## same y-limits, starting at 0; label and legend
    src.utils.set_lims(_axs)
    for _ax in _axs:
        _ax.set_ylim(0, None)

    ## y-label on the left panel; legend of all models (the low cloud panel's
    ## lines) in the empty lower half of the mid cloud panel
    _axs[0].set_ylabel(r"$k$ (W m$^{-2}$ %$^{-1}$)")
    _axs[1].legend(*_axs[0].get_legend_handles_labels(), fontsize=7, loc="lower left")

    ## year ticks and the 2010 line
    src.utils.add_vticks(_axs, xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_overlap_k", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change since 1870, Jun-Dec

    Rows: linear $\Delta\alpha_1$ (yr$^{-1}$) and quadratic $\Delta\alpha_2$
    (K$^{-1}$ yr$^{-1}$), change since the 1870 window. Columns:
    $\alpha_\text{cloud}$, then each part. One curve per model (a layer a model
    leaves out is not drawn).
    """)
    return


@app.cell
def _(
    LAYERS,
    LIN_LABEL,
    MODELS,
    MODEL_COLORS,
    MODEL_LAYERS,
    MODEL_STYLES,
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
    _titles = dict(total=r"$\alpha_\text{cloud}$")
    for _layer in LAYERS:
        _titles[_layer] = LAYERS[_layer] + " cloud"
    _titles["resid"] = "Residual"

    ## rows: linear and quadratic coefficients
    _ylabels = dict(
        T1=r"$\Delta\alpha_1$ (yr$^{-1}$)", T2=r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## models drawn: the overlap models, then the linear reference
    _labels = dict(**MODELS, lin=LIN_LABEL)
    _layers = dict(**MODEL_LAYERS, lin=["cldlow", "cldhgh"])

    ## one row per coefficient, one column per part
    _fig, _axs = plt.subplots(2, 5, figsize=(11, 4.5), layout="constrained")
    for _i, _param in enumerate(_ylabels):
        for _j, _p in enumerate(_titles):
            _ax = _axs[_i, _j]

            ## alpha_cloud: one curve (the same for all models)
            if _p == "total":
                _x = season_alpha(alpha_cloud, _param)
                _ax.plot(_x.year, _x - _x.sel(year=YEAR0), c="k")
            else:
                ## one curve per model that has this part
                for _model in _labels:
                    if _p == "resid" or _p in _layers[_model]:
                        ## change since 1870 of this part's Jun-Dec coefficient
                        _x = season_alpha(coef[_model][_p], _param)
                        _ax.plot(
                            _x.year,
                            _x - _x.sel(year=YEAR0),
                            c=MODEL_COLORS[_model],
                            ls=MODEL_STYLES[_model],
                            label=_labels[_model],
                        )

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

    ## legend (models) in the residual panel
    _axs[0, -1].legend(loc="upper left", fontsize=7)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_overlap", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## $Q^*$ against each model's reconstruction

    As in `alpha_cloud_nonlinear_k.py`: $Q^*$ anomalies (ensemble mean and each
    window's mean for each calendar month removed, W m$^{-2}$) against the
    model's anomalies ($Q^*$ minus the residual). Rows: the overlap models fitted
    on the variability only, the linear regression on $L$ and $H$, and the
    quadratic regression of `alpha_cloud_nonlinear_k.py` ("quadratic, no mid":
    $-Q^*$ anomalies on $L, L^2, H, H^2$ and $LH$, each power centered on its
    window and month's mean, no intercept). One column
    per window, all calendar months pooled (100 members x 40 years x 12 months =
    48,000 samples): number of samples in each hexagon (log scale), and the 1:1
    line.
    """)
    return


@app.cell
def _(anomaly, src, swcre_total, windowed, xr):
    def center(x):
        """
        Remove a variable's mean for each window and calendar month (over members
        and years), so a regression on it needs no intercept.

        Args:
            - x (xr.DataArray): dims (member, year, time)

        Returns:
            - x_c (xr.DataArray): x minus its window and month mean, same dims
        """

        ## mean for each window and calendar month
        x_mean = x.groupby("time.month").mean(["member", "time"])

        ## remove it; drop the month label the groupby added
        x_c = (x.groupby("time.month") - x_mean).drop_vars("month")

        return x_c

    ## low and high cloud anomalies (%), as in alpha_cloud_nonlinear_k.py
    _L = 100 * anomaly(windowed["cldlow"])
    _H = 100 * anomaly(windowed["cldhgh"])

    ## predictors: centered powers of each (powers of anomalies have nonzero
    ## mean), and the LH product
    _names = []
    _X_list = []
    for _j in [1, 2]:
        ## L^j and H^j
        _names += [f"L{_j}", f"H{_j}"]
        _X_list += [center(_L**_j), center(_H**_j)]
    _names.append("LH")
    _X_list.append(center(_L * _H))

    ## stacked, dims (member, year, time, predictor)
    _X = xr.concat(_X_list, dim="predictor").assign_coords(predictor=_names)
    _X = _X.transpose("member", "year", "time", "predictor")

    ## regression of -Q* anomalies in each window and month, dims
    ## (year, month, predictor)
    _k_quad, _ = src.stats.regress_by_month(_X, -anomaly(swcre_total))

    ## its reconstruction of the Q* anomalies (W m^-2): minus the sum of the
    ## terms, dims (member, year, time)
    _terms = (_X.groupby("time.month") * _k_quad).drop_vars("month")
    recon_quad = -_terms.sum("predictor")
    return (recon_quad,)


@app.cell
def _(
    LIN_LABEL,
    MODELS,
    YEARS,
    anomaly,
    matplotlib,
    parts,
    plt,
    recon_quad,
    src,
    swcre_total,
):
    ## rows: the overlap models fitted on the variability, the linear and the
    ## quadratic regressions without mid cloud
    _labels = dict(
        LH_var=MODELS["LH_var"],
        LMH_var=MODELS["LMH_var"],
        lin=LIN_LABEL,
        quad="quadratic, no mid",
    )

    ## Q* anomalies (W m^-2), dims (member, year, time)
    _q_anom = anomaly(swcre_total)

    ## each row's reconstruction of them: Q* minus the residual (both as
    ## anomalies), or the quadratic's sum of terms
    _recons = dict(quad=recon_quad)
    for _model in ["LH_var", "LMH_var", "lin"]:
        _recons[_model] = _q_anom - anomaly(parts[_model]["resid"])

    ## one row per model, one column per window, shared axes
    _fig, _axs = plt.subplots(
        len(_labels),
        len(YEARS),
        figsize=(6.6, 7.8),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    ## same limits for x and y, so the 1:1 line is the diagonal
    _lim = float(abs(_q_anom.sel(year=YEARS)).max())
    _lims = (-_lim, _lim)

    ## loop over models (rows) and windows (columns)
    for _i, _model in enumerate(_labels):
        ## this row's reconstruction
        _recon = _recons[_model]

        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## Q* and the reconstruction in this window, flattened
            _q = _q_anom.sel(year=_y).values.ravel()
            _r = _recon.sel(year=_y).values.ravel()

            ## sample density, log color scale
            _hb = _ax.hexbin(
                _r,
                _q,
                gridsize=40,
                extent=(*_lims, *_lims),
                norm=matplotlib.colors.LogNorm(vmin=1, vmax=2000),
                cmap="cmo.amp",
                mincnt=1,
            )

            ## 1:1 line and zero lines, behind the samples
            _ax.plot(_lims, _lims, c="k", lw=0.8)
            _ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
            _ax.axvline(0, ls="-", c="gray", lw=0.5, zorder=0.1)

            ## equal axes, so the 1:1 line is at 45 degrees
            _ax.set_aspect("equal")

            ## window as the title on the top row
            if _i == 0:
                _ax.set_title(_y)

        ## row label: the model, shortened to fit
        _short = _labels[_model].replace("overlap, ", "overlap ")
        _short = _short.replace(", variability", ", var.")
        _axs[_i, 0].set_ylabel(_short + "\n" + r"$Q^*$ (W m$^{-2}$)", fontsize=9)

    ## one x-label for all panels, colorbar (after all panels)
    _fig.supxlabel(r"Reconstruction (W m$^{-2}$)", fontsize="medium")
    _fig.colorbar(_hb, ax=_axs, label="Samples", shrink=0.6)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "alpha_cloud_overlap_scatter", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(LAYERS, MODELS, SEASON, YEARS, a, coef, k_eff, k_lin, r2, season_alpha):
    ## summary for the shown windows, Jun-Dec means: a_i, effective k_i
    ## (W m^-2 %^-1), R^2, and each part's alpha_1 (yr^-1), alpha_2 (K^-1 yr^-1)
    for _model in list(MODELS) + ["lin"]:
        ## R^2
        _r2 = r2[_model].sel(month=SEASON, year=YEARS).mean("month").values.round(3)
        print(_model, "R2:", _r2)

        ## a and effective k (overlap models), or the linear k
        if _model == "lin":
            for _layer in k_lin.predictor.values:
                _k = k_lin.sel(predictor=_layer, month=SEASON, year=YEARS)
                print("   ", _layer, "k:", _k.mean("month").values.round(3))
        else:
            for _layer in LAYERS:
                _a = a[_model].sel(layer=_layer, month=SEASON, year=YEARS)
                _k = k_eff[_model].sel(layer=_layer, month=SEASON, year=YEARS)
                print(
                    "   ",
                    _layer,
                    "a:",
                    _a.mean("month").values.round(3),
                    "k:",
                    _k.mean("month").values.round(3),
                )

        ## each part's coefficients
        for _p in coef[_model]:
            _x1 = season_alpha(coef[_model][_p], "T1").sel(year=YEARS).values.round(3)
            _x2 = season_alpha(coef[_model][_p], "T2").sel(year=YEARS).values.round(3)
            print("   ", _p, "alpha_1:", _x1, "alpha_2:", _x2)
    return


if __name__ == "__main__":
    app.run()
