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
    # $\alpha_\text{cloud}$ split with a nonlinear $k$ (CESM2)

    Issue #3 (cloud feedback analysis). Mid cloud is mostly explained by high
    cloud, and convexly (`mid_high_scatter.py`, `mid_nonlinear_removed.py`).
    Instead of removing high cloud from mid cloud, here mid cloud is dropped as
    a predictor and the cloud shortwave effect is regressed on a nonlinear
    function of low and high cloud only: the nonlinearity moves into $k$.
    Since mid cloud tracks the shortwave better than high cloud (Decision, Dec
    4, 2026, issue #3), a second quadratic model uses low and mid cloud, with the
    high cloud mid cloud doesn't explain (High\*) as a linear extra.

    - **Anomalies** over Niño 3: cloud fractions $L$, $M$, $H$ (%), and swcre as a
      non-dimensional warming rate (yr$^{-1}$), each centered on its window's mean
      for each calendar month, as in `cloud_response.py`.
    - **Models**, each a least-squares regression of $-$swcre without intercept,
      in each window and calendar month, pooling members and years
      (`src.stats.regress_by_month`); every predictor is centered on its window
      and month's mean, so no intercept is needed:
        - **linear, L M High\***: $L$, $M$, High\* ($H - b'M$, $b'$ the slope of
          high on mid cloud in each window and calendar month), as in
          `cloud_response.py` (the same fit as the earlier $L$, Mid\*, $H$; only the
          credit moves to mid cloud);
        - **linear, no mid**: $L$, $H$;
        - **quadratic, no mid**: $L, L^2, H, H^2$ and $LH$, so each layer's
          $k$ ($-\partial Q^* / \partial C$) is linear in $L$ and $H$;
        - **quadratic L, M + High\***: $L, L^2, M, M^2$ and $LM$, plus High\*
          linear: mid cloud in place of high cloud (it tracks the shortwave
          better, `alpha_cloud_convective.py`), and the high cloud left over.
    - **Parts** of $-$swcre: low cloud, all terms in $L$ alone; mid cloud, all
      terms in $M$ alone; high cloud, all terms in $H$ (or High\*) alone; overlap,
      the $LH$ or $LM$ term (quadratic models only); residual, swcre minus the
      parts. Each part, as a
      warming rate, is fitted on $T$ like $\alpha_\text{cloud}$
      (`src.ro.fit_alpha`); the parts add up to $\alpha_\text{cloud}$. Ensemble
      fits only.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output** (`.pdf` and `.png`, in `SAVE_FP/cloud_feedback/figs/`):
    `alpha_cloud_nonlinear_k` (each part's change since 1870, Jun-Dec) and
    `alpha_cloud_nonlinear_k_r2` (fraction of swcre explained) and
    `alpha_cloud_nonlinear_k_scatter` ($Q^*$ against each model's reconstruction).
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
    import matplotlib
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## cmocean colormaps (registers "cmo.*" names with matplotlib)
    import cmocean

    ## this project's modules: data loading, plotting, RO data and feedback fits
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month (k, High*)
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return matplotlib, np, plt, src, xr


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

    ## the models: names and line colors
    MODELS = dict(
        lin_mid="linear, L M High*",
        lin_nomid="linear, no mid",
        quad="quadratic, no mid",
        quad_m="quadratic L, M + High*",
    )
    MODEL_COLORS = dict(lin_mid="k", lin_nomid="C0", quad="C1", quad_m="C2")

    ## the parts of alpha_cloud: names
    PARTS = dict(
        low="Low cloud",
        mid="Mid cloud",
        high="High (or High*) cloud",
        overlap="Overlap (LH or LM)",
        resid="Residual",
    )
    return (
        H_ML,
        MODELS,
        MODEL_COLORS,
        PARTS,
        REMOVE_MEDIAN,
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

    ## remove it, and convert to %
    cloud = 100 * (cloud.groupby("time.month") - _center).load()
    return (cloud,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The models' predictors
    """)
    return


@app.cell
def _(cloud, src):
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

    ## shorthand for the three fractions (%), dims (member, year, time)
    _L, _M, _H = cloud["cldlow"], cloud["cldmed"], cloud["cldhgh"]

    ## High*: high minus its slope on mid cloud times mid cloud (b' for each
    ## window and calendar month), as in cloud_response.py; centered like H and M
    _high_star, _ = src.stats.remove_regression_by_month(_H, _M)

    ## each model's predictors: name -> (centered predictor, part it belongs to)
    predictors = dict()

    ## linear with mid and High*, as in cloud_response.py
    predictors["lin_mid"] = dict(
        L=(_L, "low"), M=(_M, "mid"), Hstar=(_high_star, "high")
    )

    ## linear without mid cloud
    predictors["lin_nomid"] = dict(L=(_L, "low"), H=(_H, "high"))

    ## quadratic in L and H, plus the LH interaction, without mid cloud (k
    ## linear in L and H)
    predictors["quad"] = dict()
    for _j in [1, 2]:
        ## powers of each fraction, centered (powers of centered anomalies have
        ## nonzero mean)
        predictors["quad"][f"L{_j}"] = (center(_L**_j), "low")
        predictors["quad"][f"H{_j}"] = (center(_H**_j), "high")
    predictors["quad"]["LH"] = (center(_L * _H), "overlap")

    ## quadratic in L and M, plus the LM interaction, and High* linear (k linear
    ## in L and M)
    predictors["quad_m"] = dict()
    for _j in [1, 2]:
        ## powers of each fraction, centered, as above
        predictors["quad_m"][f"L{_j}"] = (center(_L**_j), "low")
        predictors["quad_m"][f"M{_j}"] = (center(_M**_j), "mid")
    predictors["quad_m"]["LM"] = (center(_L * _M), "overlap")

    ## the high cloud not explained (linearly) by mid cloud
    predictors["quad_m"]["Hstar"] = (_high_star, "high")
    return (predictors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Regress, split and fit each part
    """)
    return


@app.cell
def _(MODELS, data, np, predictors, src, swcre, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    ## alpha_cloud itself (the same for every model), dims (year, cycle, param)
    alpha_cloud = src.ro.fit_alpha(data["T_3"], swcre, cycle=cycle)

    ## for each model: k, R^2 and each part's fitted coefficients
    k = dict()
    r2 = dict()

    ## and each model's reconstruction of swcre (sum of the parts), dims
    ## (member, year, time)
    recon = dict()
    coef = dict()
    for _model in MODELS:
        ## predictors stacked, dims (member, year, time, predictor)
        _names = list(predictors[_model])
        _X_list = []
        for _n in _names:
            _X_list.append(predictors[_model][_n][0])

        ## labelled by predictor name
        _X = xr.concat(_X_list, dim="predictor").assign_coords(predictor=_names)
        _X = _X.transpose("member", "year", "time", "predictor")

        ## regression of -swcre, dims (year, month, predictor) and (year, month)
        k[_model], r2[_model] = src.stats.regress_by_month(_X, -swcre)

        ## each predictor's term k_j X_j, with each sample's window and month
        _terms = (_X.groupby("time.month") * k[_model]).drop_vars("month")

        ## parts of swcre: minus the sum of the terms belonging to each part
        _parts = xr.Dataset()
        for _n in _names:
            ## this predictor's part, and its term (sign: swcre = -sum of terms)
            _part = predictors[_model][_n][1]
            _term = -_terms.sel(predictor=_n, drop=True)

            ## add to that part (start it if new)
            if _part in _parts:
                _parts[_part] = _parts[_part] + _term
            else:
                _parts[_part] = _term

        ## reconstruction (sum of the parts), and the residual: swcre minus it
        recon[_model] = _parts.to_dataarray(dim="part").sum("part")
        _parts["resid"] = swcre - recon[_model]

        ## fit each part like the feedback (sign kept: positive damps T), dims
        ## (year, cycle, param)
        coef[_model] = xr.Dataset()
        for _p in _parts:
            coef[_model][_p] = src.ro.fit_alpha(data["T_3"], _parts[_p], cycle=cycle)
    return alpha_cloud, coef, r2, recon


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

    ## check: each model's parts add up to alpha_cloud (max abs error over
    ## windows, months and coefficients)
    for _model, _c in coef.items():
        _sum = _c.to_dataarray(dim="part").sum("part")
        _err = float(abs(_sum - alpha_cloud).max())
        print(_model, "max |sum of parts - alpha_cloud|:", _err)
    return (season_alpha,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change since 1870, Jun-Dec

    Rows: linear $\Delta\alpha_1$ (yr$^{-1}$) and quadratic $\Delta\alpha_2$
    (K$^{-1}$ yr$^{-1}$), change since the 1870 window. Columns:
    $\alpha_\text{cloud}$, then each part. One curve per model (a part a model
    doesn't have is not drawn).
    """)
    return


@app.cell
def _(
    MODELS,
    MODEL_COLORS,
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
    _fig, _axs = plt.subplots(2, 6, figsize=(12.5, 4.5), layout="constrained")
    for _i, _param in enumerate(_ylabels):
        for _j, _p in enumerate(_titles):
            _ax = _axs[_i, _j]

            ## one curve per model that has this part (alpha_cloud: all models,
            ## the same)
            for _model in MODELS:
                if _p == "total" or _p in coef[_model]:
                    ## this part's Jun-Dec mean coefficient
                    if _p == "total":
                        _x = season_alpha(alpha_cloud, _param)
                    else:
                        _x = season_alpha(coef[_model][_p], _param)

                    ## change since 1870
                    _dx = _x - _x.sel(year=YEAR0)
                    _ax.plot(
                        _dx.year, _dx, c=MODEL_COLORS[_model], label=MODELS[_model]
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
    _axs[0, -1].legend(loc="upper left", fontsize=8)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_nonlinear_k", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fraction of swcre explained

    $R^2$ of each model's regression, June-December mean over the monthly
    regressions.
    """)
    return


@app.cell
def _(MODELS, MODEL_COLORS, SEASON, XLINES, XTICKS, plt, r2, src):
    ## one curve per model
    _fig, _ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    for _model in MODELS:
        ## Jun-Dec mean R^2, dims (year,)
        _r2 = r2[_model].sel(month=SEASON).mean("month")
        _ax.plot(_r2.year, _r2, c=MODEL_COLORS[_model], label=MODELS[_model])

    ## labels, legend, year ticks
    _ax.set_ylabel(r"$R^2$, Jun-Dec")
    _ax.legend(fontsize=8)
    src.utils.add_vticks([_ax], xticks=XTICKS, xlines=XLINES)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_nonlinear_k_r2", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## $Q^*$ against each model's reconstruction

    As `swcre_reconstruction_scatter` (`swcre_reconstruction.py`): $Q^*$ (swcre,
    W m$^{-2}$, positive into the ocean) against the sum of a model's parts, one
    row per model, one column per window, all calendar months pooled (100
    members x 40 years x 12 months = 48,000 samples): number of samples in each
    hexagon (log scale), and the 1:1 line.
    """)
    return


@app.cell
def _(H_ML, MODELS, T_scale, YEARS, matplotlib, plt, recon, src, swcre):
    ## warming rate (non-dimensional, yr^-1) back to W m^-2: undo
    ## flux_to_tendency(F, H) / T_scale
    _to_wm2 = T_scale / src.data.flux_to_tendency(1.0, H=H_ML)

    ## one row per model, one column per window, shared axes
    _fig, _axs = plt.subplots(
        len(MODELS),
        len(YEARS),
        figsize=(7.5, 8.6),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    ## same limits for x and y, so the 1:1 line is the diagonal
    _lim = float(abs(_to_wm2 * swcre.sel(year=YEARS)).max())
    _lims = (-_lim, _lim)

    ## loop over models (rows) and windows (columns)
    for _i, _model in enumerate(MODELS):
        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## Q* and the reconstruction in this window (W m^-2), flattened
            _q = (_to_wm2 * swcre.sel(year=_y)).values.ravel()
            _r = (_to_wm2 * recon[_model].sel(year=_y)).values.ravel()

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

        ## row label: the model
        _axs[_i, 0].set_ylabel(MODELS[_model] + "\n" + r"$Q^*$ (W m$^{-2}$)")

    ## one x-label for all panels, colorbar (after all panels)
    _fig.supxlabel(r"Reconstruction (W m$^{-2}$)", fontsize="medium")
    _fig.colorbar(_hb, ax=_axs, label="Samples", shrink=0.6)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "alpha_cloud_nonlinear_k_scatter", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell
def _(MODELS, SEASON, YEARS, coef, r2, season_alpha):
    ## summary: Jun-Dec alpha_1 (yr^-1) and alpha_2 (K^-1 yr^-1) of each part in
    ## the shown windows, and R^2, for each model
    for _model in MODELS:
        ## R^2, Jun-Dec mean
        _r2 = r2[_model].sel(month=SEASON, year=YEARS).mean("month").values.round(3)
        print(MODELS[_model], "R2:", _r2)

        ## each part's coefficients
        for _p in coef[_model]:
            _x1 = season_alpha(coef[_model][_p], "T1").sel(year=YEARS).values.round(3)
            _x2 = season_alpha(coef[_model][_p], "T2").sel(year=YEARS).values.round(3)
            print("   ", _p, "alpha_1:", _x1, "alpha_2:", _x2)
    return


if __name__ == "__main__":
    app.run()
