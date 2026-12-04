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
    # $\alpha_\text{cloud}$ from local shortwave models, averaged over Niño 3 (CESM2)

    Issue #3 (cloud feedback analysis). Sections 5-10 of `cloud_feedback.md`
    predict the Niño 3 cloud shortwave effect $Q^*$ from the Niño 3 cloud
    fractions. Here $Q^*$ is predicted at each grid point from that point's
    cloud fractions, and the parts are then averaged over Niño 3. Question: is
    the Niño 3 nonlinearity (the convex $k$ of the quadratic model, the
    residual $\alpha_2$) a result of averaging responses that differ from
    point to point?

    - **Fields**: at each grid point, the anomalies (ensemble mean removed) of
      low, mid and high cloud $L$, $M$, $H$ (%; CAM's `CLDLOW`, `CLDMED`,
      `CLDHGH`) and of $Q^*$ = `fsns` $-$ `fsnsc` (the shortwave the clouds
      add, positive into the ocean), as the warming rate of a 50 m mixed layer
      divided by $T_\text{scale}$ = 1.23 K (yr$^{-1}$, as $\alpha$'s fits use).
      Reconstructed from the consolidated EOF data
      (`src.data.load_window_field`), one window at a time.
    - **Windows**: the RO windows 1870 (1850-1889), 2010 (1990-2029) and 2080
      (2060-2099). Each field is centered on its window's mean for each
      calendar month (over members and years) at each point, as $T$ (the
      Niño 3 SST anomaly, `src.ro.load_ro_data`).
    - **Models** of $-Q^*$, least squares without intercept, in each window and
      calendar month, pooling the 100 members and 40 years (4,000 samples);
      powers and products are centered again on their window and month mean:
        - **quadratic, no mid**: $L$, $L^2$, $H$, $H^2$, $LH$ (section 10's
          working model);
        - **linear, L M H**: $L$, $M$, $H$ (section 4);
        - **linear, L Mid\* H**: $L$, Mid\* $= M - bH$, $H$ (section 5), with $b$
          the slope of $M$ on $H$ at the same point (or over Niño 3, for the
          Niño 3 variant).
    - **Variants**, for where the coefficients $k$ are fitted:
        - **Niño 3**: on the Niño 3 averages, as in `cloud_feedback.md`
          (reproduces sections 5 and 10);
        - **pooled**: one set of $k$ for all 96 Niño 3 grid points, fitted on
          the samples of all of them (each point's own predictors);
        - **local**: one set of $k$ at each grid point.
    - **Parts** of $Q^*$ at each point: low cloud (terms in $L$ alone), mid cloud
      ($M$ or Mid\*), high cloud (terms in $H$ alone), overlap ($LH$) and the
      residual ($Q^*$ minus the sum of the others). Each part, averaged over
      Niño 3 (cos-latitude weights, as `src.utils.get_nino3`), is fitted on $T$
      like $\alpha_\text{cloud}$: the cubic fit of `src.ro.fit_alpha`, with
      minus the coefficients, so $\alpha > 0$ damps $T$. The parts add up to
      $\alpha_\text{cloud}$ in every variant. Local maps: each point's parts
      fitted on the Niño 3 $T$.
    - **Coefficients**: $\alpha_1$ (yr$^{-1}$, the feedback on small $T$) and
      $\alpha_2$ (K$^{-1}$ yr$^{-1}$, the asymmetry: $\alpha_2 > 0$ damps warm
      anomalies more); $k$ in W m$^{-2}$ %$^{-1}$ (positive: shortwave blocked
      per % of cloud), curvature terms in W m$^{-2}$ %$^{-2}$. June-December
      means of the monthly values.
    - **$R^2$**: of the regression itself (local: the Niño 3 mean of each
      point's $R^2$), and of the Niño 3 average: 1 minus the residual's sum of
      squares over $Q^*$'s, both averaged over Niño 3 first (comparable across
      variants).

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc`, `consolidated/flux_anom_with_clearsky.nc`.
    The fits are cached in `CACHE_FP/cloud_feedback/alpha_cloud_local.nc`.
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

    ## plotting, map projections, plotting style
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import seaborn as sns

    ## registers cmocean's colormaps with matplotlib ("cmo.balance", "cmo.amp")
    import cmocean

    ## this project's modules: data loading, plotting
    import src.data
    import src.plot

    ## RO data and feedback fits, regressions
    import src.ro
    import src.stats

    ## older general utilities (Niño 3 average, map setup, boxes)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return ccrs, np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell
def _():
    ## mixed-layer depth (m) for converting Q* to a warming rate
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## the fits are cached under CACHE_FP/cloud_feedback; set True to recompute
    ## them after changing REMOVE_MEDIAN, YEARS, the models or the variants (the
    ## season and the plots don't need it)
    RECOMPUTE = False

    ## calendar months averaged: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows
    YEARS = [1870, 2010, 2080]

    ## changes shown: (later window, earlier window)
    CHANGES = [(2010, 1870), (2080, 2010)]

    ## cloud fractions: low, mid, high
    CLOUD_VARS = ["cldlow", "cldmed", "cldhgh"]

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = (210, 270)
    NINO3_LATS = (-5, 5)

    ## the models and variants: names
    MODELS = dict(
        quad="quadratic, no mid",
        lin_lmh="linear, L M H",
        lin_mid="linear, L Mid* H",
    )
    VARIANTS = dict(nino3="Niño 3", pooled="pooled", local="local")

    ## the parts of Q*, and every predictor of any model (models without one
    ## get NaN)
    PARTS = dict(
        low="Low cloud",
        mid="Mid cloud",
        high="High cloud",
        overlap="Overlap (LH)",
        resid="Residual",
    )
    PREDICTORS = ["L", "L2", "M", "Mstar", "H", "H2", "LH"]

    ## map changes are divided by the tropical warming between the windows: the
    ## forced mean SST over 30°S-30°N, all longitudes (as cloud_response_maps.py)
    TROP_LAT = 30

    ## map extent: the whole domain of the consolidated data (101°E-61°W,
    ## 29°S-29°N)
    LON_RANGE = (101, 299)
    MAX_LAT = 29
    return (
        CHANGES,
        CLOUD_VARS,
        H_ML,
        LON_RANGE,
        MAX_LAT,
        MODELS,
        NINO3_LATS,
        NINO3_LONS,
        PARTS,
        PREDICTORS,
        RECOMPUTE,
        REMOVE_MEDIAN,
        SEASON,
        TROP_LAT,
        VARIANTS,
        YEARS,
    )


@app.cell
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Models and parts
    """)
    return


@app.cell
def _(NINO3_LATS, NINO3_LONS, PARTS, PREDICTORS, np, src, xr):
    def center_samples(x):
        """
        Remove the mean over the samples (members and years of one window and
        calendar month), separately at each point.

        Args:
            - x (xr.DataArray): dims (s, ...)

        Returns:
            - x_c (xr.DataArray): x minus its mean over s, same dims
        """

        ## mean over the samples
        x_c = x - x.mean("s")

        return x_c

    def get_predictors(L, M, H, model):
        """
        One model's predictors, each with the part of Q* it belongs to.

        Args:
            - L, M, H (xr.DataArray): centered low, mid, high cloud (%), dims
              (s, ...) (e.g. a grid, or none for Niño 3 averages)
            - model (str): "quad", "lin_lmh" or "lin_mid"

        Returns:
            - predictors (dict): name -> (xr.DataArray of the same dims as L,
              part name)
            - b (xr.DataArray or None): for "lin_mid", the slope of M on H
              (no intercept) at each point, dims (...); None otherwise
        """

        ## the predictors of each model; b only for lin_mid
        predictors = dict()
        b = None
        if model == "quad":
            ## L, L^2, H, H^2, LH; powers and the product are centered again
            ## (powers of centered anomalies have a nonzero mean)
            predictors["L"] = (L, "low")
            predictors["L2"] = (center_samples(L**2), "low")

            ## high cloud and its square, then the product
            predictors["H"] = (H, "high")
            predictors["H2"] = (center_samples(H**2), "high")
            predictors["LH"] = (center_samples(L * H), "overlap")

        elif model == "lin_lmh":
            ## the three fractions
            predictors["L"] = (L, "low")
            predictors["M"] = (M, "mid")
            predictors["H"] = (H, "high")

        elif model == "lin_mid":
            ## slope of M on H at each point (no intercept: both centered)
            b, _ = src.stats.regress_samples(H.expand_dims(predictor=["H"]), M)
            b = b.sel(predictor="H", drop=True)

            ## Mid*: mid cloud minus its high-cloud part
            predictors["L"] = (L, "low")
            predictors["Mstar"] = (M - b * H, "mid")
            predictors["H"] = (H, "high")

        else:
            raise ValueError(f"unknown model: {model}")

        return predictors, b

    def split_parts(predictors, Q, pooled):
        """
        Regress -Q* on a model's predictors and split Q* into parts.

        Args:
            - predictors (dict): from get_predictors
            - Q (xr.DataArray): centered Q* (yr^-1), same dims as the
              predictors, (s, ...)
            - pooled (bool): if True, one set of coefficients for all points
              (the samples of all points pooled); if False, one per point

        Returns:
            - parts (xr.DataArray): Q*'s parts (yr^-1), dims (part, s, ...), part
              as PARTS (NaN for a part the model lacks); they add up to Q
            - k (xr.DataArray): coefficients (yr^-1 per % or %^2), dims (...,
              predictor) without the grid dims if pooled; predictor as
              PREDICTORS (NaN for a predictor the model lacks)
            - r2 (xr.DataArray): fraction of Q*'s sum of squares explained, dims
              (...) (none if pooled)
        """

        ## predictors stacked, dims (predictor, s, ...)
        names = list(predictors)
        X_list = []
        for name in names:
            X_list.append(predictors[name][0])

        ## labelled by predictor name
        X = xr.concat(X_list, dim="predictor").assign_coords(predictor=names)

        ## regression of -Q*: on all points' samples at once, or point by point
        if pooled:
            ## pool each point's samples into one sample dim "sp"
            grid_dims = ["latitude", "longitude"]
            X_s = X.stack(sp=["s", *grid_dims])
            Q_s = Q.stack(sp=["s", *grid_dims])

            ## one regression over all of them
            k, r2 = src.stats.regress_samples(X_s, -Q_s, sample_dim="sp")
        else:
            ## one regression per point
            k, r2 = src.stats.regress_samples(X, -Q)

        ## each predictor's term k_j X_j (Q* = minus the sum of the terms)
        terms = -(X * k)

        ## sum the terms of each part
        parts = xr.Dataset()
        for name in names:
            part = predictors[name][1]
            if part in parts:
                parts[part] = parts[part] + terms.sel(predictor=name, drop=True)
            else:
                parts[part] = terms.sel(predictor=name, drop=True)

        ## residual: Q* minus the sum of the parts
        recon = parts.to_dataarray(dim="part").sum("part")
        parts["resid"] = Q - recon

        ## every part and predictor label, NaN where the model has none
        parts = parts.to_dataarray(dim="part").reindex(part=list(PARTS))
        k = k.reindex(predictor=PREDICTORS)

        return parts, k, r2

    def get_cubic_pinv(T_m):
        """
        Pseudo-inverse of the cubic fit's predictors T, T^2, T^3, as in
        src.ro.fit_alpha, for one window and calendar month.

        Args:
            - T_m (xr.DataArray): non-dimensional T, dims (s,)

        Returns:
            - P (xr.DataArray): dims (param, s), param as src.ro.R_PARAMS; P x
              gives the cubic fit's coefficients of any x on the samples s
        """

        ## predictors T, T^2, T^3, dims (s, param)
        powers = []
        for i in range(1, 4):
            powers.append(T_m.values**i)
        X = np.stack(powers, axis=-1)

        ## pseudo-inverse, dims (param, s), labelled like T_m
        P = xr.DataArray(
            np.linalg.pinv(X),
            coords=dict(param=src.ro.R_PARAMS, s=T_m.s.values),
            dims=["param", "s"],
        )

        return P

    def nino3_avg(x):
        """
        Niño 3 average with cos-latitude weights, as src.utils.get_nino3.

        Args:
            - x (xr.DataArray): dims (..., latitude, longitude)

        Returns:
            - x_avg (xr.DataArray): dims (...)
        """

        ## the box, then the weighted mean
        idx = dict(latitude=slice(*NINO3_LATS), longitude=slice(*NINO3_LONS))
        x_avg = src.utils.spatial_avg(x.sel(idx))

        return x_avg

    return (
        center_samples,
        get_cubic_pinv,
        get_predictors,
        nino3_avg,
        split_parts,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit each window and calendar month

    One window's fields at a time (five variables, 3.7 GB), one calendar month
    at a time. For each model: the local variant on the whole grid (maps), the
    pooled variant on the Niño 3 points, the Niño 3 variant on the averages.
    """)
    return


@app.cell
def _(
    CLOUD_VARS,
    H_ML,
    MODELS,
    NINO3_LATS,
    NINO3_LONS,
    RECOMPUTE,
    REMOVE_MEDIAN,
    T_scale,
    VARIANTS,
    YEARS,
    center_samples,
    data,
    get_cubic_pinv,
    get_predictors,
    nino3_avg,
    np,
    split_parts,
    src,
    xr,
):
    def fit_month(T_m, L, M, H, Q):
        """
        All models and variants for one window and calendar month.

        Args:
            - T_m (xr.DataArray): non-dimensional T, dims (s,)
            - L, M, H (xr.DataArray): centered cloud fractions (%), dims (s,
              latitude, longitude)
            - Q (xr.DataArray): centered Q* (yr^-1), same dims

        Returns:
            - out (xr.Dataset): maps of the local variant (alpha of Q* and of
              each part, R^2, k, VIF of L M H, b of Mid*) and Niño 3 results of
              every variant (alpha of the averaged parts, R^2, k); see the
              variable names
        """

        ## the cubic fit on T, as a matrix acting on the samples
        P = get_cubic_pinv(T_m)

        ## alpha of Q* at each point and over Niño 3 (minus the coefficients)
        out = xr.Dataset()
        out["alpha_cloud_map"] = -xr.dot(P, Q, dim="s")
        out["alpha_cloud_n3"] = -xr.dot(P, nino3_avg(Q), dim="s")

        ## the Niño 3 points only, for the pooled variant
        box = dict(latitude=slice(*NINO3_LATS), longitude=slice(*NINO3_LONS))

        ## Niño 3 averages, for the Niño 3 variant
        avg = dict(L=nino3_avg(L), M=nino3_avg(M), H=nino3_avg(H), Q=nino3_avg(Q))

        ## results of each model, to stack along "model" afterwards
        res = dict()
        for name in [
            "alpha_map",
            "r2_map",
            "k_map",
            "b_map",
            "alpha_n3",
            "r2_n3",
            "r2_fit",
            "k_n3",
        ]:
            res[name] = []

        ## loop over models
        for model in MODELS:

            ## local: predictors and fit at each point of the grid
            pred, b = get_predictors(L, M, H, model)
            parts, k, r2 = split_parts(pred, Q, pooled=False)

            ## local maps: each point's parts fitted on T; R^2, k
            res["alpha_map"].append(-xr.dot(P, parts, dim="s"))
            res["r2_map"].append(r2)
            res["k_map"].append(k)

            ## local b of Mid* (NaN map for the other models)
            if b is None:
                res["b_map"].append(xr.full_like(r2, np.nan))
            else:
                res["b_map"].append(b)

            ## VIF of the linear L M H model at each point
            if model == "lin_lmh":
                _X = xr.concat([pred["L"][0], pred["M"][0], pred["H"][0]], "predictor")
                _X = _X.assign_coords(predictor=["L", "M", "H"])
                ## its own predictor dim (vif_predictor), so the Dataset doesn't
                ## align k_map's predictor dim to these three labels
                _vif = src.stats.get_vif_samples(_X)
                out["vif_map"] = _vif.rename(predictor="vif_predictor")

            ## the variants' Niño 3-averaged parts, regression R^2 and k
            parts_n3 = dict()
            r2_fit = dict()
            k_n3 = dict()

            ## local: averages of the local parts, R^2 and k
            parts_n3["local"] = nino3_avg(parts)
            r2_fit["local"] = nino3_avg(r2)
            k_n3["local"] = nino3_avg(k)

            ## pooled: one fit for all Niño 3 points (local Mid* slope b)
            _pred_box = dict()
            for _n, (_x, _part) in pred.items():
                _pred_box[_n] = (_x.sel(box), _part)

            ## fit, then average the parts over Niño 3
            _parts, k_n3["pooled"], r2_fit["pooled"] = split_parts(
                _pred_box, Q.sel(box), pooled=True
            )
            parts_n3["pooled"] = nino3_avg(_parts)

            ## Niño 3: predictors and fit on the averages
            _pred, _ = get_predictors(avg["L"], avg["M"], avg["H"], model)
            parts_n3["nino3"], k_n3["nino3"], r2_fit["nino3"] = split_parts(
                _pred, avg["Q"], pooled=False
            )

            ## each variant: alpha of the parts, R^2 of the Niño 3 average
            _alpha = []
            _r2 = []
            for variant in VARIANTS:
                _alpha.append(-xr.dot(P, parts_n3[variant], dim="s"))
                _resid = parts_n3[variant].sel(part="resid")
                _r2.append(1 - (_resid**2).sum("s") / (avg["Q"] ** 2).sum("s"))

            ## stack the variants
            _vdim = xr.DataArray(list(VARIANTS), dims="variant")
            res["alpha_n3"].append(xr.concat(_alpha, dim=_vdim))
            res["r2_n3"].append(xr.concat(_r2, dim=_vdim))

            ## same order for the regression's own R^2 and k
            _r2_fit = []
            _k = []
            for variant in VARIANTS:
                _r2_fit.append(r2_fit[variant])
                _k.append(k_n3[variant])

            ## stack the variants
            res["r2_fit"].append(xr.concat(_r2_fit, dim=_vdim))
            res["k_n3"].append(xr.concat(_k, dim=_vdim))

        ## stack the models
        _mdim = xr.DataArray(list(MODELS), dims="model")
        for name, values in res.items():
            out[name] = xr.concat(values, dim=_mdim)

        return out

    def compute_window(year):
        """
        Fit all models and variants in one window, month by month.

        Args:
            - year (int): window center (1870, 2010, 2080, ...)

        Returns:
            - out (xr.Dataset): fit_month's output with a month dim (1-12) and a
              length-1 year dim
        """

        ## anomaly fields of the window, dims (year, member, time, latitude,
        ## longitude)
        fields = src.data.load_window_field(CLOUD_VARS + ["fsns", "fsnsc"], year)
        fields = fields.load()

        ## cloud in %, Q* as a non-dimensional warming rate (yr^-1)
        cloud = 100 * fields[CLOUD_VARS]
        _swcre = fields["fsns"] - fields["fsnsc"]
        Q = src.data.flux_to_tendency(_swcre, H=H_ML) / T_scale

        ## the same window's T, dims (year, member, time)
        T = data["T_3"].sel(year=[year])

        ## one calendar month at a time
        out_list = []
        for month in range(1, 13):

            ## the month's samples, dims (s, ...), s = (time, member)
            T_m = src.stats.stack_month(T, month).isel(year=0)
            cloud_m = src.stats.stack_month(cloud, month).isel(year=0)
            Q_m = src.stats.stack_month(Q, month).isel(year=0)

            ## T's and the fields' samples must be in the same order
            if not np.array_equal(T_m.s.values, Q_m.s.values):
                raise ValueError("T and the fields' samples differ")

            ## plain sample index (no MultiIndex), so the samples can be
            ## stacked with the grid dims
            _s = np.arange(T_m.sizes["s"])

            ## replace the (time, member) index by it
            T_m = T_m.drop_vars(["s", "time", "member"]).assign_coords(s=_s)
            cloud_m = cloud_m.drop_vars(["s", "time", "member"]).assign_coords(s=_s)
            Q_m = Q_m.drop_vars(["s", "time", "member"]).assign_coords(s=_s)

            ## center on the window and month's mean (or median) at each point
            if REMOVE_MEDIAN:
                cloud_m = cloud_m - cloud_m.median("s")
                Q_m = Q_m - Q_m.median("s")
            else:
                cloud_m = center_samples(cloud_m)
                Q_m = center_samples(Q_m)

            ## all models and variants
            out_list.append(
                fit_month(
                    T_m, cloud_m["cldlow"], cloud_m["cldmed"], cloud_m["cldhgh"], Q_m
                )
            )

        ## stack the months, label the window
        out = xr.concat(out_list, dim=xr.DataArray(np.arange(1, 13), dims="month"))
        out = out.expand_dims(year=[year])

        return out

    def _compute():
        """
        All windows (see compute_window).

        Returns:
            - fits (xr.Dataset): dims include (year, month)
        """

        ## one window at a time
        fits_list = []
        for year in YEARS:
            fits_list.append(compute_window(year))
        fits = xr.concat(fits_list, dim="year")

        return fits

    ## read the cache, or compute and cache
    fits = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "alpha_cloud_local.nc"),
        _compute,
        recompute=RECOMPUTE,
    )
    return (fits,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checks

    The parts add up to $\alpha_\text{cloud}$ (each variant over Niño 3, and at
    each point); the Niño 3 $\alpha_\text{cloud}$ equals the fit of the Niño 3
    series (`src.ro.fit_alpha` on `src.ro.load_ro_flux_data`).
    """)
    return


@app.cell
def _(H_ML, REMOVE_MEDIAN, T_scale, YEARS, data, fits, np, src, xr):
    ## sum of the parts minus alpha_cloud: Niño 3 (every variant), and maps
    _err_n3 = fits["alpha_n3"].sum("part") - fits["alpha_cloud_n3"]
    _err_map = fits["alpha_map"].sum("part") - fits["alpha_cloud_map"]

    ## largest errors
    print("max |sum of parts - alpha_cloud|, Niño 3:", float(abs(_err_n3).max()))
    print("max |sum of parts - alpha_cloud|, maps:", float(abs(_err_map).max()))

    ## Niño 3 alpha_cloud from the Niño 3 series, dims (year, cycle, param)
    _Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=["swcre"], H=H_ML, remove_median=REMOVE_MEDIAN
    )
    _cycle = xr.DataArray(np.arange(1, 13), dims="cycle")
    _alpha = src.ro.fit_alpha(
        data["T_3"].sel(year=YEARS), _Q["swcre"].sel(year=YEARS), cycle=_cycle
    )

    ## against the average of the fields
    _alpha = _alpha.rename(cycle="month")
    _err = fits["alpha_cloud_n3"] - _alpha
    print(
        "max |alpha_cloud (fields) - alpha_cloud (Niño 3 series)|:",
        float(abs(_err).max()),
    )
    return


@app.cell
def _(MODELS, SEASON, T_scale, VARIANTS, YEARS, fits):
    def season_mean(x, param=None):
        """
        June-December mean; for an alpha coefficient, in per-kelvin units.

        Args:
            - x (xr.DataArray): dims include month (and param if param is set)
            - param (str or None): "T1" (alpha_1, yr^-1) or "T2" (alpha_2,
              K^-1 yr^-1); None for a quantity without param

        Returns:
            - x_season (xr.DataArray): dims of x without month (and param)
        """

        ## the fit's T is non-dimensional (T_kelvin / T_scale): the quadratic
        ## coefficient gains one factor 1 / T_scale per kelvin
        if param is None:
            x_sel = x
        elif param == "T1":
            x_sel = x.sel(param=param)
        else:
            x_sel = x.sel(param=param) / T_scale

        ## mean over the season's calendar months
        x_season = x_sel.sel(month=SEASON).mean("month")

        return x_season

    ## summary: Jun-Dec alpha_1 and alpha_2 of each part, and R^2, per model and
    ## variant, in the three windows
    print("alpha_cloud a1:", season_mean(fits["alpha_cloud_n3"], "T1").values.round(3))
    print("alpha_cloud a2:", season_mean(fits["alpha_cloud_n3"], "T2").values.round(3))
    for _model in MODELS:
        for _variant in VARIANTS:
            ## R^2 of the Niño 3 average and of the regression itself
            _sel = dict(model=_model, variant=_variant)
            _r2 = season_mean(fits["r2_n3"].sel(_sel)).values.round(3)
            _r2f = season_mean(fits["r2_fit"].sel(_sel)).values.round(3)

            ## print them
            print(
                MODELS[_model], "|", _variant, "| R2 (Niño 3):", _r2, "R2 (fit):", _r2f
            )

            ## each part's coefficients in the windows
            for _p in fits.part.values:
                _a = fits["alpha_n3"].sel(**_sel, part=_p)
                _a1 = season_mean(_a, "T1").sel(year=YEARS).values.round(3)
                _a2 = season_mean(_a, "T2").sel(year=YEARS).values.round(3)

                ## print them
                print("    ", _p, "a1:", _a1, "a2:", _a2)
    return (season_mean,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change over Niño 3, by variant

    Rows: for each model, the change of the June-December $\alpha_1$ (yr$^{-1}$)
    and $\alpha_2$ (K$^{-1}$ yr$^{-1}$) from 1870 to 2010 and from 2010 to
    2080 (not divided by the warming, as in `cloud_feedback.md`). Columns:
    $\alpha_\text{cloud}$ (the same for every variant), then each part of the
    Niño 3-averaged $Q^*$. Bars: the variants (where $k$ is fitted).
    """)
    return


@app.cell
def _(CHANGES, MODELS, PARTS, VARIANTS, fits, np, plt, season_mean, src):
    ## columns: alpha_cloud, then the parts
    _titles = dict(total=r"$\alpha_\text{cloud}$", **PARTS)

    ## coefficient labels
    _coefs = dict(
        T1=r"$\Delta\alpha_1$ (yr$^{-1}$)", T2=r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## bar positions: one group per change, one bar per variant
    _x = np.arange(len(CHANGES))
    _width = 0.8 / len(VARIANTS)

    ## one row per model and coefficient, one column per part
    _fig, _axs = plt.subplots(
        2 * len(MODELS),
        len(_titles),
        figsize=(11, 10),
        sharey="row",
        layout="constrained",
    )
    for _i, _model in enumerate(MODELS):
        for _j, _param in enumerate(_coefs):
            _row = 2 * _i + _j
            for _c, _p in enumerate(_titles):
                _ax = _axs[_row, _c]

                ## alpha_cloud: one black bar per change
                if _p == "total":
                    _a = season_mean(fits["alpha_cloud_n3"], _param)
                    _d = []
                    for _late, _early in CHANGES:
                        _d.append(float(_a.sel(year=_late) - _a.sel(year=_early)))

                    ## bars
                    _ax.bar(_x, _d, width=_width, color="k")

                ## a part: one bar per variant (skipped where the model lacks it)
                else:
                    _a = season_mean(
                        fits["alpha_n3"].sel(model=_model, part=_p), _param
                    )
                    for _v, _variant in enumerate(VARIANTS):
                        ## change of this variant's coefficient
                        _av = _a.sel(variant=_variant)
                        _d = []
                        for _late, _early in CHANGES:
                            _d.append(float(_av.sel(year=_late) - _av.sel(year=_early)))

                        ## bar, offset by variant
                        _ax.bar(
                            _x + (_v - 1) * _width,
                            _d,
                            width=_width,
                            color=f"C{_v}",
                            label=VARIANTS[_variant],
                        )

                    ## hide the panel of a part this model doesn't have
                    if bool(_a.isnull().all()):
                        _ax.set_visible(False)

                ## zero line, change labels on the bottom row only
                _ax.axhline(0, c="k", lw=0.6)
                _ax.set_xticks(_x)
                if _row == 2 * len(MODELS) - 1:
                    _ax.set_xticklabels(
                        [f"{_e}→{_l}" for _l, _e in CHANGES], fontsize=8
                    )
                else:
                    _ax.set_xticklabels([])

                ## column titles on the top row
                if _row == 0:
                    _ax.set_title(_titles[_p])

            ## row label: model and coefficient
            _axs[_row, 0].set_ylabel(MODELS[_model] + "\n" + _coefs[_param], fontsize=9)

    ## legend (variants) in the residual panel of the first row
    _axs[0, -1].legend(fontsize=8)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "alpha_cloud_local_parts", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fraction of $Q^*$ explained over Niño 3

    June-December mean $R^2$ of the Niño 3 average (bars: 1 minus the
    Niño 3-averaged residual's sum of squares over that of the Niño 3 $Q^*$),
    and of the regression itself (dots: local, the Niño 3 mean of each point's
    $R^2$; pooled, over all Niño 3 points' samples; Niño 3, the same as the bar).
    One panel per model; bars by window and variant.
    """)
    return


@app.cell
def _(MODELS, VARIANTS, YEARS, fits, np, plt, season_mean, src):
    ## bar positions: one group per window, one bar per variant
    _x = np.arange(len(YEARS))
    _width = 0.8 / len(VARIANTS)

    ## one panel per model
    _fig, _axs = plt.subplots(
        1, len(MODELS), figsize=(8, 2.6), sharey=True, layout="constrained"
    )
    for _i, _model in enumerate(MODELS):
        _ax = _axs[_i]
        for _v, _variant in enumerate(VARIANTS):
            ## R^2 of the Niño 3 average and of the fit, dims (year,)
            _sel = dict(model=_model, variant=_variant)
            _r2 = season_mean(fits["r2_n3"].sel(_sel)).sel(year=YEARS)
            _r2f = season_mean(fits["r2_fit"].sel(_sel)).sel(year=YEARS)

            ## bars and dots, offset by variant
            _xv = _x + (_v - 1) * _width
            _ax.bar(_xv, _r2, width=_width, color=f"C{_v}", label=VARIANTS[_variant])
            _ax.plot(_xv, _r2f, "o", c="k", ms=3)

        ## labels
        _ax.set_title(MODELS[_model], fontsize=10)
        _ax.set_xticks(_x)
        _ax.set_xticklabels(YEARS)

    ## y range, labels, legend
    _axs[0].set_ylim(0.5, 1)
    _axs[0].set_ylabel(r"$R^2$, Jun-Dec")
    _axs[-1].legend(fontsize=8, loc="lower left")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "alpha_cloud_local_r2", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps of the local fits

    Local variant only (one regression per grid point). Columns: the 1870,
    2010 and 2080 windows, then the changes 1870 → 2010 and 2010 → 2080
    divided by the tropical warming between the windows (forced 30°S-30°N mean
    SST, as `cloud_response_maps.py`). June-December means. The linear L M H
    and L Mid\* H models span the same predictors at each point (Mid\* is
    $M - bH$ with that point's $b$), so their $R^2$, residual and low-cloud
    part are identical; only the split between mid and high cloud differs.
    $k$ in W m$^{-2}$ %$^{-1}$ (squares and the product: W m$^{-2}$ %$^{-2}$);
    $\alpha$ of each point's $Q^*$ fitted on the Niño 3 $T$.
    """)
    return


@app.cell
def _(CHANGES, TROP_LAT, src):
    ## tropical warming between the windows of each change (K)
    WARMING = src.data.get_window_warming(
        src.data.load_trop_sst_forced(lat_bound=TROP_LAT),
        CHANGES,
        window_size=src.ro.WINDOW_SIZE,
        stride=src.ro.STRIDE,
    )
    WARMING
    return (WARMING,)


@app.cell
def _(
    CHANGES,
    LON_RANGE,
    MAX_LAT,
    NINO3_LATS,
    NINO3_LONS,
    WARMING,
    YEARS,
    ccrs,
    plt,
    src,
):
    def plot_map_rows(rows, name, row_height=1.2):
        """
        Grid of tropical Pacific maps: one row per field, one column per window,
        then one per change (per K of tropical warming); two colorbars per row
        (windows, changes). Saves the figure (PDF and PNG).

        Args:
            - rows (list of dict): one per row, with keys "label" (str, row
              label and colorbar unit), "data" (xr.DataArray, dims (year,
              latitude, longitude)), "levels" (np.ndarray, windows),
              "change_levels" (np.ndarray, changes, an odd number of bins),
              "cmap" (str, windows' colormap)
            - name (str): figure file name
            - row_height (float): height of one row (inches)

        Returns:
            - fig (matplotlib Figure): the figure
        """

        ## columns: the windows, then the changes
        n_win = len(YEARS)
        n_col = n_win + len(CHANGES)

        ## figure and maps centered on the Pacific
        fig = plt.figure(
            figsize=(14, row_height * len(rows) + 0.6), layout="constrained"
        )
        axs = src.utils.subplots_with_proj(
            fig,
            proj=ccrs.PlateCarree(central_longitude=200),
            nrows=len(rows),
            ncols=n_col,
        )
        axs = axs.reshape(len(rows), n_col)

        ## loop over rows (fields)
        for i, row in enumerate(rows):

            ## each window, then each change per K
            fields = []
            for y in YEARS:
                fields.append(
                    (str(y), row["data"].sel(year=y), row["levels"], row["cmap"])
                )
            for late, early in CHANGES:
                ## change per K of tropical warming, titled with the warming
                dT = WARMING[(late, early)]
                diff = (row["data"].sel(year=late) - row["data"].sel(year=early)) / dT

                ## title with the warming it is divided by
                title = f"({late} − {early}) / {dT:.2f} K"
                fields.append((title, diff, row["change_levels"], "cmo.balance"))

            ## the maps of this row
            cps = []
            for j, (title, field, levels, cmap) in enumerate(fields):
                ax = axs[i, j]

                ## coastlines, filled contours, Niño 3 box
                src.utils.plot_setup_pac(ax, max_lat=MAX_LAT, lon_range=LON_RANGE)
                cps.append(src.plot.plot_field_map(ax, field, levels=levels, cmap=cmap))
                src.utils.plot_box(ax, lons=NINO3_LONS, lats=NINO3_LATS, c="k", lw=0.8)

                ## column titles on the top row
                if i == 0:
                    ax.set_title(title, fontsize=10)

            ## colorbars: windows (diverging ticks if centered on 0), changes
            if row["cmap"] == "cmo.balance":
                ticks = src.plot.symmetric_ticks(row["levels"])
            else:
                ticks = None
            fig.colorbar(cps[0], ax=axs[i, :n_win], ticks=ticks, shrink=0.9)
            fig.colorbar(
                cps[n_win],
                ax=axs[i, n_win:],
                ticks=src.plot.symmetric_ticks(row["change_levels"]),
                shrink=0.9,
            )

            ## row label left of the first column
            axs[i, 0].text(
                -0.42,
                0.5,
                row["label"],
                rotation=90,
                va="center",
                ha="center",
                fontsize=9,
                transform=axs[i, 0].transAxes,
            )

        ## latitude labels on the left; longitude labels on the bottom row
        src.plot.add_lat_labels(axs)
        src.plot.add_lon_labels(axs[-1])

        ## save PDF and PNG
        src.plot.save_fig(fig, name, subdir="cloud_feedback/figs", png=True)

        return fig

    return (plot_map_rows,)


@app.cell
def _(H_ML, T_scale, fits, season_mean, src):
    ## k from yr^-1 per % (non-dimensional warming rate) to W m^-2 per %: undo
    ## flux_to_tendency(F, H) / T_scale
    K_TO_WM2 = T_scale / src.data.flux_to_tendency(1.0, H=H_ML)

    ## Jun-Dec maps, dims (year, latitude, longitude): alpha_cloud and the
    ## residual's alpha_2 per model
    maps = dict()
    maps["alpha1"] = season_mean(fits["alpha_cloud_map"], "T1")
    maps["alpha2"] = season_mean(fits["alpha_cloud_map"], "T2")
    for _m in fits.model.values:
        ## the residual's asymmetry
        _resid = fits["alpha_map"].sel(model=_m, part="resid")
        maps[f"resid_alpha2_{_m}"] = season_mean(_resid, "T2")

        ## R^2 and each coefficient (W m^-2 per % or %^2)
        maps[f"r2_{_m}"] = season_mean(fits["r2_map"].sel(model=_m))
        for _p in fits.predictor.values:
            _k = fits["k_map"].sel(model=_m, predictor=_p)
            maps[f"k_{_m}_{_p}"] = K_TO_WM2 * season_mean(_k)

    ## the largest VIF of L, M, H at each point (NaN where low cloud is
    ## constant: surface above 700 hPa)
    maps["vif_max"] = season_mean(fits["vif_map"].max("vif_predictor"))
    return (maps,)


@app.cell
def _(maps, np, plot_map_rows):
    ## local alpha_cloud: linear and quadratic coefficients
    plot_map_rows(
        [
            dict(
                label=r"$\alpha_1$ (yr$^{-1}$)",
                data=maps["alpha1"],
                levels=np.linspace(-2.2, 2.2, 12),
                change_levels=np.linspace(-0.55, 0.55, 12),
                cmap="cmo.balance",
            ),
            dict(
                label=r"$\alpha_2$ (K$^{-1}$ yr$^{-1}$)",
                data=maps["alpha2"],
                levels=np.linspace(-0.33, 0.33, 12),
                change_levels=np.linspace(-0.11, 0.11, 12),
                cmap="cmo.balance",
            ),
        ],
        "alpha_cloud_local_maps_alpha",
    )
    return


@app.cell
def _(maps, np, plot_map_rows):
    ## linear models: k of each cloud level (L M H), and of Mid* and high
    ## cloud with Mid*
    _rows = []
    for _key, _label in [
        ("k_lin_lmh_L", r"$k_L$ (L M H)"),
        ("k_lin_lmh_M", r"$k_M$ (L M H)"),
        ("k_lin_lmh_H", r"$k_H$ (L M H)"),
        ("k_lin_mid_Mstar", r"$k_{Mid*}$ (L Mid* H)"),
        ("k_lin_mid_H", r"$k_H$ (L Mid* H)"),
    ]:
        _rows.append(
            dict(
                label=_label,
                data=maps[_key],
                levels=np.linspace(-2.2, 2.2, 12),
                change_levels=np.linspace(-0.33, 0.33, 12),
                cmap="cmo.balance",
            )
        )
    plot_map_rows(_rows, "alpha_cloud_local_maps_k")
    return


@app.cell
def _(maps, np, plot_map_rows):
    ## quadratic model: linear and curvature coefficients
    _rows = []
    for _key, _label, _lev, _chg in [
        ("k_quad_L", r"$k_L$", 5.5, 0.55),
        ("k_quad_L2", r"$k_{LL}$", 0.11, 0.022),
        ("k_quad_H", r"$k_H$", 2.2, 0.22),
        ("k_quad_H2", r"$k_{HH}$", 0.022, 0.0033),
        ("k_quad_LH", r"$k_{LH}$", 0.055, 0.011),
    ]:
        _rows.append(
            dict(
                label=_label,
                data=maps[_key],
                levels=np.linspace(-_lev, _lev, 12),
                change_levels=np.linspace(-_chg, _chg, 12),
                cmap="cmo.balance",
            )
        )
    plot_map_rows(_rows, "alpha_cloud_local_maps_quad")
    return


@app.cell
def _(maps, np, plot_map_rows):
    ## fraction of Q* explained, the largest VIF, and the residual's asymmetry
    plot_map_rows(
        [
            dict(
                label=r"$R^2$ (quadratic)",
                data=maps["r2_quad"],
                levels=np.linspace(0.5, 1, 11),
                change_levels=np.linspace(-0.11, 0.11, 12),
                cmap="cmo.amp",
            ),
            dict(
                label=r"$R^2$ (linear)",
                data=maps["r2_lin_lmh"],
                levels=np.linspace(0.5, 1, 11),
                change_levels=np.linspace(-0.11, 0.11, 12),
                cmap="cmo.amp",
            ),
            dict(
                label="largest VIF (L M H)",
                data=maps["vif_max"],
                levels=np.linspace(1, 5, 9),
                change_levels=np.linspace(-0.55, 0.55, 12),
                cmap="cmo.amp",
            ),
            dict(
                label="residual $\\alpha_2$ (quadratic)\n(K$^{-1}$ yr$^{-1}$)",
                data=maps["resid_alpha2_quad"],
                levels=np.linspace(-0.11, 0.11, 12),
                change_levels=np.linspace(-0.055, 0.055, 12),
                cmap="cmo.balance",
            ),
            dict(
                label="residual $\\alpha_2$ (linear)\n(K$^{-1}$ yr$^{-1}$)",
                data=maps["resid_alpha2_lin_lmh"],
                levels=np.linspace(-0.11, 0.11, 12),
                change_levels=np.linspace(-0.055, 0.055, 12),
                cmap="cmo.balance",
            ),
        ],
        "alpha_cloud_local_maps_r2",
    )
    return


if __name__ == "__main__":
    app.run()
