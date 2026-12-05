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
    # $\alpha_\text{cloud}$ with a convective cloud mode (CESM2)

    Issue #3 (cloud feedback analysis). `alpha_cloud_local.py` splits the cloud
    shortwave feedback $\alpha_\text{cloud}$ with a quadratic model in low and
    high cloud (no mid cloud). Here high cloud is replaced by $C$, the part of
    mid and high cloud that varies together (deep convection fills both
    layers; `convection_proxy.py`), with or without $D$, the rest of high cloud
    (high cloud without mid cloud beneath, e.g. cirrus), or by mid cloud, which
    tracks precipitation best. Questions: does convective cloud shade more per
    unit after 2010 ($k$ grows), or is there more of it over Niño 3 (the
    response to $T$ grows)? And does high cloud's $k$ growth disappear once
    cirrus is separated?

    - **Fields**: at each grid point, the anomalies (ensemble mean removed) of
      low, mid and high cloud $L$, $M$, $H$ (%; `CLDLOW`, `CLDMED`, `CLDHGH`)
      and of $Q^*$ = `fsns` $-$ `fsnsc` (the shortwave the clouds add, positive
      into the ocean) as the warming rate of a 50 m mixed layer divided by
      $T_\text{scale}$ (yr$^{-1}$, as $\alpha$'s fits use); from
      `src.data.load_window_field`. Windows 1870 (1850-1889), 2010 (1990-2029)
      and 2080 (2060-2099); each field centered on its window's mean for each
      calendar month at each point; June-December only.
    - **Convective mode**: $C = (M/\sigma_M + H/\sigma_H)/\sqrt{2}$ and $D =
      (H/\sigma_H - M/\sigma_M)/\sqrt{2}$ (`src.stats.get_common_mode`; units of
      standard deviation), with $\sigma$ over the June-December samples of all
      three windows (fixed weights, so $C$ means the same in every window), at
      each point (local fits) or of the Niño 3 averages (Niño 3 fits), as in
      `convection_proxy.py`.
    - **Models** of $-Q^*$, least squares without intercept in each window and
      calendar month (100 members × 40 years); squares and products centered
      again. Each model has the same slots: $L$, $L^2$; an upper cloud $U$,
      $U^2$; their product $LU$; an extra linear term $E$:
        - **quad L, H**: $U = H$, no $E$ (`alpha_cloud_local.py`'s working model);
        - **quad L, C**: $U = C$, no $E$;
        - **quad L, C + D**: $U = C$, $E = D$;
        - **quad L, M + H**: $U = M$, $E = H$;
        - **linear L, M, H**: $L$, $U = H$, $E = M$, no squares or product.
    - **Variants**: **Niño 3** (fitted on the Niño 3 averages); **Niño 3, k at
      1870** (the same predictors, with each month's 1870 coefficients: the
      parts then change only through the clouds, and the residual takes the
      rest); **local** (fitted at each point, parts averaged over Niño 3).
    - **Parts** of $Q^*$: low ($L$, $L^2$), upper ($U$, $U^2$), overlap ($LU$),
      extra ($E$), residual; each Niño 3-averaged part fitted on $T$ like
      $\alpha_\text{cloud}$ (the cubic fit of `src.ro.fit_alpha`, minus the
      coefficients: $\alpha > 0$ damps $T$). The parts add up to
      $\alpha_\text{cloud}$ in every variant.
    - **Units**: $\alpha_1$ in yr$^{-1}$, $\alpha_2$ in K$^{-1}$ yr$^{-1}$; $k$ in
      W m$^{-2}$ per % of cloud or per standard deviation of $C$, $D$ (positive:
      shortwave blocked); June-December means of the monthly values.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc`,
    `consolidated/cldfrac_anom.nc`, `consolidated/flux_anom_with_clearsky.nc`.
    The fits are cached in `CACHE_FP/cloud_feedback/alpha_cloud_convective.nc`.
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

    ## registers cmocean's colormaps with matplotlib ("cmo.balance", "cmo.amp")
    import cmocean

    ## this project's modules: data loading, plotting
    import src.data
    import src.plot

    ## RO data and feedback fits, regressions
    import src.ro
    import src.stats

    ## older general utilities (Niño 3 average)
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
def _():
    ## mixed-layer depth (m) for converting Q* to a warming rate
    H_ML = 50

    ## center each window and calendar month on its mean, as alpha_cloud_local
    REMOVE_MEDIAN = False

    ## the fits are cached under CACHE_FP/cloud_feedback; set True to recompute
    ## them after changing REMOVE_MEDIAN, YEARS, SEASON or the models
    RECOMPUTE = False

    ## calendar months fitted and averaged: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows; the first is the reference for "k at 1870"
    YEARS = [1870, 2010, 2080]

    ## changes shown: (later window, earlier window)
    CHANGES = [(2010, 1870), (2080, 2010)]

    ## cloud fractions: low, mid, high
    CLOUD_VARS = ["cldlow", "cldmed", "cldhgh"]

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = (210, 270)
    NINO3_LATS = (-5, 5)

    ## the models' labels
    MODELS = dict(
        quad_LH="quad L, H",
        quad_LC="quad L, C",
        quad_LC_D="quad L, C + D",
        quad_LM_H="quad L, M + H",
        lin_LMH="linear L, M, H",
    )
    ## each model's upper cloud U and extra linear term E (None: none)
    UPPER = dict(quad_LH="H", quad_LC="C", quad_LC_D="C", quad_LM_H="M", lin_LMH="H")
    EXTRA = dict(quad_LH=None, quad_LC=None, quad_LC_D="D", quad_LM_H="H", lin_LMH="M")
    ## whether the model has the squares L^2, U^2 and the product LU
    QUADRATIC = dict(
        quad_LH=True, quad_LC=True, quad_LC_D=True, quad_LM_H=True, lin_LMH=False
    )

    ## variants (where k comes from)
    VARIANTS = dict(nino3="Niño 3", nino3_kfix="Niño 3, k at 1870", local="local")

    ## the parts of Q* and the predictor slots shared by all models (a model
    ## without one gets NaN)
    PARTS = dict(
        low="Low (L, L²)",
        upper="Upper (U, U²)",
        overlap="Overlap (LU)",
        extra="Extra (E)",
        resid="Residual",
    )
    PREDICTORS = ["L", "L2", "U", "U2", "LU", "E"]

    ## map changes are divided by the tropical warming between the windows (the
    ## forced 30°S-30°N mean SST, as cloud_response_maps.py)
    TROP_LAT = 30

    ## map extent: the whole domain of the consolidated data
    LON_RANGE = (101, 299)
    MAX_LAT = 29

    ## change maps' color range: this fraction (per K of tropical warming) of
    ## the row's window range, the same in every row, so rows compare
    CHANGE_FRAC = 0.2
    return (
        CHANGES,
        CHANGE_FRAC,
        CLOUD_VARS,
        EXTRA,
        H_ML,
        LON_RANGE,
        MAX_LAT,
        MODELS,
        NINO3_LATS,
        NINO3_LONS,
        PARTS,
        PREDICTORS,
        QUADRATIC,
        RECOMPUTE,
        REMOVE_MEDIAN,
        SEASON,
        TROP_LAT,
        UPPER,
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
def _(EXTRA, NINO3_LATS, NINO3_LONS, PREDICTORS, QUADRATIC, UPPER, src, xr):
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

    def get_predictors(clouds, model):
        """
        One model's predictors, each with the part of Q* it belongs to.

        Args:
            - clouds (dict): "L", "M", "H" (%) and "C", "D" (std), centered over
              the samples, dims (s, ...) (a grid, or none for Niño 3 averages)
            - model (str): a key of MODELS

        Returns:
            - predictors (dict): slot name (PREDICTORS) -> (xr.DataArray, part)
        """

        ## low cloud and the model's upper cloud
        L = clouds["L"]
        U = clouds[UPPER[model]]

        ## linear terms of low and upper cloud
        predictors = dict()
        predictors["L"] = (L, "low")
        predictors["U"] = (U, "upper")

        ## squares and the product, centered again (powers of centered
        ## anomalies have a nonzero mean)
        if QUADRATIC[model]:
            predictors["L2"] = (src.stats.center_samples(L**2), "low")
            predictors["U2"] = (src.stats.center_samples(U**2), "upper")
            predictors["LU"] = (src.stats.center_samples(L * U), "overlap")
        else:
            pass

        ## extra linear term, if the model has one
        if EXTRA[model] is None:
            pass
        else:
            predictors["E"] = (clouds[EXTRA[model]], "extra")

        ## in the order of PREDICTORS
        ordered = dict()
        for name in PREDICTORS:
            if name in predictors:
                ordered[name] = predictors[name]

        return ordered

    def parts_with_k(predictors, Q, k, part_names):
        """
        Split Q* into parts with given coefficients (e.g. another window's),
        instead of fitting them: each part is minus the sum of its predictors'
        k_j X_j, the residual is Q* minus the parts.

        Args:
            - predictors (dict): from get_predictors
            - Q (xr.DataArray): centered Q* (yr^-1), dims (s, ...)
            - k (xr.DataArray): coefficients, dims (..., predictor) (NaN for
              slots the model lacks)
            - part_names (list of str): every part label of the output, "resid"
              included

        Returns:
            - parts (xr.DataArray): dims (part, s, ...); they add up to Q
        """

        ## sum each part's terms -k_j X_j
        parts = dict()
        for name, (x, part) in predictors.items():
            term = -k.sel(predictor=name, drop=True) * x
            if part in parts:
                parts[part] = parts[part] + term
            else:
                parts[part] = term

        ## residual: Q* minus the parts
        recon = 0.0
        for part in parts:
            recon = recon + parts[part]
        parts["resid"] = Q - recon

        ## every label, NaN where the model has none
        stacked = []
        for part in part_names:
            if part in parts:
                stacked.append(parts[part])
            else:
                stacked.append(Q * float("nan"))

        ## stacked along a labelled part dim
        parts_da = xr.concat(stacked, dim="part")
        parts_da = parts_da.assign_coords(part=part_names)

        return parts_da

    return get_predictors, nino3_avg, parts_with_k


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fit each window and calendar month

    All three windows' June-December samples are loaded first (for the
    weights of $C$ and $D$, pooled over the windows), then fitted one window
    and month at a time, the 1870 window first (its Niño 3 $k$ is the
    reference for "k at 1870").
    """)
    return


@app.cell
def _(
    CLOUD_VARS,
    H_ML,
    MODELS,
    PARTS,
    PREDICTORS,
    RECOMPUTE,
    REMOVE_MEDIAN,
    SEASON,
    T_scale,
    VARIANTS,
    YEARS,
    data,
    get_predictors,
    nino3_avg,
    np,
    parts_with_k,
    src,
    xr,
):
    def load_window_samples(year):
        """
        One window's June-December samples: cloud fractions, Q* and T.

        Args:
            - year (int): window center (1870, 2010, 2080)

        Returns:
            - samples (xr.Dataset): "L", "M", "H" (%), "Q" (yr^-1), dims (month,
              s, latitude, longitude), float32, centered over s for each month;
              "T" (non-dimensional), dims (month, s); s = (time, member) as a
              plain index 0, 1, ...
        """

        ## anomaly fields of the window, dims (year, member, time, latitude,
        ## longitude)
        fields = src.data.load_window_field(CLOUD_VARS + ["fsns", "fsnsc"], year)
        fields = fields.load()

        ## cloud fractions (0-1) in %
        f = xr.Dataset()
        f["L"] = 100 * fields["cldlow"]
        f["M"] = 100 * fields["cldmed"]

        ## high cloud, in %
        f["H"] = 100 * fields["cldhgh"]

        ## Q*: all-sky minus clear-sky net shortwave, as a warming rate
        _swcre = fields["fsns"] - fields["fsnsc"]
        f["Q"] = src.data.flux_to_tendency(_swcre, H=H_ML) / T_scale

        ## the same window's T, dims (year, member, time)
        T = data["T_3"].sel(year=[year])

        ## one calendar month at a time
        month_list = []
        for month in SEASON:
            ## the month's samples, dims (s, ...), s = (time, member)
            T_m = src.stats.stack_month(T, month).isel(year=0)
            f_m = src.stats.stack_month(f, month).isel(year=0)

            ## T's and the fields' samples must be in the same order
            if not np.array_equal(T_m.s.values, f_m.s.values):
                raise ValueError("T and the fields' samples differ")

            ## plain sample index, so the months can be stacked (stack_month's
            ## scalar month label dropped too: month becomes a dim below)
            _s = np.arange(T_m.sizes["s"])
            _drop = ["s", "time", "member", "month"]
            ## drop the labels, then number the samples 0..n-1
            T_m = T_m.drop_vars(_drop, errors="ignore").assign_coords(s=_s)
            f_m = f_m.drop_vars(_drop, errors="ignore").assign_coords(s=_s)

            ## center on the window and month's mean (or median) at each point
            if REMOVE_MEDIAN:
                f_m = f_m - f_m.median("s")
            else:
                f_m = src.stats.center_samples(f_m)

            ## float32 (three windows fit in memory), with T
            f_m = f_m.astype("float32")
            f_m["T"] = T_m
            month_list.append(f_m)

        ## stack the months
        samples = xr.concat(month_list, dim=xr.DataArray(SEASON, dims="month"))

        return samples

    def fit_month(T_m, clouds, Q, clouds_n3, Q_n3, k_ref):
        """
        All models and variants for one window and calendar month.

        Args:
            - T_m (xr.DataArray): non-dimensional T, dims (s,)
            - clouds (dict): "L", "M", "H", "C", "D" at each point, dims (s,
              latitude, longitude), float64
            - Q (xr.DataArray): Q* (yr^-1), same dims
            - clouds_n3 (dict): the same from the Niño 3 averages (C, D with the
              Niño 3 weights), dims (s,)
            - Q_n3 (xr.DataArray): Niño 3 Q*, dims (s,)
            - k_ref (xr.DataArray or None): reference Niño 3 coefficients, dims
              (model, predictor); None uses this month's own (the first window)

        Returns:
            - out (xr.Dataset): Niño 3 results ("alpha_cloud_n3", "alpha_n3",
              "k_n3", "r2_n3") and maps of the local fits ("k_map", "r2_map",
              "resid_alpha_map"); see the dims of each
        """

        ## the cubic fit on T, as a matrix acting on the samples
        P = src.stats.get_cubic_pinv(T_m)

        ## alpha of the Niño 3 Q* (minus the coefficients)
        out = xr.Dataset()
        out["alpha_cloud_n3"] = -xr.dot(P, Q_n3, dim="s")

        ## results of each model, stacked along "model" afterwards
        res = dict()
        for name in ["alpha_n3", "k_n3", "r2_n3", "k_map", "r2_map", "resid_alpha_map"]:
            res[name] = []

        ## the variant dim, in VARIANTS' order
        _vdim = xr.DataArray(list(VARIANTS), dims="variant")

        ## loop over models
        for model in MODELS:

            ## local: fit at each point
            pred = get_predictors(clouds, model)
            parts, k, r2 = src.stats.split_parts(pred, Q, list(PARTS), PREDICTORS)

            ## local maps: k, R^2, alpha of the residual
            res["k_map"].append(k)
            res["r2_map"].append(r2)
            res["resid_alpha_map"].append(-xr.dot(P, parts.sel(part="resid"), dim="s"))

            ## Niño 3: fit on the averages
            pred_n3 = get_predictors(clouds_n3, model)
            parts_n3, k_n3, _ = src.stats.split_parts(
                pred_n3, Q_n3, list(PARTS), PREDICTORS
            )

            ## Niño 3 with the reference k (this month's own in the first window)
            if k_ref is None:
                k_fix = k_n3
            else:
                k_fix = k_ref.sel(model=model, drop=True)
            parts_fix = parts_with_k(pred_n3, Q_n3, k_fix, list(PARTS))

            ## each variant's Niño 3 parts and k, in VARIANTS' order
            v_parts = dict(nino3=parts_n3, nino3_kfix=parts_fix, local=nino3_avg(parts))
            v_k = dict(nino3=k_n3, nino3_kfix=k_fix, local=nino3_avg(k))

            ## alpha of the parts, R^2 of the Niño 3 average, k
            _alpha = []
            _r2 = []
            _k = []
            for variant in VARIANTS:
                ## minus the cubic fit's coefficients of each part
                _alpha.append(-xr.dot(P, v_parts[variant], dim="s"))

                ## 1 minus the residual's share of the sum of squares
                _resid = v_parts[variant].sel(part="resid")
                _r2.append(1 - (_resid**2).sum("s") / (Q_n3**2).sum("s"))
                _k.append(v_k[variant])

            ## stack the variants
            res["alpha_n3"].append(xr.concat(_alpha, dim=_vdim))
            res["r2_n3"].append(xr.concat(_r2, dim=_vdim))
            res["k_n3"].append(xr.concat(_k, dim=_vdim))

        ## stack the models
        _mdim = xr.DataArray(list(MODELS), dims="model")
        for name, values in res.items():
            out[name] = xr.concat(values, dim=_mdim)

        return out

    def _compute():
        """
        All windows: samples, the convective mode (weights pooled over the
        windows), then each window and month's fits.

        Returns:
            - fits (xr.Dataset): fit_month's output with dims (year, month), and
              the weights: "sigma_M", "sigma_H", "frac_C" (maps) and their
              Niño 3 values ("..._n3")
        """

        ## each window's samples, dims (year, month, s, ...)
        samples_list = []
        for year in YEARS:
            samples_list.append(load_window_samples(year))
        samples = xr.concat(samples_list, dim=xr.DataArray(YEARS, dims="year"))

        ## convective mode and remainder at each point, weights pooled over the
        ## windows, months and samples
        _dims = ["year", "month", "s"]
        C, D, stats = src.stats.get_common_mode(samples["M"], samples["H"], dims=_dims)

        ## Niño 3 averages, dims (year, month, s), and their own mode
        n3 = dict()
        for v in ["L", "M", "H", "Q"]:
            n3[v] = nino3_avg(samples[v]).astype("float64")
        n3["C"], n3["D"], stats_n3 = src.stats.get_common_mode(
            n3["M"], n3["H"], dims=_dims
        )

        ## fit each window and month, the reference window first
        k_ref = None
        fits_list = []
        for year in YEARS:
            month_list = []
            for i, month in enumerate(SEASON):
                ## this window and month
                sel = dict(year=year, month=month)

                ## local predictors as float64 (for the regression's sums)
                clouds = dict()
                for v in ["L", "M", "H"]:
                    clouds[v] = samples[v].sel(sel, drop=True).astype("float64")
                ## the convective mode and remainder, and Q*
                clouds["C"] = C.sel(sel, drop=True).astype("float64")
                clouds["D"] = D.sel(sel, drop=True).astype("float64")
                Q = samples["Q"].sel(sel, drop=True).astype("float64")

                ## Niño 3 predictors
                clouds_n3 = dict()
                for v in ["L", "M", "H", "C", "D"]:
                    clouds_n3[v] = n3[v].sel(sel, drop=True)
                Q_n3 = n3["Q"].sel(sel, drop=True)

                ## the reference k of this month (None in the first window)
                if k_ref is None:
                    k_ref_m = None
                else:
                    k_ref_m = k_ref.sel(month=month, drop=True)

                ## all models and variants
                T_m = samples["T"].sel(sel, drop=True)
                month_list.append(fit_month(T_m, clouds, Q, clouds_n3, Q_n3, k_ref_m))

            ## stack the months, label the window
            out = xr.concat(month_list, dim=xr.DataArray(SEASON, dims="month"))
            fits_list.append(out.expand_dims(year=[year]))

            ## after the first window: its Niño 3 k is the reference
            if k_ref is None:
                k_ref = out["k_n3"].sel(variant="nino3", drop=True)
            else:
                pass

        ## all windows
        fits = xr.concat(fits_list, dim="year")

        ## the weights of C and D, and C's share of the scaled variance
        for name in ["sigma_M", "sigma_H", "frac_C"]:
            fits[name] = stats[name]
            fits[name + "_n3"] = stats_n3[name]

        return fits

    ## read the cache, or compute and cache
    fits = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "alpha_cloud_convective.nc"),
        _compute,
        recompute=RECOMPUTE,
    )
    return (fits,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checks

    The parts add up to $\alpha_\text{cloud}$ in every model and variant; the
    Niño 3 $\alpha_\text{cloud}$, and the parts of the two models shared with
    `alpha_cloud_local.py` (quad L, H and linear L, M, H; Niño 3 and local
    variants), equal that script's (from its cache).
    """)
    return


@app.cell
def _(SEASON, YEARS, fits, src, xr):
    ## sum of the parts minus alpha_cloud, every model and variant
    _err = fits["alpha_n3"].sum("part") - fits["alpha_cloud_n3"]
    print("max |sum of parts - alpha_cloud|:", float(abs(_err).max()))

    ## alpha_cloud_local.py's fits (cached)
    _fp = src.data.get_cache_fp("cloud_feedback", "alpha_cloud_local.nc")
    _local = xr.open_dataset(_fp).sel(year=YEARS, month=SEASON)

    ## Niño 3 alpha_cloud
    _d = fits["alpha_cloud_n3"] - _local["alpha_cloud_n3"]
    print("max |alpha_cloud - alpha_cloud_local's|:", float(abs(_d).max()))

    ## the shared models: (this script's model and part, the other's)
    _pairs = [
        (("quad_LH", "low"), ("quad", "low")),
        (("quad_LH", "upper"), ("quad", "high")),
        (("quad_LH", "overlap"), ("quad", "overlap")),
        (("lin_LMH", "low"), ("lin_lmh", "low")),
        (("lin_LMH", "upper"), ("lin_lmh", "high")),
        (("lin_LMH", "extra"), ("lin_lmh", "mid")),
    ]

    ## largest difference over the pairs, Niño 3 and local variants
    _max = 0.0
    for (_m, _p), (_m2, _p2) in _pairs:
        for _v in ["nino3", "local"]:
            _a = fits["alpha_n3"].sel(model=_m, part=_p, variant=_v)
            _b = _local["alpha_n3"].sel(model=_m2, part=_p2, variant=_v)
            _max = max(_max, float(abs(_a - _b).max()))
    print("max |parts - alpha_cloud_local's parts| (shared models):", _max)

    ## Niño 3 weights of C, D and C's share of the scaled variance
    print(
        "Niño 3: sigma_M = {:.2f} %, sigma_H = {:.2f} %, frac_C = {:.2f}".format(
            float(fits["sigma_M_n3"]),
            float(fits["sigma_H_n3"]),
            float(fits["frac_C_n3"]),
        )
    )
    return


@app.cell
def _(EXTRA, H_ML, MODELS, SEASON, T_scale, UPPER, VARIANTS, YEARS, fits, src):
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

    def predictor_label(model, slot):
        """
        Name of a predictor slot in one model (e.g. "U2" is "C²" in quad L, C).

        Args:
            - model (str): a key of MODELS
            - slot (str): one of PREDICTORS

        Returns:
            - label (str): e.g. "L", "L²", "C", "C²", "LC", "D"
        """

        ## upper cloud and extra term of the model
        U = UPPER[model]
        E = EXTRA[model]

        ## the slot's name
        names = dict(L="L", L2="L²", U=U, U2=U + "²", LU="L" + U, E=E)
        label = names[slot]

        return label

    ## k from yr^-1 per unit (non-dimensional warming rate) to W m^-2 per unit:
    ## undo flux_to_tendency(F, H) / T_scale
    K_TO_WM2 = T_scale / src.data.flux_to_tendency(1.0, H=H_ML)

    ## summary: Jun-Dec k (Niño 3 and local variants) and R^2 per model
    for _model in MODELS:
        print(MODELS[_model])
        for _variant in ["nino3", "local"]:
            ## R^2 of the Niño 3 average
            _sel = dict(model=_model, variant=_variant)
            _r2 = season_mean(fits["r2_n3"].sel(_sel)).sel(year=YEARS)
            print("   ", VARIANTS[_variant], "R2:", _r2.values.round(3))

            ## each slot the model has, in W m^-2 per unit
            _k = K_TO_WM2 * season_mean(fits["k_n3"].sel(_sel))
            for _slot in _k.predictor.values:
                _ks = _k.sel(predictor=_slot, year=YEARS)
                if bool(_ks.notnull().all()):
                    print(
                        "       k", predictor_label(_model, _slot), _ks.values.round(3)
                    )
    return K_TO_WM2, predictor_label, season_mean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Coefficients over time

    Change of each June-December $k$ since 1870, in % of its 1870 value (so
    models whose upper cloud has different units can share a panel). Panels:
    the predictor slots ($U$ is each model's upper cloud: $H$, $C$ or $M$; $E$
    its extra term: $D$, $H$ or $M$). Solid: Niño 3 variant; dashed: local
    (Niño 3 mean of the local $k$).
    """)
    return


@app.cell
def _(MODELS, PREDICTORS, YEARS, fits, plt, season_mean, src):
    ## slot titles
    _titles = dict(
        L="L",
        L2="L²",
        U="U (upper: H, C or M)",
        U2="U²",
        LU="LU",
        E="E (extra: D, H or M)",
    )

    ## one panel per slot
    _fig, _axs = plt.subplots(
        2, 3, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained"
    )
    _axs = _axs.ravel()
    for _j, _slot in enumerate(PREDICTORS):
        _ax = _axs[_j]
        for _i, _model in enumerate(MODELS):
            for _variant, _ls in [("nino3", "-"), ("local", "--")]:
                ## Jun-Dec k, dims (year,)
                _sel = dict(model=_model, variant=_variant, predictor=_slot)
                _k = season_mean(fits["k_n3"].sel(_sel)).sel(year=YEARS)

                ## relative change since the first window (%), if the model
                ## has the slot
                if bool(_k.notnull().all()):
                    _rel = 100 * (_k / _k.isel(year=0) - 1)
                    _label = MODELS[_model] if _variant == "nino3" else None
                    _ax.plot(YEARS, _rel, ls=_ls, marker=".", c=f"C{_i}", label=_label)

        ## zero line, title, axes
        _ax.axhline(0, c="k", lw=0.5)
        _ax.set_title(_titles[_slot], fontsize=10)
        _ax.set_xticks(YEARS)

    ## labels and legend
    _axs[0].set_ylabel("change of k since 1870 (%)")
    _axs[3].set_ylabel("change of k since 1870 (%)")
    _axs[0].legend(fontsize=7)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_convective_k", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Each part's change over Niño 3

    Rows: for each model, the change of the June-December $\alpha_1$
    (yr$^{-1}$) and $\alpha_2$ (K$^{-1}$ yr$^{-1}$) from 1870 to 2010 and from
    2010 to 2080. Columns: $\alpha_\text{cloud}$, then each part. Bars: Niño 3
    fit, Niño 3 with each month's 1870 $k$ (change from the clouds alone; the
    residual takes the rest), local fit.
    """)
    return


@app.cell
def _(
    CHANGES,
    EXTRA,
    MODELS,
    PARTS,
    UPPER,
    VARIANTS,
    fits,
    np,
    plt,
    season_mean,
    src,
):
    ## columns: alpha_cloud, then the parts
    _titles = dict(total=r"$\alpha_\text{cloud}$", **PARTS)

    ## coefficient labels
    _coefs = dict(T1=r"$\Delta\alpha_1$", T2=r"$\Delta\alpha_2$")

    ## bar positions: one group per change, one bar per variant
    _x = np.arange(len(CHANGES))
    _width = 0.8 / len(VARIANTS)

    ## one row per model and coefficient, one column per part
    _fig, _axs = plt.subplots(
        2 * len(MODELS),
        len(_titles),
        figsize=(11, 13),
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

                ## a part: one bar per variant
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

                ## zero line, change labels on the bottom row only
                _ax.axhline(0, c="k", lw=0.6)
                _ax.set_xticks(_x)
                if _row == 2 * len(MODELS) - 1:
                    _ax.set_xticklabels(
                        [f"{_e}→{_l}" for _l, _e in CHANGES], fontsize=8
                    )
                else:
                    _ax.set_xticklabels([])

                ## blank the panel of a part this model doesn't have (cleared
                ## and axis off, so the top row can keep its column title)
                if bool(_a.isnull().all()):
                    _ax.cla()
                    _ax.axis("off")

                ## column titles on the top row
                if _row == 0:
                    _ax.set_title(_titles[_p], fontsize=10)

            ## row label: model, its U and E, and the coefficient
            _ue = f"U = {UPPER[_model]}, E = {EXTRA[_model]}"
            _axs[_row, 0].set_ylabel(
                MODELS[_model] + "\n" + _ue + "\n" + _coefs[_param], fontsize=8
            )

    ## legend (variants) in the residual panel of the first row
    _axs[0, -1].legend(fontsize=7)

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_convective_parts", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fraction of $Q^*$ explained over Niño 3

    June-December mean $R^2$ of the Niño 3 average: 1 minus the Niño 3
    residual's sum of squares over that of the Niño 3 $Q^*$. Bars: windows;
    colors: Niño 3 and local variants.
    """)
    return


@app.cell
def _(MODELS, VARIANTS, YEARS, fits, np, plt, season_mean, src):
    ## bar positions: one group per model, one bar per window and variant
    _x = np.arange(len(MODELS))
    _variants = ["nino3", "local"]
    _width = 0.8 / (len(YEARS) * len(_variants))

    ## one panel
    _fig, _ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    for _v, _variant in enumerate(_variants):
        for _y, _year in enumerate(YEARS):
            ## R^2 of each model in this window and variant
            _r2 = []
            for _model in MODELS:
                _sel = dict(model=_model, variant=_variant, year=_year)
                _r2.append(float(season_mean(fits["r2_n3"].sel(_sel))))

            ## bars, offset by variant and window (lighter: later windows)
            _off = (
                _v * len(YEARS) + _y - (len(YEARS) * len(_variants) - 1) / 2
            ) * _width
            _ax.bar(
                _x + _off,
                _r2,
                width=_width,
                color=f"C{_v}",
                alpha=1 - 0.25 * _y,
                label=f"{VARIANTS[_variant]}, {_year}",
            )

    ## model names on the x axis
    _ax.set_xticks(_x)
    _ax.set_xticklabels(list(MODELS.values()), fontsize=8)

    ## y range and label, legend
    _ax.set_ylim(0.5, 1)
    _ax.set_ylabel(r"$R^2$ (Niño 3), Jun-Dec")
    _ax.legend(fontsize=7, ncol=2, loc="lower right")

    ## save
    src.plot.save_fig(
        _fig, "alpha_cloud_convective_r2", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps of the local fits

    Columns: the 1870, 2010 and 2080 windows, then the changes divided by the
    tropical warming between the windows. June-December means. $k$ in W m$^{-2}$
    per % (or per standard deviation for $C$, $D$; squares and products: per
    unit squared); residual $\alpha_2$ in K$^{-1}$ yr$^{-1}$.
    The change maps' color range is `CHANGE_FRAC` (per K) times the windows'
    outer level, so it is the same fraction of the windows' range in every row.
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
    CHANGE_FRAC,
    LON_RANGE,
    MAX_LAT,
    NINO3_LATS,
    NINO3_LONS,
    WARMING,
    YEARS,
    np,
    src,
):
    def plot_map_rows(rows, name, row_height=0.85):
        """
        This script's map grid: src.plot.plot_map_rows with its windows,
        changes, tropical warming, Niño 3 box and map extent.

        Args:
            - rows (list of dict): one per row (see src.plot.plot_map_rows)
            - name (str): figure file name
            - row_height (float): height of one row (inches)

        Returns:
            - fig (matplotlib Figure): the figure
        """

        ## the shared map grid, with this script's settings
        fig = src.plot.plot_map_rows(
            rows,
            name,
            YEARS,
            CHANGES,
            WARMING,
            box_lons=NINO3_LONS,
            box_lats=NINO3_LATS,
            max_lat=MAX_LAT,
            lon_range=LON_RANGE,
            row_height=row_height,
        )

        return fig

    def auto_levels(x, q=0.98):
        """
        Diverging contour levels from a field's spread: 11 bins (zero white)
        over plus or minus the q-quantile of |x|, rounded to the nearest
        "nice" number: 1, 1.5, 2, 2.5, 3, 4, ..., 10 times a power of 10
        (e.g. 0.77 -> 0.8, 8.8 -> 9, 15 -> 15).

        Args:
            - x (xr.DataArray): field (any dims)
            - q (float): quantile of |x| for the outer level

        Returns:
            - levels (np.ndarray): 12 levels, symmetric about zero
        """

        ## outer level from the field's spread
        a = float(np.nanquantile(np.abs(x.values), q))

        ## its power of 10 and mantissa (1 <= m < 10)
        p = 10 ** np.floor(np.log10(a))
        m = a / p

        ## nearest nice mantissa (3 significant digits, for clean labels)
        nice = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10])
        a = float(f"{nice[np.argmin(np.abs(nice - m))] * p:.3g}")

        ## 11 bins
        levels = np.linspace(-a, a, 12)

        return levels

    def map_row(label, x, levels, cmap="cmo.balance"):
        """
        One row of the map grid. The change maps' range is CHANGE_FRAC (per K)
        times the windows' outer level, so it is the same fraction of the
        windows' range in every row; colorbars labelled at their ends only.

        Args:
            - label (str): row label
            - x (xr.DataArray): map, dims (year, latitude, longitude)
            - levels (np.ndarray): the windows' contour levels
            - cmap (str): the windows' colormap

        Returns:
            - row (dict): for plot_map_rows
        """

        ## change range: a fixed fraction of the windows' outer level (3
        ## significant digits, so the tick labels are clean)
        a = max(abs(levels[0]), abs(levels[-1]))
        c = float(f"{CHANGE_FRAC * a:.3g}")

        ## the row, with ticks at the colorbar ends
        row = dict(
            label=label,
            data=x,
            levels=levels,
            change_levels=np.linspace(-c, c, 12),
            cmap=cmap,
            ticks=[levels[0], levels[-1]],
            change_ticks=[-c, c],
        )

        return row

    return auto_levels, map_row, plot_map_rows


@app.cell
def _(K_TO_WM2, MODELS, fits, np, season_mean):
    ## Jun-Dec maps, dims (year, latitude, longitude): k (W m^-2 per unit), R^2
    ## and the residual's alpha_2, per model
    maps = dict()
    for _m in MODELS:
        maps[f"r2_{_m}"] = season_mean(fits["r2_map"].sel(model=_m))
        maps[f"resid_alpha2_{_m}"] = season_mean(
            fits["resid_alpha_map"].sel(model=_m), "T2"
        )

        ## each slot's coefficient
        for _p in fits.predictor.values:
            _k = K_TO_WM2 * season_mean(fits["k_map"].sel(model=_m, predictor=_p))

            ## mask ill-conditioned points (|k| > 1e3: two Atacama land points,
            ## L nearly constant, in the C models' L, L^2 and LC slots)
            maps[f"k_{_m}_{_p}"] = _k.where(np.abs(_k) < 1e3)
    return (maps,)


@app.cell
def _(auto_levels, map_row, maps, plot_map_rows, predictor_label):
    def k_rows(model, slots):
        """
        Map rows of one model's coefficients, with levels from their spread.

        Args:
            - model (str): a key of MODELS
            - slots (list of str): predictor slots to show

        Returns:
            - rows (list of dict): for plot_map_rows
        """

        ## one row per slot
        rows = []
        for slot in slots:
            x = maps[f"k_{model}_{slot}"]
            label = "$k$ " + predictor_label(model, slot)
            ## wide range (99.5th percentile of |k|), so few points saturate
            rows.append(map_row(label, x, auto_levels(x, q=0.995)))

        return rows

    ## quad L, C + D: k of L, C, C², LC, D
    plot_map_rows(
        k_rows("quad_LC_D", ["L", "U", "U2", "LU", "E"]),
        "alpha_cloud_convective_maps_k_LCD",
    )

    ## quad L, M + H: k of L, M, M², LM, H
    plot_map_rows(
        k_rows("quad_LM_H", ["L", "U", "U2", "LU", "E"]),
        "alpha_cloud_convective_maps_k_LMH",
    )
    return


@app.cell
def _(MODELS, auto_levels, map_row, maps, np, plot_map_rows):
    ## R^2 and residual alpha_2 of the three quadratic models of interest
    _models = ["quad_LH", "quad_LC_D", "quad_LM_H"]
    _rows = []
    for _m in _models:
        _label = r"$R^2$" + "\n" + MODELS[_m]
        _rows.append(
            map_row(_label, maps[f"r2_{_m}"], np.linspace(0, 1, 11), "cmo.amp")
        )

    ## residual alpha_2: shared levels from the reference model (quad L, H),
    ## so the three rows compare directly
    _levels = auto_levels(maps["resid_alpha2_quad_LH"])

    ## one row per model
    for _m in _models:
        _label = "resid. " + r"$\alpha_2$" + "\n" + MODELS[_m]
        _rows.append(map_row(_label, maps[f"resid_alpha2_{_m}"], _levels))

    ## the map grid
    plot_map_rows(_rows, "alpha_cloud_convective_maps_r2")
    return


if __name__ == "__main__":
    app.run()
