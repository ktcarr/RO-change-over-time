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
    # Which cloud level tracks precipitation? Mid, high, or their common mode (CESM2)

    Issue #3 (cloud feedback analysis). The mid- and high-cloud parts of
    $\alpha_\text{cloud}$ change after 2010, and the hypothesis is that deep
    convection moves east into Niño 3. Deep convective cloud fills both the mid
    and the high layer, so the part of mid and high cloud that varies together
    may follow convection better than either level alone: it should leave out
    high cloud without mid cloud beneath (e.g. cirrus) and mid cloud without high
    cloud above (e.g. congestus, altostratus). Precipitation is used here as the
    measure of deep convection.

    - **Fields**: anomalies (ensemble mean removed) of precipitation $P$
      (mm day$^{-1}$; CESM's `pr` times seconds per day) and of low, mid and
      high cloud $L$, $M$, $H$ (%; CAM's `CLDLOW`, `CLDMED`, `CLDHGH`), at each
      grid point (`src.data.load_window_field`) and averaged over Niño 3
      (`src.data.load_region_avg`).
    - **Windows**: the RO windows (40 years, every 10 years; maps: 1870, 2010,
      2080). Each field is centered on its window's mean for each calendar month
      (over members and years), as $T$ (the Niño 3 SST anomaly,
      `src.ro.load_ro_data`). June-December samples are pooled (100 members ×
      40 years × 7 months = 28,000 per window).
    - **Common mode** $C$ and remainder $D$ (`src.stats.get_common_mode`): with
      $\sigma_M$, $\sigma_H$ the standard deviations of $M$ and $H$ pooled over
      the windows (so the weights don't change over time),
      $C = (M/\sigma_M + H/\sigma_H)/\sqrt{2}$ and
      $D = (H/\sigma_H - M/\sigma_M)/\sqrt{2}$, both in units of standard
      deviation. $C$ and $D$ are the principal components of the correlation of
      $M$ and $H$; $C$ explains a fraction $(1 + r)/2$ of their scaled variance,
      $r$ the correlation of $M$ and $H$. Maps: weights at each point, pooled
      over the three map windows; Niño 3: weights from the Niño 3 averages,
      pooled over all windows.
    - **Measures** of how well each cloud variable tracks $P$:
        - the correlation of $P$ with $L$, $M$, $H$, $C$ and $D$ over the
          samples of each window (Niño 3 over time; maps);
        - the pattern correlation over the map domain (cos-latitude weights) of
          $P$'s response to $T$ with each cloud variable's response, for the
          linear and the quadratic coefficient $\beta_1$, $\beta_2$ of a cubic fit
          on $T$ (without intercept, as `src.ro.fit_alpha`; in units per K, per
          K$^2$), at each point.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/anom.nc` (`pr`), `consolidated/cldfrac_anom.nc`. The maps are
    cached in `CACHE_FP/cloud_feedback/convection_proxy.nc`.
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

    ## plotting, plotting style
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## registers cmocean's colormaps with matplotlib ("cmo.balance", "cmo.amp")
    import cmocean

    ## this project's modules: constants, data loading, plotting
    import src.constants
    import src.data
    import src.plot

    ## RO data and windows, regressions and the common mode
    import src.ro
    import src.stats

    ## older general utilities (windowing, spatial averages)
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
    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## the maps are cached under CACHE_FP/cloud_feedback; set True to recompute
    ## them after changing REMOVE_MEDIAN, SEASON or YEARS (the plots don't need it)
    RECOMPUTE = False

    ## calendar months pooled: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows of the maps and the scatter plots
    YEARS = [1870, 2010, 2080]

    ## changes shown on the maps: (later window, earlier window)
    CHANGES = [(2010, 1870), (2080, 2010)]

    ## cloud fractions: low, mid, high
    CLOUD_VARS = ["cldlow", "cldmed", "cldhgh"]

    ## cloud variables compared with precipitation: names and colors (low to
    ## high cloud dark to light, from cmocean's dense_r, as cloud_climatology.py;
    ## C black, D gray)
    _level_colors = src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85)
    PROXIES = dict(
        L=("Low", _level_colors[0]),
        M=("Mid", _level_colors[1]),
        H=("High", _level_colors[2]),
        C=("C (common mode of mid and high)", "k"),
        D=("D (remainder)", "0.6"),
    )

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = (210, 270)
    NINO3_LATS = (-5, 5)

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
        LON_RANGE,
        MAX_LAT,
        NINO3_LATS,
        NINO3_LONS,
        PROXIES,
        RECOMPUTE,
        REMOVE_MEDIAN,
        SEASON,
        TROP_LAT,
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
    ## Helpers
    """)
    return


@app.cell
def _(NINO3_LATS, NINO3_LONS, np, src, xr):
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

    def get_cubic_predictors(T):
        """
        Predictors of the cubic fit on T, as src.ro.fit_alpha: T, T^2, T^3
        (powers not re-centered; the fit has no intercept).

        Args:
            - T (xr.DataArray): T in K, dims (s,)

        Returns:
            - X (xr.DataArray): dims (s, predictor), predictor as src.ro.R_PARAMS
        """

        ## the three powers along a new predictor dim
        powers = []
        for i in range(1, 4):
            powers.append(T**i)

        ## labelled T1, T2, T3, samples first
        X = xr.concat(powers, dim=xr.DataArray(src.ro.R_PARAMS, dims="predictor"))
        X = X.transpose("s", "predictor")

        return X

    def pattern_corr(a, b):
        """
        Centered pattern correlation of two maps over their common valid points,
        with cos-latitude weights.

        Args:
            - a (xr.DataArray): map, dims (latitude, longitude)
            - b (xr.DataArray): map, same dims

        Returns:
            - r (float): pattern correlation
        """

        ## points where both maps are defined, and their cos-latitude weights
        valid = np.isfinite(a) & np.isfinite(b)
        w = np.cos(np.deg2rad(a.latitude)) * valid

        ## remove each map's weighted mean
        a_c = (a - (a * w).sum() / w.sum()).where(valid, 0)
        b_c = (b - (b * w).sum() / w.sum()).where(valid, 0)

        ## weighted covariance over the product of the weighted standard deviations
        cov = (w * a_c * b_c).sum()
        r = float(cov / np.sqrt((w * a_c**2).sum() * (w * b_c**2).sum()))

        return r

    return get_cubic_predictors, nino3_avg, pattern_corr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps: correlations and responses to $T$ at each point

    One window's fields at a time (four variables), June-December samples kept
    (float32), then the common mode with weights pooled over the three windows.
    """)
    return


@app.cell
def _(
    CLOUD_VARS,
    RECOMPUTE,
    REMOVE_MEDIAN,
    SEASON,
    T_scale,
    YEARS,
    data,
    get_cubic_predictors,
    nino3_avg,
    np,
    src,
    xr,
):
    def load_window_samples(year):
        """
        One window's June-December samples of P, L, M, H at each point and of T,
        each centered on its mean (or median) for each calendar month.

        Args:
            - year (int): window center (1870, 2010, 2080, ...)

        Returns:
            - samples (xr.Dataset): "P" (mm day^-1), "L", "M", "H" (%), dims (s,
              latitude, longitude), float32; "T" (K), dims (s,); s numbers the
              samples (month, then time and member)
        """

        ## anomaly fields of the window, dims (year, member, time, latitude,
        ## longitude)
        fields = src.data.load_window_field(["pr"] + CLOUD_VARS, year).load()

        ## precipitation in mm day^-1 (kg m^-2 s^-1 = mm s^-1), cloud in %
        _fields = xr.Dataset()
        _fields["P"] = fields["pr"] * src.constants.SEC_PER_DAY

        ## cloud fractions (0-1) in %
        _fields["L"] = 100 * fields["cldlow"]
        _fields["M"] = 100 * fields["cldmed"]
        _fields["H"] = 100 * fields["cldhgh"]

        ## the same window's T, in K, dims (year, member, time)
        T = data["T_3"].sel(year=[year]) * T_scale

        ## one calendar month at a time
        month_list = []
        for month in SEASON:

            ## the month's samples, dims (s, ...), s = (time, member)
            T_m = src.stats.stack_month(T, month).isel(year=0)
            f_m = src.stats.stack_month(_fields, month).isel(year=0)

            ## T's and the fields' samples must be in the same order
            if not np.array_equal(T_m.s.values, f_m.s.values):
                raise ValueError("T and the fields' samples differ")

            ## drop the (time, member) index, so the months can be concatenated
            T_m = T_m.drop_vars(["s", "time", "member"])
            f_m = f_m.drop_vars(["s", "time", "member"])

            ## center on the window and month's mean (or median) at each point
            if REMOVE_MEDIAN:
                f_m = f_m - f_m.median("s")
            else:
                f_m = f_m - f_m.mean("s")

            ## keep the fields as float32 (three windows of four fields fit in
            ## memory), with T
            f_m = f_m.astype("float32")
            f_m["T"] = T_m
            month_list.append(f_m)

        ## all months along s, numbered 0, 1, ...
        samples = xr.concat(month_list, dim="s")
        samples = samples.assign_coords(s=np.arange(samples.sizes["s"]))

        return samples

    def fit_window(s):
        """
        Correlations with P and responses to T of one window's samples.

        Args:
            - s (xr.Dataset): one window's samples, with "P", "L", "M", "H", "C",
              "D" (dims (s, latitude, longitude)) and "T" (dims (s,))

        Returns:
            - out (xr.Dataset): "corr" (dims (proxy, latitude, longitude)),
              "corr_MH" (latitude, longitude), "beta" (var, param, latitude,
              longitude; per K^n), "corr_PH_n3" (correlation of the Niño 3
              averages of P and H, a scalar)
        """

        ## correlation of P with each cloud variable over the samples
        corr = []
        for v in ["L", "M", "H", "C", "D"]:
            corr.append(xr.corr(s["P"], s[v], dim="s"))

        ## stacked along a proxy dim
        out = xr.Dataset()
        out["corr"] = xr.concat(corr, dim=xr.DataArray(list("LMHCD"), dims="proxy"))

        ## correlation of mid and high cloud (where they covary)
        out["corr_MH"] = xr.corr(s["M"], s["H"], dim="s")

        ## cubic fit on T (K), coefficients per K^n; the predictors are the same
        ## at every point, so one pseudo-inverse, dims (param, s), serves all
        X = get_cubic_predictors(s["T"]).astype("float64")
        P_inv = xr.DataArray(
            np.linalg.pinv(X.values),
            dims=["param", "s"],
            coords=dict(param=X.predictor.values, s=X.s.values),
        )

        ## each variable's coefficients at each point (float64 for the sums)
        beta = []
        for v in ["P", "L", "M", "H", "C"]:
            beta.append(xr.dot(P_inv, s[v].astype("float64"), dim="s"))

        ## stacked along a var dim
        out["beta"] = xr.concat(beta, dim=xr.DataArray(list("PLMHC"), dims="var"))

        ## check: correlation of the Niño 3 averages of P and H
        out["corr_PH_n3"] = xr.corr(nino3_avg(s["P"]), nino3_avg(s["H"]), dim="s")

        return out

    def _compute():
        """
        All map windows: samples, the common mode (weights pooled over the
        windows), then each window's correlations and responses to T.

        Returns:
            - maps (xr.Dataset): fit_window's output with a year dim, and the
              common mode's "sigma_M", "sigma_H" (%) and "frac_C"
        """

        ## each window's samples, dims (year, s, ...)
        samples_list = []
        for year in YEARS:
            samples_list.append(load_window_samples(year))
        samples = xr.concat(samples_list, dim=xr.DataArray(YEARS, dims="year"))

        ## common mode and remainder of mid and high cloud, weights at each point
        ## pooled over the windows and samples
        samples["C"], samples["D"], stats = src.stats.get_common_mode(
            samples["M"], samples["H"], dims=["year", "s"]
        )

        ## each window's correlations and responses
        fits = []
        for year in YEARS:
            fits.append(fit_window(samples.sel(year=year)))
        maps = xr.concat(fits, dim=xr.DataArray(YEARS, dims="year"))

        ## the weights and the share of mid and high cloud variance C explains
        maps["sigma_M"] = stats["sigma_M"]
        maps["sigma_H"] = stats["sigma_H"]
        maps["frac_C"] = stats["frac_C"]

        return maps

    ## read the cache, or compute and cache
    maps = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "convection_proxy.nc"),
        _compute,
        recompute=RECOMPUTE,
    )
    return (maps,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Niño 3 over time

    Niño 3 averages of $P$, $L$, $M$, $H$ and of the surface shortwave cloud
    effect $S$ (W m$^{-2}$, all-sky minus clear-sky net shortwave, positive
    into the ocean) in every window, centered on each
    window's mean for each calendar month; $C$ and $D$ from the Niño 3 averages
    of $M$ and $H$, with weights pooled over all windows.
    """)
    return


@app.cell
def _(REMOVE_MEDIAN, SEASON, src, xr):
    ## Niño 3 averages, dims (member, time): precipitation (mm day^-1), cloud (%)
    _n3 = xr.Dataset()
    _n3["P"] = src.data.load_region_avg("pr", region="3") * src.constants.SEC_PER_DAY

    ## surface shortwave cloud effect (W m^-2; all-sky minus clear-sky net
    ## shortwave, positive into the ocean, negative where clouds shade)
    _n3["S"] = src.data.load_F("swcre", region="3")

    ## cloud fractions (0-1) in %
    _n3["L"] = 100 * src.data.load_region_avg("cldlow", region="3")
    _n3["M"] = 100 * src.data.load_region_avg("cldmed", region="3")
    _n3["H"] = 100 * src.data.load_region_avg("cldhgh", region="3")

    ## cut into the RO windows, dims (member, year, time); keep full windows
    _n3 = src.utils.get_windowed(
        _n3, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    _n3 = _n3.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month, removed
    if REMOVE_MEDIAN:
        _center = _n3.groupby("time.month").median(["time", "member"])
    else:
        _center = _n3.groupby("time.month").mean(["time", "member"])
    _n3 = (_n3.groupby("time.month") - _center).drop_vars("month").load()

    ## June-December only
    n3 = _n3.sel(time=_n3.time.dt.month.isin(SEASON))

    ## common mode and remainder, weights pooled over all windows
    n3["C"], n3["D"], n3_stats = src.stats.get_common_mode(
        n3["M"], n3["H"], dims=["member", "year", "time"]
    )

    ## correlation of P with each cloud variable in each window, dims (proxy,
    ## year)
    _corr = []
    for _v in ["L", "M", "H", "C", "D"]:
        _corr.append(xr.corr(n3["P"], n3[_v], dim=["member", "time"]))
    n3_corr = xr.concat(_corr, dim=xr.DataArray(list("LMHCD"), dims="proxy"))

    ## correlation of mid and high cloud in each window
    n3_corr_MH = xr.corr(n3["M"], n3["H"], dim=["member", "time"])

    ## totals (ensemble mean plus anomaly) for the scatters, which then have one
    ## floor at zero instead of one per calendar month: same units as above
    _tot = xr.Dataset()
    _tot["P"] = (
        src.data.load_region_avg("pr", region="3", total=True)
        * src.constants.SEC_PER_DAY
    )
    _tot["S"] = src.data.load_F("swcre", region="3", total=True)

    ## cloud fractions (0-1) in %
    for _v, _name in [("L", "cldlow"), ("M", "cldmed"), ("H", "cldhgh")]:
        _tot[_v] = 100 * src.data.load_region_avg(_name, region="3", total=True)

    ## the same windows and June-December samples as the anomalies
    _tot = src.utils.get_windowed(
        _tot, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    _tot = _tot.sel(year=slice(None, src.ro.LAST_YEAR)).load()
    n3_tot = _tot.sel(time=_tot.time.dt.month.isin(SEASON))

    ## C of the totals, with the anomalies' weights (std units; its zero is
    ## where both clouds are zero)
    n3_tot["C"] = (
        n3_tot["M"] / n3_stats["sigma_M"] + n3_tot["H"] / n3_stats["sigma_H"]
    ) / 2**0.5
    return n3, n3_corr, n3_corr_MH, n3_stats, n3_tot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checks
    """)
    return


@app.cell
def _(YEARS, maps, n3, n3_corr, n3_stats, np, xr):
    ## C and D are uncorrelated over the samples they were defined on (exact)
    _r_CD = float(xr.corr(n3["C"], n3["D"], dim=["member", "year", "time"]))
    print(f"corr(C, D), Niño 3, all windows: {_r_CD:.1e}")

    ## Niño 3 weights and C's share of the scaled variance
    print(
        "Niño 3: sigma_M = {:.2f} %, sigma_H = {:.2f} %, frac_C = {:.2f}".format(
            float(n3_stats["sigma_M"]),
            float(n3_stats["sigma_H"]),
            float(n3_stats["frac_C"]),
        )
    )

    ## corr(P, H) of the Niño 3 averages: from the fields (map computation) and
    ## from the Niño 3 series (load_region_avg) agree
    _from_fields = maps["corr_PH_n3"].values
    _from_series = n3_corr.sel(proxy="H", year=YEARS).values

    ## both, and their largest difference
    print("corr(P, H), Niño 3, fields:", _from_fields.round(4))
    print("corr(P, H), Niño 3, series:", _from_series.round(4))
    print("max difference:", np.abs(_from_fields - _from_series).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Niño 3: correlation of precipitation with each cloud variable over time

    Left: correlation of the Niño 3 precipitation anomaly with the Niño 3 low,
    mid and high cloud anomalies, the common mode $C$ and the remainder $D$, in
    each window (June-December samples). Right: correlation of the Niño 3 mid
    and high cloud anomalies.
    """)
    return


@app.cell
def _(PROXIES, n3_corr, n3_corr_MH, plt, src):
    ## two panels: P against each variable; mid against high
    _fig, _axs = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")

    ## one line per cloud variable
    for _v, (_label, _color) in PROXIES.items():
        _axs[0].plot(
            n3_corr.year, n3_corr.sel(proxy=_v), c=_color, label=_label, marker="."
        )

    ## mid against high cloud
    _axs[1].plot(n3_corr_MH.year, n3_corr_MH, c="k", marker=".")

    ## y labels
    _axs[0].set_ylabel("correlation with P")
    _axs[1].set_ylabel("correlation of mid and high cloud")

    ## zero line, the 2010 window and the time axis on both panels
    for _ax in _axs:
        _ax.axhline(0, c="k", lw=0.5)
        _ax.axvline(2010, c="0.7", lw=0.8, ls="--")

        ## window centers on the time axis
        _ax.set_xticks([1870, 1950, 2010, 2080])
        _ax.set_xlabel("window center")
    _axs[0].legend(fontsize=8, loc="lower left")

    ## save
    src.plot.save_fig(
        _fig, "convection_proxy_nino3", subdir="cloud_feedback/figs", png=True
    )
    _fig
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
    src,
):
    def plot_map_rows(rows, name, row_height=1.2):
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

    return (plot_map_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps: correlation of precipitation with each cloud variable

    At each point, the correlation of the precipitation anomaly with the low,
    mid and high cloud anomalies and with $C$ (June-December samples), in each
    window and its change per K of tropical warming; bottom: correlation of mid
    and high cloud (where they covary, $C$ explains more of their scaled
    variance: a fraction $(1 + r)/2$).
    """)
    return


@app.cell
def _(maps, np, plot_map_rows):
    ## correlation levels (11 bins of 0.2, zero white, ticks at +-0.3, 0.7, 1.1)
    ## and change levels per K
    _levels = np.linspace(-1.1, 1.1, 12)
    _change_levels = np.linspace(-0.22, 0.22, 12)

    ## one row per cloud variable, then mid against high cloud
    _rows = []
    for _v, _label in [("H", "high"), ("M", "mid"), ("C", "C"), ("L", "low")]:
        _rows.append(
            dict(
                label=f"corr(P, {_label})",
                data=maps["corr"].sel(proxy=_v),
                levels=_levels,
                change_levels=_change_levels,
                cmap="cmo.balance",
            )
        )
    _rows.append(
        dict(
            label="corr(mid, high)",
            data=maps["corr_MH"],
            levels=_levels,
            change_levels=_change_levels,
            cmap="cmo.balance",
        )
    )

    ## the map grid
    plot_map_rows(_rows, "convection_proxy_maps_corr")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps: which cloud variable tracks precipitation best

    Differences of the correlations above, e.g. "C − high" is corr(P, C) −
    corr(P, high): positive where the first variable tracks precipitation more
    closely.
    """)
    return


@app.cell
def _(maps, np, plot_map_rows):
    ## difference levels (11 bins, zero white) and change levels per K
    _levels = np.linspace(-0.33, 0.33, 12)
    _change_levels = np.linspace(-0.11, 0.11, 12)

    ## pairs of cloud variables
    _rows = []
    for _a, _b, _label in [
        ("C", "H", "C − high"),
        ("C", "M", "C − mid"),
        ("H", "M", "high − mid"),
    ]:
        _rows.append(
            dict(
                label=_label,
                data=maps["corr"].sel(proxy=_a) - maps["corr"].sel(proxy=_b),
                levels=_levels,
                change_levels=_change_levels,
                cmap="cmo.balance",
            )
        )

    ## the map grid
    plot_map_rows(_rows, "convection_proxy_maps_corr_diff")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Niño 3: precipitation against each cloud variable

    Niño 3 total precipitation (ensemble mean plus anomaly) against the Niño 3
    total high and mid cloud (%) and $C$ of the totals (standard deviations,
    the anomalies' weights), June-December samples of each window, colored by
    the $T$ anomaly (K); title: the correlation of the plotted totals (it
    includes the seasonal cycle, unlike the correlations of the anomalies
    above). Totals have one lower bound (zero) for all calendar months;
    anomalies centered on each month's mean had one per month.
    """)
    return


@app.cell
def _(T_scale, YEARS, data, n3_tot, np, plt, src):
    ## columns: high, mid, C; rows: windows
    _cols = [
        ("H", "high cloud total (%)"),
        ("M", "mid cloud total (%)"),
        ("C", "C total (std)"),
    ]
    _fig, _axs = plt.subplots(
        len(YEARS),
        len(_cols),
        figsize=(9, 2.6 * len(YEARS)),
        layout="constrained",
        sharey=True,
    )

    ## T (K) on the same samples as the Niño 3 series
    _T = (data["T_3"] * T_scale).sel(time=n3_tot.time)

    ## one panel per window and cloud variable
    for _i, _year in enumerate(YEARS):
        for _j, (_v, _xlabel) in enumerate(_cols):
            _ax = _axs[_i, _j]

            ## the window's samples, flattened
            _x = n3_tot[_v].sel(year=_year).values.ravel()
            _y = n3_tot["P"].sel(year=_year).values.ravel()

            ## T on the same samples, in the same order
            _c = _T.sel(year=_year).transpose(*n3_tot[_v].sel(year=_year).dims)
            _c = _c.values.ravel()

            ## scatter colored by T, rasterized (28,000 points)
            _sc = _ax.scatter(
                _x,
                _y,
                c=_c,
                s=1,
                cmap="cmo.balance",
                vmin=-3,
                vmax=3,
                rasterized=True,
            )

            ## title: window and correlation; axis labels
            _r = np.corrcoef(_x, _y)[0, 1]
            _ax.set_title(f"{_year}: r = {_r:.2f}", fontsize=10)

            ## axis labels on the outer panels only
            if _i == len(YEARS) - 1:
                _ax.set_xlabel(_xlabel)
            if _j == 0:
                _ax.set_ylabel("P total (mm day$^{-1}$)")

    ## one colorbar for T
    _fig.colorbar(_sc, ax=_axs, label="T (K)", shrink=0.6)

    ## save
    src.plot.save_fig(
        _fig, "convection_proxy_scatter", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Niño 3: shortwave cloud effect against each cloud variable

    The same samples, totals and coloring as the precipitation scatter, with
    the Niño 3 total surface shortwave cloud effect $S$ (W m$^{-2}$, negative
    where more cloud shades the surface) in place of $P$, and low cloud added
    (the level that matters most for shortwave); title: the correlation of the
    plotted totals.
    """)
    return


@app.cell
def _(T_scale, YEARS, data, n3_tot, np, plt, src):
    ## columns: low, mid, high, C; rows: windows
    _cols = [
        ("L", "low cloud total (%)"),
        ("M", "mid cloud total (%)"),
        ("H", "high cloud total (%)"),
        ("C", "C total (std)"),
    ]
    _fig, _axs = plt.subplots(
        len(YEARS),
        len(_cols),
        figsize=(11.5, 2.6 * len(YEARS)),
        layout="constrained",
        sharey=True,
    )

    ## T (K) on the same samples as the Niño 3 series
    _T = (data["T_3"] * T_scale).sel(time=n3_tot.time)

    ## one panel per window and cloud variable
    for _i, _year in enumerate(YEARS):
        for _j, (_v, _xlabel) in enumerate(_cols):
            _ax = _axs[_i, _j]

            ## the window's samples, flattened
            _x = n3_tot[_v].sel(year=_year).values.ravel()
            _y = n3_tot["S"].sel(year=_year).values.ravel()

            ## T on the same samples, in the same order
            _c = _T.sel(year=_year).transpose(*n3_tot[_v].sel(year=_year).dims)
            _c = _c.values.ravel()

            ## scatter colored by T, rasterized (28,000 points)
            _sc = _ax.scatter(
                _x,
                _y,
                c=_c,
                s=1,
                cmap="cmo.balance",
                vmin=-3,
                vmax=3,
                rasterized=True,
            )

            ## title: window and correlation
            _r = np.corrcoef(_x, _y)[0, 1]
            _ax.set_title(f"{_year}: r = {_r:.2f}", fontsize=10)

            ## axis labels on the outer panels only
            if _i == len(YEARS) - 1:
                _ax.set_xlabel(_xlabel)
            if _j == 0:
                _ax.set_ylabel("S total (W m$^{-2}$)")

    ## one colorbar for T
    _fig.colorbar(_sc, ax=_axs, label="T (K)", shrink=0.6)

    ## save
    src.plot.save_fig(
        _fig, "convection_proxy_scatter_sw", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pattern correlation of the responses to $T$

    Pattern correlation over the map domain (cos-latitude weights) of
    precipitation's response to $T$ with each cloud variable's response:
    linear coefficient $\beta_1$ (left) and quadratic coefficient $\beta_2$
    (right), in each window.
    """)
    return


@app.cell
def _(PROXIES, YEARS, maps, np, pattern_corr, plt, src):
    ## two panels: beta_1 and beta_2; groups: windows; bars: cloud variables
    _vars = ["L", "M", "H", "C"]
    _fig, _axs = plt.subplots(1, 2, figsize=(9, 3), layout="constrained", sharey=True)
    _width = 0.8 / len(_vars)

    ## one panel per coefficient
    for _ax, (_param, _title) in zip(
        _axs, [("T1", r"$\beta_1$ (linear)"), ("T2", r"$\beta_2$ (quadratic)")]
    ):
        for _k, _v in enumerate(_vars):

            ## pattern correlation with P's response in each window
            _r = []
            for _year in YEARS:
                _b = maps["beta"].sel(year=_year, param=_param)
                _r.append(pattern_corr(_b.sel(var="P"), _b.sel(var=_v)))

            ## bars, offset by variable
            _x = np.arange(len(YEARS)) + (_k - (len(_vars) - 1) / 2) * _width
            _label, _color = PROXIES[_v]
            _ax.bar(_x, _r, width=_width, color=_color, label=_label.split(" (")[0])

        ## labels
        _ax.set_xticks(np.arange(len(YEARS)), YEARS)
        _ax.set_title(_title)
        _ax.axhline(0, c="k", lw=0.5)
    _axs[0].set_ylabel("pattern correlation with P")
    _axs[1].legend(fontsize=8, loc="lower right")

    ## save
    src.plot.save_fig(
        _fig, "convection_proxy_beta_pattern", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
