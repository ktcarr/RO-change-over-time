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
    # Cloud mean state and cloud response to ENSO's SST anomaly: maps (CESM2)

    Issue #3 (cloud feedback analysis). The map version of `cloud_climatology.py`
    (mean cloud) and `cloud_response.py` / `cloud_response_profiles.py` (response
    to $T$), in the 1870, 2010 and 2080 windows. Questions: does the convective
    edge (mid and high cloud) move east into Niño 3; where does high cloud's
    quadratic response grow after 2010; where does low cloud's response sit
    relative to the Niño 3 box.

    - **Cloud fraction** $C$: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (in %;
      "vertically integrated" cloud within each level's pressure band only),
      reconstructed from the consolidated EOF data
      (`src.data.load_window_field`).
    - **Windows**: the RO windows (40 years, labelled by their center: 1870 is
      1850-1889, 2010 is 1990-2029, 2080 is 2060-2099).
    - **Mean cloud**: the ensemble mean ("forced" part), averaged over
      June-December and the window's years. Shown for 1870, and as the changes
      1870 → 2010 and 2010 → 2080 (the periods of the Niño 3 interpretation:
      before and after 2010).
    - **Changes per K of tropical warming**: every change (mean cloud, $\beta_1$,
      $\beta_2$) is divided by $\Delta T_\text{trop}$, the change in the window
      mean (all months) of the forced SST averaged over 30°S-30°N at all
      longitudes (`trop_sst.nc`, a plain mean over ocean points): 0.68 K from
      1870 to 2010 and 2.19 K from 2010 to 2080. So the two change columns share
      one colorbar.
    - **Centering**: each window's mean is removed for each calendar month (over
      members and years) at each grid point, for $T$ and $C$, as in
      `cloud_response.py`.
    - **Fit**: at each grid point, in each window and calendar month, the cubic
      fit $C = c_1 T + c_2 T^2 + c_3 T^3$ on the Niño 3 $T$ (the same $T$ at
      every point), pooling the 100 members and 40 years, with $T$
      non-dimensional (divided by $T_\text{scale}$ = 1.23 K; `src.ro.fit_alpha`
      with the sign flipped). Converted to kelvin: $\beta_1 = c_1/T_\text{scale}$
      in % K$^{-1}$ and $\beta_2 = c_2/T_\text{scale}^2$ in % K$^{-2}$.
      June-December mean of the monthly coefficients.
    - **Signs**: $\beta_1 > 0$: more cloud over a warm Niño 3; $\beta_2 > 0$: the
      cloud increase on warm anomalies is larger than the decrease on cold ones
      (or the decrease on warm anomalies smaller than the increase on cold ones).
    - **Box**: Niño 3 (5°S-5°N, 150°W-90°W), where $T$ and the Niño 3 cloud
      responses are averaged.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_{forced,anom}.nc` (cloud fractions).

    **Output** (under `SAVE_FP/cloud_feedback/figs`, PDF and PNG):
    `cloud_mean_maps`, `cloud_response_maps_beta1`, `cloud_response_maps_beta2`.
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

    ## plotting, map projections
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    ## registers cmocean's colormaps with matplotlib ("cmo.balance", "cmo.amp")
    import cmocean

    ## this project's modules: data loading, plotting, RO fits
    import src.data
    import src.plot
    import src.ro

    ## older general utilities (windows, EOF reconstruction, map setup, boxes)
    import src.utils

    return ccrs, np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell(hide_code=True)
def _(np):
    ## cloud fractions, low to high
    CLOUD_VARS = ["cldlow", "cldmed", "cldhgh"]

    ## display names
    LABELS = dict(cldlow="Low cloud", cldmed="Mid cloud", cldhgh="High cloud")

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## the monthly climatologies and fits are cached under
    ## CACHE_FP/cloud_feedback; set True to recompute them after changing
    ## CLOUD_VARS, REMOVE_MEDIAN or YEARS (the season and plots don't need it)
    RECOMPUTE = False

    ## calendar months averaged: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## windows shown
    YEARS = [1870, 2010, 2080]

    ## changes shown: (later window, earlier window)
    CHANGES = [(2010, 1870), (2080, 2010)]

    ## changes are divided by the tropical warming between the windows: the
    ## forced mean SST over 30°S-30°N, all longitudes
    TROP_LAT = 30

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = (210, 270)
    NINO3_LATS = (-5, 5)

    ## map extent: the whole domain of the consolidated data (101°E-61°W, 29°S-29°N)
    LON_RANGE = (101, 299)
    MAX_LAT = 29

    ## contour levels (an odd number of bins for the diverging ones, so 0 is
    ## white): mean cloud (%), its change (% per K of tropical warming), beta_1
    ## (% K^-1), its change (per K), beta_2 (% K^-2), its change (per K)
    LEVELS = dict(
        mean=np.arange(0, 100, 10),
        mean_change=np.linspace(-11, 11, 12),
        beta1=np.linspace(-11, 11, 12),
        beta1_change=np.linspace(-2.75, 2.75, 12),
        beta2=np.linspace(-1.1, 1.1, 12),
        beta2_change=np.linspace(-0.55, 0.55, 12),
    )
    return (
        CHANGES,
        CLOUD_VARS,
        LABELS,
        LEVELS,
        LON_RANGE,
        MAX_LAT,
        NINO3_LATS,
        NINO3_LONS,
        RECOMPUTE,
        REMOVE_MEDIAN,
        SEASON,
        TROP_LAT,
        YEARS,
    )


@app.cell
def _(CHANGES, TROP_LAT, src):
    ## tropical warming between the windows of each change (K): change in the
    ## window mean (all months) of the forced tropical-mean SST
    WARMING = src.data.get_window_warming(
        src.data.load_trop_sst_forced(lat_bound=TROP_LAT),
        CHANGES,
        window_size=src.ro.WINDOW_SIZE,
        stride=src.ro.STRIDE,
    )
    WARMING
    return (WARMING,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mean cloud

    The ensemble mean's climatology in each window, from its EOF scores
    (`src.data.get_window_climatology`), June-December mean, in %.
    """)
    return


@app.cell
def _(CLOUD_VARS, RECOMPUTE, SEASON, YEARS, src):
    def _compute_clim():
        """
        Monthly climatology of the ensemble-mean cloud fractions in the shown
        windows, full field.

        Returns:
            - clim (xr.Dataset): fraction (0-1) per cloud level, dims (year,
              month, latitude, longitude)
        """

        ## ensemble-mean cloud fractions: EOF scores and patterns
        forced, _ = src.data.load_eofs(CLOUD_VARS)

        ## monthly climatology in each window, full field (identity function)
        clim = src.data.get_window_climatology(forced, fn=lambda x: x)

        ## the shown windows only
        clim = clim.sel(year=YEARS)

        return clim

    ## read the cache, or compute and cache
    _clim = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "cloud_response_maps_clim.nc"),
        _compute_clim,
        recompute=RECOMPUTE,
    )

    ## June-December mean, in %, dims (year, latitude, longitude)
    mean_cloud = 100 * _clim.sel(month=SEASON).mean("month")
    return (mean_cloud,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Response to $T$ at each grid point

    One window at a time (0.7 GB per variable): load the anomalies, center them,
    fit them on the Niño 3 $T$ of the same window.
    """)
    return


@app.cell
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


@app.cell
def _(
    CLOUD_VARS,
    RECOMPUTE,
    REMOVE_MEDIAN,
    SEASON,
    T_scale,
    YEARS,
    data,
    np,
    src,
    xr,
):
    def _compute_coef():
        """
        Cubic fit of each grid point's cloud fraction on the Niño 3 T, in each
        shown window and calendar month (see the notes at the top).

        Returns:
            - coef (xr.Dataset): c_1, c_2, c_3 (fraction per unit of
              non-dimensional T) per cloud level, dims (year, cycle, param,
              latitude, longitude); positive: more cloud
        """

        ## label the 12 fits by calendar month (1-12)
        cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

        ## fit each window on its own, to hold one window's field at a time
        coef_list = []
        for year in YEARS:

            ## anomaly field of the window (fraction, 0-1), dims (year, member,
            ## time, latitude, longitude)
            cloud = src.data.load_window_field(CLOUD_VARS, year).load()

            ## the window's mean (or median) for each calendar month and point
            if REMOVE_MEDIAN:
                center = cloud.groupby("time.month").median(["time", "member"])
            else:
                center = cloud.groupby("time.month").mean(["time", "member"])

            ## remove it
            cloud = cloud.groupby("time.month") - center

            ## the same window's T, dims (member, year, time)
            T = data["T_3"].sel(year=[year])

            ## coefficients at each grid point, dims (year, cycle, param,
            ## latitude, longitude); fit_alpha returns minus the coefficients,
            ## so flip the sign (positive: more cloud)
            coef = xr.Dataset()
            for v in CLOUD_VARS:
                coef[v] = -src.ro.fit_alpha(T, cloud[v], cycle=cycle)
            coef_list.append(coef)

        ## all windows
        coef = xr.concat(coef_list, dim="year")

        return coef

    ## read the cache, or compute and cache
    _coef = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "cloud_response_maps_coef.nc"),
        _compute_coef,
        recompute=RECOMPUTE,
    )

    ## June-December mean, dims (year, param, latitude, longitude)
    _coef = _coef.sel(cycle=SEASON).mean("cycle")

    ## per kelvin, in %: beta_1 in % K^-1, beta_2 in % K^-2
    beta1 = 100 * _coef.sel(param="T1") / T_scale
    beta2 = 100 * _coef.sel(param="T2") / T_scale**2
    return beta1, beta2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Check: Niño 3 average of the maps against the Niño 3 fits

    The fit is linear in $C$, so the Niño 3 average of the $\beta$ maps should
    equal the fit of the Niño 3 average cloud (as in `cloud_response.py`), up to
    rounding.
    """)
    return


@app.cell
def _(
    CLOUD_VARS,
    REMOVE_MEDIAN,
    SEASON,
    T_scale,
    YEARS,
    beta1,
    beta2,
    data,
    np,
    src,
    xr,
):
    ## Niño 3 cloud anomalies (fraction), dims (member, time)
    _n3 = xr.Dataset()
    for _v in CLOUD_VARS:
        _n3[_v] = src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); the shown windows
    _n3 = src.utils.get_windowed(
        _n3, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    _n3 = _n3.sel(year=YEARS)

    ## the window's mean (or median) for each calendar month
    if REMOVE_MEDIAN:
        _center = _n3.groupby("time.month").median(["time", "member"])
    else:
        _center = _n3.groupby("time.month").mean(["time", "member"])
    _n3 = (_n3.groupby("time.month") - _center).load()

    ## calendar-month labels and the shown windows' T, dims (member, year, time)
    _cycle = xr.DataArray(np.arange(1, 13), dims="cycle")
    _T = data["T_3"].sel(year=YEARS)

    ## one row of results per cloud level
    nino3_check = xr.Dataset()
    for _v in CLOUD_VARS:

        ## the same fit on the Niño 3 average, June-December mean, dims
        ## (year, param); sign flipped as for the maps
        _c = -src.ro.fit_alpha(_T, _n3[_v], cycle=_cycle).sel(cycle=SEASON)
        _c = _c.mean("cycle")

        ## its beta_1 (% K^-1) and beta_2 (% K^-2), dims (year,)
        _b1 = 100 * _c.sel(param="T1") / T_scale
        _b2 = 100 * _c.sel(param="T2") / T_scale**2

        ## difference from the Niño 3 average of the maps
        _d1 = src.utils.get_nino3(beta1[_v]) - _b1
        _d2 = src.utils.get_nino3(beta2[_v]) - _b2

        ## keep the Niño 3 beta_1 and beta_2 (to compare with cloud_response.py) and the
        ## largest difference over windows and both coefficients
        nino3_check[f"{_v}_beta1"] = _b1
        nino3_check[f"{_v}_beta2"] = _b2
        nino3_check[f"{_v}_max_diff"] = np.maximum(abs(_d1).max(), abs(_d2).max())

    ## show the table
    nino3_check
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figures

    One row per cloud level; the Niño 3 box in each panel. Colorbars: one for
    the windows' columns, one for the changes' columns.
    """)
    return


@app.cell
def _(LABELS, LON_RANGE, MAX_LAT, NINO3_LATS, NINO3_LONS, ccrs, plt, src):
    def plot_map_grid(columns, cloud_vars, figsize):
        """
        Grid of tropical Pacific maps: one row per cloud level, one column per
        field (a window or a change), with the Niño 3 box.

        Args:
            - columns (list of tuple): one per column, (title, xr.Dataset with
              one variable per cloud level, dims (latitude, longitude), contour
              levels, colormap name)
            - cloud_vars (list of str): cloud levels, one row each (variable
              names in the datasets)
            - figsize (tuple of float): figure size (inches)

        Returns:
            - fig (matplotlib Figure): the figure
            - axs (np.ndarray of GeoAxes): maps, shape (len(cloud_vars),
              len(columns))
            - mappables (list of QuadContourSet): one per column (from its last
              row), for the caller's colorbars
        """

        ## figure and maps centered on the Pacific
        fig = plt.figure(figsize=figsize, layout="constrained")
        axs = src.utils.subplots_with_proj(
            fig,
            proj=ccrs.PlateCarree(central_longitude=200),
            nrows=len(cloud_vars),
            ncols=len(columns),
        )

        ## loop over rows (cloud levels) and columns (fields)
        mappables = []
        for j, (title, ds, levels, cmap) in enumerate(columns):
            for i, v in enumerate(cloud_vars):
                ax = axs[i, j]

                ## coastlines and domain
                src.utils.plot_setup_pac(ax, max_lat=MAX_LAT, lon_range=LON_RANGE)

                ## filled contours
                cp = src.plot.plot_field_map(ax, ds[v], levels=levels, cmap=cmap)

                ## Niño 3 box
                src.utils.plot_box(ax, lons=NINO3_LONS, lats=NINO3_LATS, c="k", lw=0.8)

                ## column title on the top row
                if i == 0:
                    ax.set_title(title, fontsize=10)

            ## keep one mappable per column for its colorbar
            mappables.append(cp)

        ## latitude labels on the left; longitude labels on the bottom row
        src.plot.add_lat_labels(axs)
        src.plot.add_lon_labels(axs[-1])

        ## row labels (cloud level) left of the first column
        for i, v in enumerate(cloud_vars):
            axs[i, 0].text(
                -0.25,
                0.5,
                LABELS[v],
                rotation=90,
                va="center",
                ha="center",
                transform=axs[i, 0].transAxes,
            )

        return fig, axs, mappables

    return (plot_map_grid,)


@app.cell
def _(CHANGES, CLOUD_VARS, LEVELS, WARMING, mean_cloud, plot_map_grid, src):
    ## columns: 1870 mean, then the changes
    _columns = [
        ("1870", mean_cloud.sel(year=1870), LEVELS["mean"], "cmo.amp"),
    ]
    for _late, _early in CHANGES:
        ## change per K of tropical warming (% K^-1)
        _dT = WARMING[(_late, _early)]
        _diff = (mean_cloud.sel(year=_late) - mean_cloud.sel(year=_early)) / _dT

        ## title with the warming it is divided by
        _title = f"({_late} − {_early}) / {_dT:.2f} K"
        _columns.append((_title, _diff, LEVELS["mean_change"], "cmo.balance"))

    ## the maps
    _fig, _axs, _cps = plot_map_grid(_columns, CLOUD_VARS, figsize=(8, 3.8))

    ## colorbars below: mean, change
    _fig.colorbar(_cps[0], ax=_axs[:, 0], orientation="horizontal", label="Cloud (%)")
    _fig.colorbar(
        _cps[1],
        ax=_axs[:, 1:],
        orientation="horizontal",
        label="Change per K of tropical warming (% K$^{-1}$)",
        ticks=src.plot.symmetric_ticks(LEVELS["mean_change"]),
    )

    ## save PDF and PNG
    src.plot.save_fig(_fig, "cloud_mean_maps", subdir="cloud_feedback/figs", png=True)
    _fig
    return


@app.cell
def _(CHANGES, CLOUD_VARS, LEVELS, WARMING, YEARS, plot_map_grid, src):
    def plot_beta_maps(beta, name, unit):
        """
        Maps of one response coefficient: each window, then the changes.

        Args:
            - beta (xr.Dataset): coefficient per cloud level, dims (year,
              latitude, longitude)
            - name (str): "beta1" or "beta2" (picks the contour levels, names
              the figure file)
            - unit (str): colorbar unit label (LaTeX)

        Returns:
            - fig (matplotlib Figure): one row per cloud level, one column per
              window and change
        """

        ## columns: each window, then each change
        columns = []
        for y in YEARS:
            columns.append((str(y), beta.sel(year=y), LEVELS[name], "cmo.balance"))
        for late, early in CHANGES:
            ## change per K of tropical warming
            dT = WARMING[(late, early)]
            diff = (beta.sel(year=late) - beta.sel(year=early)) / dT

            ## title with the warming it is divided by
            title = f"({late} − {early}) / {dT:.2f} K"
            columns.append((title, diff, LEVELS[f"{name}_change"], "cmo.balance"))

        ## the maps
        fig, axs, cps = plot_map_grid(columns, CLOUD_VARS, figsize=(12.5, 3.8))

        ## colorbars below: windows, changes
        n = len(YEARS)
        fig.colorbar(
            cps[0],
            ax=axs[:, :n],
            orientation="horizontal",
            label=unit,
            ticks=src.plot.symmetric_ticks(LEVELS[name]),
        )
        fig.colorbar(
            cps[n],
            ax=axs[:, n:],
            orientation="horizontal",
            label="Change per K of tropical warming, " + unit + " K$^{-1}$",
            ticks=src.plot.symmetric_ticks(LEVELS[f"{name}_change"]),
        )

        ## save PDF and PNG
        src.plot.save_fig(
            fig, f"cloud_response_maps_{name}", subdir="cloud_feedback/figs", png=True
        )

        return fig

    return (plot_beta_maps,)


@app.cell
def _(beta1, plot_beta_maps):
    ## linear response
    plot_beta_maps(beta1, "beta1", r"$\beta_1$ (% K$^{-1}$)")
    return


@app.cell
def _(beta2, plot_beta_maps):
    ## quadratic response
    plot_beta_maps(beta2, "beta2", r"$\beta_2$ (% K$^{-2}$)")
    return


if __name__ == "__main__":
    app.run()
