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
    # Cloud climatology and each level's part of $\alpha_\text{cloud}$: maps (CESM2)

    Issue #3 (cloud feedback analysis). Maps for the two changes of the cloud
    feedback over Niño 3: (i) before 2010 (1870 → 2010) and (ii) after 2010
    (2010 → 2080). One row per cloud level: low, mid and high cloud for the
    climatology; low, mid and High\* for the $\alpha^*$ maps (the parts that add
    up to the local $\alpha_\text{cloud}$, with the residual). Columns:
    the 1870 window (color), then the changes 1870 → 2010 and 2010 → 2080 per K
    of tropical warming (color), each with the field of its starting window
    (1870, 2010) as open black contours.

    - **Changes per K of tropical warming**: each change is divided by the
      change in the window mean (all months) of the forced SST averaged over
      30°S-30°N at all longitudes, as in `cloud_response_maps.py` (0.68 K from
      1870 to 2010, 2.19 K from 2010 to 2080), so the two change columns share
      one colorbar.
    - **Windows**: the RO windows (40 years, labelled by their center: 1870 is
      1850-1889, 2010 is 1990-2029, 2080 is 2060-2099).
    - **Cloud fraction** $C$ (%): CAM's `CLDLOW`, `CLDMED`, `CLDHGH`, each
      counting only the cloud within its own pressure band.
    - **Climatology**: the ensemble mean ("forced" part), averaged over the
      window's years and June-December (as `cloud_response_maps.py`).
    - **High\***: high cloud minus the part that follows mid cloud,
      $C_\text{high} - b' C_\text{mid}$, with $b'$ the slope of high on mid cloud
      anomalies at each grid point, in each window and calendar month
      (`alpha_cloud_local.py`). $b'$ is a slope of anomalies, so High\* is a
      bookkeeping quantity, not a cloud type: it has no climatology map.
    - **$\alpha^*$** (yr$^{-1}$ and K$^{-1}$ yr$^{-1}$): each level's part of the
      local $\alpha_\text{cloud}$, from the local fits of `alpha_cloud_local.py`
      ("local" variant). At each grid point, in each window and calendar month,
      the cloud shortwave effect is regressed on the three cloud fractions,
      $Q^* = -\sum_i k_i C_i + r$ (as a warming rate of a 50 m mixed layer), and
      each part $-k_i C_i$ is fitted on the Niño 3 $T$ like $\alpha_\text{cloud}$:
      $-(\alpha_1 T + \alpha_2 T^2 + \alpha_3 T^3)$. **Positive damps $T$.**
      June-December mean of the monthly coefficients.
      The model is "linear, L M High\*" (mid cloud as is, credited with the
      high cloud that follows it; as in `cloud_response.py`). Raw high cloud's
      part (model "linear, L M H") is left out: it has the same small k as
      High\*, and it doesn't add up with the low and mid parts shown here.
    - **Box**: Niño 3 (5°S-5°N, 150°W-90°W).

    **Inputs**: the caches `CACHE_FP/cloud_feedback/cloud_response_maps_clim.nc`
    (from `cloud_response_maps.py`) and `alpha_cloud_local.nc` (from
    `alpha_cloud_local.py`); run those scripts first if the caches are gone
    (scratch is purged).

    **Output** (under `SAVE_FP/cloud_feedback/figs`, PDF and PNG):
    `cloud_level_maps_clim`, `cloud_level_maps_alpha1`, `cloud_level_maps_alpha2`.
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

    ## older general utilities (map setup, boxes)
    import src.utils

    return ccrs, np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell
def _(np):
    ## calendar months averaged: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## reference window (the left column), and the changes:
    ## (later window, earlier window)
    REF_YEAR = 1870
    CHANGES = [(2010, 1870), (2080, 2010)]

    ## changes are divided by the tropical warming between the windows: the
    ## forced mean SST over 30°S-30°N, all longitudes
    TROP_LAT = 30

    ## display names of the rows (cloud levels)
    ROWS = dict(low="Low", mid="Mid", high="High", hstar="High*")

    ## rows of the climatology maps: CAM's three cloud levels
    CLIM_ROWS = ["low", "mid", "high"]

    ## rows of the alpha* maps, with each one's (model, part) in the local fits'
    ## cache: the parts of the mid-first model, which add up to alpha_cloud
    ALPHA_PARTS = dict(
        low=("lin_mid", "low"),
        mid=("lin_mid", "mid"),
        hstar=("lin_mid", "high"),
    )

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = (210, 270)
    NINO3_LATS = (-5, 5)

    ## map extent: the whole domain of the consolidated data (101°E-61°W, 29°S-29°N)
    LON_RANGE = (101, 299)
    MAX_LAT = 29

    ## filled-contour levels of each figure, 7 bins each (an odd number for the
    ## diverging ones, so 0 is white): the 1870 column and the change columns
    ## (per K of tropical warming); and the open contours of the starting field
    ## drawn on the changes (0 left out)
    LEVELS = dict(
        clim=dict(
            ref=np.arange(0, 105, 15),
            change=np.linspace(-8.4, 8.4, 8),
            contours=np.array([20, 40, 60, 80]),
        ),
        alpha1=dict(
            ref=np.linspace(-2.1, 2.1, 8),
            change=np.linspace(-0.56, 0.56, 8),
            contours=np.array([-1.5, -0.5, 0.5, 1.5]),
        ),
        alpha2=dict(
            ref=np.linspace(-0.35, 0.35, 8),
            change=np.linspace(-0.105, 0.105, 8),
            contours=np.array([-0.15, -0.05, 0.05, 0.15]),
        ),
    )
    return (
        ALPHA_PARTS,
        CHANGES,
        CLIM_ROWS,
        LEVELS,
        LON_RANGE,
        MAX_LAT,
        NINO3_LATS,
        NINO3_LONS,
        REF_YEAR,
        ROWS,
        SEASON,
        TROP_LAT,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    Both inputs are other scripts' caches; if one is missing, this script stops
    and names the script that makes it.
    """)
    return


@app.cell
def _(src):
    def load_cache(name, script):
        """
        Open another script's cache, or stop with a message naming that script.

        Args:
            - name (str): file name under CACHE_FP/cloud_feedback
            - script (str): the script that writes it

        Returns:
            - ds (xr.Dataset): the cached results
        """

        ## path of the cache
        fp = src.data.get_cache_fp("cloud_feedback", name)

        ## stand-in for the computation: this script doesn't recompute them
        def _missing():
            """
            Raise an error naming the script that writes the cache.

            Returns:
                - never returns
            """
            raise FileNotFoundError(f"{fp} is missing: run {script} first")

        ## read it (or stop)
        ds = src.data.load_or_compute(fp, _missing)

        return ds

    ## ensemble-mean monthly cloud climatology (fraction 0-1), dims (year,
    ## month, latitude, longitude)
    clim = load_cache("cloud_response_maps_clim.nc", "cloud_response_maps.py")

    ## local fits: alpha of each part, dims include (year, month, model, part,
    ## param, latitude, longitude)
    fits = load_cache("alpha_cloud_local.nc", "alpha_cloud_local.py")[["alpha_map"]]
    return clim, fits


@app.cell
def _(ALPHA_PARTS, CLIM_ROWS, SEASON, clim, fits, src, xr):
    ## T_scale (K): the fits' T was divided by it, so alpha_2 per kelvin is the
    ## fitted coefficient divided by T_scale
    _, T_scale = src.ro.load_ro_data(t_var="T_3")

    ## monthly climatology in %, dims (year, month, latitude, longitude)
    _clim = 100 * clim

    ## each row's monthly climatology
    _by_row = dict(
        low=_clim["cldlow"],
        mid=_clim["cldmed"],
        high=_clim["cldhgh"],
    )

    ## June-December mean of each row, dims (year, latitude, longitude)
    clim_maps = xr.Dataset()
    for _row in CLIM_ROWS:
        clim_maps[_row] = _by_row[_row].sel(month=SEASON).mean("month")

    ## each row's alpha*, June-December mean, per kelvin, dims (year, latitude,
    ## longitude)
    alpha1_maps = xr.Dataset()
    alpha2_maps = xr.Dataset()
    for _row, (_model, _part) in ALPHA_PARTS.items():
        ## this row's part of the local fits, dims (year, month, param, lat, lon)
        _a = fits["alpha_map"].sel(model=_model, part=_part).sel(month=SEASON)

        ## linear (yr^-1) and quadratic (K^-1 yr^-1) coefficients
        alpha1_maps[_row] = _a.sel(param="T1").mean("month")
        alpha2_maps[_row] = _a.sel(param="T2").mean("month") / T_scale

    ## print each row's range, for choosing the contour levels
    for _name, _maps in dict(
        clim=clim_maps, alpha1=alpha1_maps, alpha2=alpha2_maps
    ).items():
        for _row in _maps.data_vars:
            ## min and max over the map, one value per window
            _x = _maps[_row]
            print(_name, _row, "min/max by window:")

            ## print them
            print("   ", _x.min(["latitude", "longitude"]).values.round(3))
            print("   ", _x.max(["latitude", "longitude"]).values.round(3))
    return alpha1_maps, alpha2_maps, clim_maps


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figures

    One row per cloud level; the Niño 3 box in each panel. Left: the 1870
    window. Middle and right: the changes 2010 − 1870 and 2080 − 2010 per K of
    tropical warming, sharing one colorbar, with the starting window's field (1870
    or 2010) as open black
    contours (negative values dashed).
    """)
    return


@app.cell
def _(
    CHANGES,
    LON_RANGE,
    MAX_LAT,
    NINO3_LATS,
    NINO3_LONS,
    REF_YEAR,
    ROWS,
    WARMING,
    ccrs,
    plt,
    src,
):
    ## font size of all text in the map figures (points): small next to the maps
    FONTSIZE = 10

    def minmax_ticks(levels):
        """
        Colorbar ticks at the lowest and highest contour levels only.

        Args:
            - levels (np.ndarray): contour levels

        Returns:
            - ticks (list of float): tick positions
        """

        ## the two ends
        ticks = [levels[0], levels[-1]]

        return ticks

    def plot_change_maps(maps, levels, ref_cmap, label, name):
        """
        Grid of tropical Pacific maps: one row per cloud level; columns: the
        reference window, then each change, with the field of the change's
        starting window as open black contours. Saves the figure (PDF and PNG).

        Args:
            - maps (xr.Dataset): one variable per row (keys of ROWS), in
              plotting order, dims (year, latitude, longitude)
            - levels (dict): "ref" (filled levels of the reference column),
              "change" (filled levels of the change columns, per K of
              tropical warming, an odd number of bins), "contours" (levels of the open contours)
            - ref_cmap (str): colormap of the reference column
            - label (str): quantity and unit, for the colorbars
            - name (str): figure file name

        Returns:
            - fig (matplotlib Figure): the figure
        """

        ## rows: the maps' variables (cloud levels), in order
        rows = list(maps.data_vars)

        ## columns: the reference window, then the changes
        n_col = 1 + len(CHANGES)

        ## figure and maps centered on the Pacific: about 1.4 inches per row
        ## of maps, plus 1.4 inches for titles and colorbars
        fig = plt.figure(figsize=(10, 1.4 + 1.4 * len(rows)), layout="constrained")

        ## little padding between rows and columns (inches)
        fig.get_layout_engine().set(h_pad=0.06, w_pad=0.02, hspace=0, wspace=0.01)
        axs = src.utils.subplots_with_proj(
            fig,
            proj=ccrs.PlateCarree(central_longitude=200),
            nrows=len(rows),
            ncols=n_col,
        )
        axs = axs.reshape(len(rows), n_col)

        ## loop over rows (cloud levels)
        mappables = [None] * n_col
        for i, row in enumerate(rows):
            ## the reference field, dims (latitude, longitude)
            ref = maps[row].sel(year=REF_YEAR)

            ## columns: (title, field, levels, colormap, field to contour or None)
            columns = [(str(REF_YEAR), ref, levels["ref"], ref_cmap, None)]
            for j, (late, early) in enumerate(CHANGES):
                ## change per K of tropical warming
                dT = WARMING[(late, early)]
                diff = (maps[row].sel(year=late) - maps[row].sel(year=early)) / dT

                ## contoured: the starting window's field (the baseline)
                start = maps[row].sel(year=early)
                columns.append(
                    (
                        f"{early} → {late}",
                        diff,
                        levels["change"],
                        "cmo.balance",
                        start,
                    )
                )

            ## each column's map
            for j, (title, field, lev, cmap, contours) in enumerate(columns):
                ax = axs[i, j]

                ## coastlines and domain; filled contours
                src.utils.plot_setup_pac(ax, max_lat=MAX_LAT, lon_range=LON_RANGE)

                ## no frame around the map; panels stretched to the grid cell
                ## (taller than the map's true shape, so zonal structure is
                ## easier to see)
                ax.spines["geo"].set_visible(False)
                ax.set_aspect("auto")
                mappables[j] = src.plot.plot_field_map(ax, field, levels=lev, cmap=cmap)

                ## the starting window's field as open black contours
                ## (matplotlib dashes the negative ones when the color is single)
                if contours is None:
                    pass
                else:
                    ax.contour(
                        contours.longitude,
                        contours.latitude,
                        contours,
                        levels=levels["contours"],
                        colors="k",
                        linewidths=0.6,
                        alpha=0.7,
                        transform=ccrs.PlateCarree(),
                    )

                ## Niño 3 box: thin and magenta, so it stands apart from the black
                ## contours ("magenta", not "m": seaborn's palette remaps "m")
                src.utils.plot_box(
                    ax, lons=NINO3_LONS, lats=NINO3_LATS, c="magenta", lw=0.5
                )

                ## column title on the top row
                if i == 0:
                    ax.set_title(title, fontsize=FONTSIZE + 1)

            ## row label left of the first column
            axs[i, 0].text(
                -0.2,
                0.5,
                ROWS[row],
                rotation=90,
                va="center",
                ha="center",
                fontsize=FONTSIZE + 1,
                transform=axs[i, 0].transAxes,
            )

        ## latitude labels on the left; longitude labels on the bottom row
        src.plot.add_lat_labels(axs, ylocs=(-20, 20), fontsize=FONTSIZE)
        src.plot.add_lon_labels(axs[-1], xlocs=(120, -170, -80), fontsize=FONTSIZE)

        ## colorbars below, ticked at their ends only: the reference column,
        ## then one shared by the change columns
        colorbars = [
            (mappables[0], axs[:, 0], levels["ref"], label, 0.8, 30),
            (
                mappables[1],
                axs[:, 1:],
                levels["change"],
                f"Change in {label} per K of tropical warming",
                0.5,
                40,
            ),
        ]
        for mappable, cb_axs, cb_levels, cb_label, shrink, aspect in colorbars:
            cb = fig.colorbar(
                mappable,
                ax=cb_axs,
                orientation="horizontal",
                ticks=minmax_ticks(cb_levels),
                shrink=shrink,
                aspect=aspect,
            )

            ## small label and tick labels
            cb.set_label(cb_label, fontsize=FONTSIZE)
            cb.ax.tick_params(labelsize=FONTSIZE)

        ## save PDF and PNG
        src.plot.save_fig(fig, name, subdir="cloud_feedback/figs", png=True)

        return fig

    return (plot_change_maps,)


@app.cell
def _(LEVELS, clim_maps, plot_change_maps):
    ## climatology of each cloud level (%)
    plot_change_maps(
        clim_maps, LEVELS["clim"], "cmo.amp", "Cloud (%)", "cloud_level_maps_clim"
    )
    return


@app.cell
def _(LEVELS, alpha1_maps, plot_change_maps):
    ## each level's alpha_1 (yr^-1)
    plot_change_maps(
        alpha1_maps,
        LEVELS["alpha1"],
        "cmo.balance",
        r"$\alpha_1^*$ (yr$^{-1}$)",
        "cloud_level_maps_alpha1",
    )
    return


@app.cell
def _(LEVELS, alpha2_maps, plot_change_maps):
    ## each level's alpha_2 (K^-1 yr^-1)
    plot_change_maps(
        alpha2_maps,
        LEVELS["alpha2"],
        "cmo.balance",
        r"$\alpha_2^*$ (K$^{-1}$ yr$^{-1}$)",
        "cloud_level_maps_alpha2",
    )
    return


if __name__ == "__main__":
    app.run()
