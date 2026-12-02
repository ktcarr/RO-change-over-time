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
    # Change in the cloud climatology over the equatorial Pacific (CESM2)

    Issue #3 (cloud feedback analysis). How the mean low, mid and high cloud
    fractions over the equatorial Pacific change under warming in CESM2's forced
    response (the ensemble mean of the 100 members), in the 40-year windows used for
    the RO fits (centered every 10 years, 1870-2080).

    - **Cloud fraction**: CAM's `CLDLOW`, `CLDMED`, `CLDHGH` (0-1): the fraction of
      the grid box covered by cloud at low (below ~700 hPa), mid (~400-700 hPa) and
      high (above ~400 hPa) levels, counting only the cloud within each band
      ("vertically integrated" over its levels): cloud at one level can lie under
      cloud at another, so the three don't add up to the total cover.
    - **Climatology**: the mean of each calendar month over the 40 years of a window,
      then averaged over June-December (when ENSO events grow and peak), and over
      5°S-5°N.
    - **Figure 1 (profiles)**: the climatology against longitude (120°E-80°W) in the
      1870, 2010 and 2080 windows; the vertical lines mark 150°W and 90°W.
    - **Figure 2 (change over time)**: the climatology averaged over 150°W-90°W
      (210-270°E, Niño 3's longitudes) minus its value in the 1870 window. The
      dashed magenta curve is the change in the zonal SST gradient $T_w - T_e$ (all
      months; $T_w$: 5°S-5°N, 150°E-170°W; $T_e$: 5°S-5°N, 120°W-80°W), multiplied by
      -0.05 K$^{-1}$ to share the axis: a weakening gradient plots as an increase.

    **Inputs** (under `DATA_FP/cesm/consolidated`): `cldfrac_forced.nc` (cloud
    fractions), `forced.nc` (SST).

    **Output**: `SAVE_FP/cloud_feedback/figs/cloud_climatology_profiles.pdf` (and `.png`),
    `SAVE_FP/cloud_feedback/figs/cloud_climatology_change.pdf` (and `.png`).

    Before this script, the figures came from the "Load cloud fraction" and
    "Timeseries" cells of `scripts/cesm2/alpha-over-time.py` (group meeting, Jul 17,
    slide 17). Same choices, except: $T_w$ is the paper's box (`src.constants.LONS_W`,
    150°E-170°W; the original used 140°E-170°W), and the last window is 2080 (the
    RO's; the original's cloud curves ran to 2090). Also: panels and curves are labeled
    "low", "mid", "high"; the profile panels share one y-axis label.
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
    ## plotting and plotting style
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## this project's modules: region boxes, data loading, regional averages
    import src.constants
    import src.data
    import src.indices

    ## saving figures, and the RO's windows
    import src.plot
    import src.ro

    ## older general utilities (axis limits, vertical lines)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return plt, src


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Settings
    """)
    return


@app.cell
def _(src):
    ## longitudes of the equatorial profile (degrees east)
    LONS_PROFILE = (120, 280)

    ## longitudes averaged for the change over time: 150°W-90°W (degrees east)
    LONS_EAST = (210, 270)

    ## calendar months averaged: June-December
    MONTHS = slice(6, 12)

    ## windows shown in the profiles; the first is the reference for the changes
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## one color per window, dark (early) to light (late), from cmocean's thermal
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## boxes of the zonal SST gradient T_w - T_e (degrees east): the paper's
    LONS_TW = src.constants.LONS_W
    LONS_TE = src.constants.LONS_E

    ## factor that puts the change in T_w - T_e (K) on the cloud fraction axis
    DTDX_SCALE = -0.05

    ## display names of the cloud fractions
    LABELS = dict(cldlow="low", cldmed="mid", cldhgh="high")

    ## one color per cloud level, dark (low) to light (high), from cmocean's dense_r
    LEVEL_COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )
    return (
        DTDX_SCALE,
        LABELS,
        LEVEL_COLORS,
        LONS_EAST,
        LONS_PROFILE,
        LONS_TE,
        LONS_TW,
        MONTHS,
        REF_YEAR,
        YEARS,
        YEAR_COLORS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cloud fraction climatology

    The windows and monthly means act on the EOF scores of the forced fields
    (`src.data.get_window_climatology`); the profile is then reconstructed from the
    patterns.
    """)
    return


@app.cell
def _(LONS_PROFILE, MONTHS, src):
    def get_profile(data):
        """
        Equatorial profile (5°S-5°N average) over LONS_PROFILE.

        Args:
            - data (xr.DataArray or xr.Dataset): data with latitude and longitude

        Returns:
            - profile (xr.DataArray or xr.Dataset): dims include longitude
        """
        return src.indices.get_eq_profile(data, lons=LONS_PROFILE)

    ## forced (ensemble-mean) cloud fractions: scores and patterns
    cloud_forced, _ = src.data.load_eofs(src.data.CLOUD_VARNAMES)

    ## monthly climatology in each window, as equatorial profiles,
    ## dims (year, month, longitude)
    cloud_clim = src.data.get_window_climatology(
        cloud_forced,
        fn=get_profile,
        window_size=src.ro.WINDOW_SIZE,
        stride=src.ro.STRIDE,
    )

    ## keep the windows of the RO fits (full windows up to LAST_YEAR)
    cloud_clim = cloud_clim.sel(year=slice(None, src.ro.LAST_YEAR))

    ## June-December mean, dims (year, longitude)
    cloud_clim = cloud_clim.sel(month=MONTHS).mean("month").load()
    return (cloud_clim,)


@app.cell
def _(LABELS, LONS_EAST, YEARS, YEAR_COLORS, cloud_clim, plt, src):
    ## one panel per cloud level, one curve per window
    _fig, _axs = plt.subplots(1, 3, figsize=(7.5, 2.5), layout="constrained")
    for _ax, _v in zip(_axs, src.data.CLOUD_VARNAMES):
        for _y in YEARS:
            _ax.plot(
                cloud_clim.longitude,
                cloud_clim[_v].sel(year=_y),
                c=YEAR_COLORS[_y],
                label=_y,
            )

        ## label each panel with its cloud level
        _ax.set_title(LABELS[_v])
        _ax.set_xlabel("Longitude (°E)")

    ## same y-limits in every panel; only the first is labeled
    src.utils.set_lims(_axs)
    for _ax in _axs[1:]:
        _ax.set_yticklabels([])

    ## y-label on the first panel, legend (windows) on the last
    _axs[0].set_ylabel("Cloud fraction")
    _axs[-1].legend()

    ## mark the longitudes averaged for the change over time
    src.utils.add_vticks(_axs, xticks=list(LONS_EAST), xlines=list(LONS_EAST))

    ## save
    src.plot.save_fig(
        _fig, "cloud_climatology_profiles", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Change over time

    Each cloud fraction averaged over 150°W-90°W, minus the 1870 window, and the
    scaled change in the zonal SST gradient $T_w - T_e$ (K; averaged over all months
    of each window).
    """)
    return


@app.cell
def _(LONS_EAST, REF_YEAR, cloud_clim):
    ## average over the eastern longitudes, dims (year,)
    cloud_east = cloud_clim.sel(longitude=slice(*LONS_EAST)).mean("longitude")

    ## change from the reference window
    cloud_change = cloud_east - cloud_east.sel(year=REF_YEAR)
    return (cloud_change,)


@app.cell
def _(LONS_TE, LONS_TW, REF_YEAR, src):
    def get_dTdx(data):
        """
        Zonal SST gradient: T_w minus T_e, each a 5°S-5°N box average.

        Args:
            - data (xr.DataArray or xr.Dataset): data with latitude and longitude

        Returns:
            - dTdx (xr.DataArray or xr.Dataset): western minus eastern average
        """
        return src.indices.get_eq_avg(data, LONS_TW) - src.indices.get_eq_avg(
            data, LONS_TE
        )

    ## forced (ensemble-mean) SST: scores and patterns
    sst_forced, _ = src.data.load_eofs(["sst"])

    ## monthly climatology of T_w - T_e in each window (K), dims (year, month)
    dTdx = src.data.get_window_climatology(
        sst_forced,
        fn=get_dTdx,
        window_size=src.ro.WINDOW_SIZE,
        stride=src.ro.STRIDE,
    )["sst"]

    ## mean over all months, windows up to LAST_YEAR
    dTdx = dTdx.sel(year=slice(None, src.ro.LAST_YEAR)).mean("month").load()

    ## change from the reference window (K)
    dTdx_change = dTdx - dTdx.sel(year=REF_YEAR)
    return (dTdx_change,)


@app.cell
def _(DTDX_SCALE, LABELS, LEVEL_COLORS, cloud_change, dTdx_change, plt, src):
    ## one curve per cloud level
    _fig, _ax = plt.subplots(figsize=(4, 3), layout="constrained")
    for _v in src.data.CLOUD_VARNAMES:
        _ax.plot(
            cloud_change.year, cloud_change[_v], c=LEVEL_COLORS[_v], label=LABELS[_v]
        )

    ## scaled change in the zonal SST gradient, in magenta to stand out from the
    ## cloud levels' colors ("magenta", not "m", which seaborn remaps to pink)
    _ax.plot(
        dTdx_change.year,
        DTDX_SCALE * dTdx_change,
        c="magenta",
        ls="--",
        label=rf"${DTDX_SCALE}\,\Delta(T_w-T_e)$",
    )

    ## zero line
    _ax.axhline(0, ls="--", c="k", lw=0.8)

    ## labels and legend
    _ax.set_ylabel("Change in cloud fraction")
    _ax.set_title("Change in climatology (Jun-Dec)")
    _ax.legend()

    ## save
    src.plot.save_fig(
        _fig, "cloud_climatology_change", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
