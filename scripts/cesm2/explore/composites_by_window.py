"""
El Niño and La Niña composites along the equator, by season and window (#13).

The leading EOF (eof_by_window.py) is linear, so it can't show the El Niño /
La Niña asymmetry that the skewness measures. Here each phase is composited
separately.

For each season (DJF, MAM, JJA, SON) and 40-year window (centred on 1870, 2010
and 2080):
    - samples: seasonal means of each member in each year of the window
      (100 x 40; 39 for DJF), of SST and SSH anomalies (ensemble mean removed)
      in the equatorial band (LATS_EQ, 5S-5N), 120E-80W
    - El Niño: the samples with Niño 3 SST anomaly in the top QUANTILE (10%)
      of the window; La Niña: those in the bottom QUANTILE. Equal sample sizes,
      so the composites compare like with like whatever the skewness
    - composites: mean equatorial profile (5S-5N average) of each phase

Figures, one column per season:
    - composite_profiles: El Niño red, minus La Niña blue (so that a symmetric
      ENSO gives overlapping lines), the mean state black; 2010 solid, 2080
      dashed (PLOT_YEARS; 1870 is computed but not drawn, for legibility)
    - composite_differences: the same rows, 2080 minus 2010
    - composite_rsst_total: the composites' total relative SST (the window's
      seasonal-mean SST plus the composite anomaly, minus the 15S-15N mean SST
      of the same samples, trop_sst.nc), El Niño red, La Niña blue (totals, not
      sign-flipped), the climatology's relative SST black; 2010 solid, 2080
      dashed
Rows:
    - row 1: SST composites (K)
    - row 2: the same divided by each composite's Niño 3 value: the shape,
      whatever the amplitude (1 in Niño 3 by construction)
    - row 3: SSH composites (cm)
    - row 4: the mean state: the window's seasonal-mean equatorial SST
      (ensemble mean) minus its average over the band, to show where the warm
      pool's edge sits (K)
Gray dashed lines mark Niño 3 (150W-90W).

Cache: the profiles, in CACHE_FP/structure/composites_by_window.nc (set
RECOMPUTE = True to rebuild).

Outputs, in SAVE_FP/structure/: composite_profiles.png/pdf,
composite_differences.png/pdf and composite_rsst_total.png/pdf.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; on a
compute node):
    python explore/composites_by_window.py
"""

import os
import pathlib

import matplotlib.pyplot as plt
import xarray as xr

import src.constants
import src.data
import src.plot

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## windows drawn in the figure (all YEARS are computed and cached)
PLOT_YEARS = [2010, 2080]

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## region: the equatorial band, 120E-80W (280E)
LATS = slice(*src.constants.LATS_EQ)
LONS = slice(120, 280)

## Niño 3 longitudes (degrees east)
NINO3_LONS = (210, 270)

## fraction of samples in each phase's composite
QUANTILE = 0.1

## colors of the phases and line styles of the windows drawn
PHASE_COLORS = dict(warm="tab:red", cold="tab:blue")
YEAR_LS = {2010: "-", 2080: "--"}

## output folder (under SAVE_FP) and cache subfolder (under CACHE_FP)
SUBDIR = "structure"
RECOMPUTE = False


def get_composites(fields, trop):
    """
    El Niño and La Niña composites of equatorial profiles, from the samples'
    Niño 3 SST anomalies.

    Args:
        - fields (xr.Dataset): "sst" (K) and "ssh" (cm) anomalies, dims
          (member, time, latitude, longitude), over the equatorial band
        - trop (xr.DataArray): 15S-15N mean SST anomaly (K) of the same
          samples, dims (member, time)

    Returns:
        - comp (xr.Dataset): "sst" and "ssh" profiles, dims (phase,
          longitude), and "trop" (the tropical-mean SST anomaly, dims
          (phase,)); phase "warm" (El Niño) and "cold" (La Niña)
    """

    ## equatorial profiles (average over the band's latitudes), dims (member,
    ## time, longitude)
    profiles = fields.mean("latitude")

    ## the tropical mean on the same samples (the seasons' times must match)
    trop = xr.align(trop, profiles, join="exact")[0]
    profiles["trop"] = trop

    ## Niño 3 SST anomaly of each sample (the band is 5S-5N already)
    nino3 = profiles["sst"].sel(longitude=slice(*NINO3_LONS)).mean("longitude")

    ## thresholds: the top and bottom QUANTILE of the samples
    upper = nino3.quantile(1 - QUANTILE, dim=["member", "time"])
    lower = nino3.quantile(QUANTILE, dim=["member", "time"])

    ## composites: mean over the samples beyond each threshold
    warm = profiles.where(nino3 >= upper).mean(["member", "time"])
    cold = profiles.where(nino3 <= lower).mean(["member", "time"])

    ## one dataset with a phase dimension
    comp = xr.concat([warm, cold], dim="phase").assign_coords(phase=["warm", "cold"])
    comp = comp.drop_vars("quantile", errors="ignore")

    return comp


def get_mean_profile(forced, year, start_month):
    """
    Seasonal-mean equatorial SST of the ensemble mean in one window.

    Args:
        - forced (xr.Dataset): ensemble-mean SST scores and patterns over the
          band (src.data.load_eofs_domain)
        - year (int): window centre
        - start_month (int): first month of the season

    Returns:
        - profile (xr.DataArray): SST (degC), dims (longitude,)
    """

    ## seasonal means in the window, then the mean over its years
    sst = src.data.get_season_window_fields(
        forced, ["sst"], year, start_month, WINDOW_SIZE
    )["sst"]
    sst = sst.mean("time")

    ## equatorial profile (average over the band's latitudes)
    profile = sst.mean("latitude")

    return profile


def load_trop_sst():
    """
    15S-15N mean SST of each member (trop_sst.nc): the ensemble mean and the
    anomalies from it.

    Returns:
        - trop_forced (xr.DataArray): ensemble mean (degC), dims (time,)
        - trop_anom (xr.DataArray): anomalies (K), dims (member, time)
    """

    ## total, per member, monthly
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "trop_sst.nc")
    trop = xr.open_dataset(fp)["trop_sst_15"].load()

    ## ensemble mean and anomalies
    trop_forced = trop.mean("member")
    trop_anom = trop - trop_forced

    return trop_forced, trop_anom


def compute_profiles():
    """
    Composites and mean-state profiles for every season and window.

    Returns:
        - profiles (xr.Dataset): "sst" and "ssh" composites (dims (season,
          year, phase, longitude)), "trop" (the composites' tropical-mean SST
          anomaly, dims (season, year, phase)), "sst_clim" (the window's
          seasonal-mean SST, dims (season, year, longitude)) and "trop_clim"
          (its tropical mean, dims (season, year))
    """

    ## SST and SSH scores, with patterns over the equatorial band
    forced, anom = src.data.load_eofs_domain(["sst", "ssh"], LATS, LONS)

    ## 15S-15N mean SST: ensemble mean and anomalies
    trop_forced, trop_anom = load_trop_sst()

    ## loop over seasons and windows
    by_season = []
    for season, start_month in SEASONS.items():
        by_year = []
        for year in YEARS:

            ## seasonal-mean anomaly fields in this window
            fields = src.data.get_season_window_fields(
                anom, ["sst", "ssh"], year, start_month, WINDOW_SIZE
            )

            ## the tropical-mean anomaly of the same seasons
            trop = src.data.get_season(
                src.data.get_window(trop_anom, year, WINDOW_SIZE), start_month
            )

            ## composites
            comp = get_composites(fields, trop)

            ## the mean state: equatorial SST and its tropical mean
            comp["sst_clim"] = get_mean_profile(forced, year, start_month)

            ## tropical mean: seasonal means in the window, then their mean
            trop_clim = src.data.get_window(trop_forced, year, WINDOW_SIZE)
            comp["trop_clim"] = src.data.get_season(trop_clim, start_month).mean()

            ## label the window
            by_year.append(comp.expand_dims(year=[year]))

        ## stack the windows, then label the season
        by_season.append(xr.concat(by_year, dim="year").expand_dims(season=[season]))

    ## stack the seasons
    profiles = xr.concat(by_season, dim="season")

    return profiles


def get_rows(profiles):
    """
    The four rows of the figures: SST, SST shape, SSH and mean SST.

    Args:
        - profiles (xr.Dataset): output of compute_profiles

    Returns:
        - rows (list of tuple): (data, y label) per row; the composites (dims
          (season, year, phase, longitude)) with La Niña's sign flipped, so
          symmetric phases overlap, and the mean state (no phase dim)
    """

    ## each composite's Niño 3 SST, for the shape row
    nino3 = profiles["sst"].sel(longitude=slice(*NINO3_LONS)).mean("longitude")

    ## mean state: equatorial SST minus its average along the band
    sst_mean = profiles["sst_clim"] - profiles["sst_clim"].mean("longitude")

    ## -La Niña so symmetric phases overlap
    sign = xr.DataArray([1.0, -1.0], dims="phase", coords={"phase": ["warm", "cold"]})

    ## the four rows
    rows = [
        (sign * profiles["sst"], "SST (K)"),
        (profiles["sst"] / nino3, "SST / Niño 3 SST"),
        (sign * profiles["ssh"], "SSH (cm)"),
        (sst_mean, "mean SST\nminus band mean (K)"),
    ]

    return rows


def draw_panel(ax, d, ls):
    """
    Draw one window's (or one difference's) lines in a panel: El Niño red,
    -La Niña blue, or the mean state black.

    Args:
        - ax (matplotlib.axes.Axes): the panel
        - d (xr.DataArray): dims (phase, longitude) or (longitude,)
        - ls (str): line style

    Returns:
        - None
    """

    ## composites: one line per phase
    if "phase" in d.dims:
        for phase in ["warm", "cold"]:
            ax.plot(d.longitude, d.sel(phase=phase), color=PHASE_COLORS[phase], ls=ls)

    ## mean state: one line
    else:
        ax.plot(d.longitude, d, color="k", ls=ls)


def finish_axes(axs, nrows):
    """
    Guide lines and labels on every panel of a rows x seasons grid.

    Args:
        - axs (np.ndarray of matplotlib.axes.Axes): dims (row, season)
        - nrows (int): number of rows

    Returns:
        - None
    """

    ## loop over panels
    for i in range(nrows):
        for j, season in enumerate(SEASONS):
            ax = axs[i, j]

            ## Niño 3 bounds and zero line
            for lon in NINO3_LONS:
                ax.axvline(lon, color="gray", lw=0.5, ls="--")
            ax.axhline(0, color="gray", lw=0.5)

            ## season titles on top, x labels on the bottom row
            if i == 0:
                ax.set_title(season)
            if i == nrows - 1:
                ax.set_xlabel("Longitude (°E)")


def plot_profiles(profiles):
    """
    Composite profiles (rows: SST, SST shape, SSH, mean SST): El Niño red,
    -La Niña blue, mean state black; 2010 solid, 2080 dashed. Saved under
    SAVE_FP/SUBDIR.

    Args:
        - profiles (xr.Dataset): output of compute_profiles

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows of data and labels
    rows = get_rows(profiles)

    ## rows as above, one column per season
    fig, axs = plt.subplots(
        len(rows), len(SEASONS), figsize=(9, 8), sharex=True, sharey="row"
    )

    ## loop over panels: each window in its line style
    for i, (data, ylabel) in enumerate(rows):
        axs[i, 0].set_ylabel(ylabel)
        for j, season in enumerate(SEASONS):
            for year in PLOT_YEARS:
                draw_panel(axs[i, j], data.sel(season=season, year=year), YEAR_LS[year])

    ## guide lines, titles, x labels
    finish_axes(axs, len(rows))

    ## legend: phases by color, windows by line style
    handles = []
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["warm"], label="El Niño"))
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["cold"], label="−La Niña"))

    ## windows by line style (gray, so they are not read as a black curve)
    for year in PLOT_YEARS:
        handles.append(
            plt.Line2D([], [], color="0.5", ls=YEAR_LS[year], label=str(year))
        )
    axs[0, 0].legend(handles=handles, fontsize=6, frameon=False)

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, "composite_profiles", subdir=SUBDIR, png=True)

    return fig


def plot_differences(profiles, early=2010, late=2080):
    """
    The change in each row of the composite figure between two windows (late
    minus early): El Niño red, -La Niña blue, mean state black. Saved under
    SAVE_FP/SUBDIR.

    Args:
        - profiles (xr.Dataset): output of compute_profiles
        - early (int): earlier window centre
        - late (int): later window centre

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows of data and labels
    rows = get_rows(profiles)

    ## rows as above, one column per season
    fig, axs = plt.subplots(
        len(rows), len(SEASONS), figsize=(9, 8), sharex=True, sharey="row"
    )

    ## loop over panels: late minus early
    for i, (data, ylabel) in enumerate(rows):
        axs[i, 0].set_ylabel(f"Δ {ylabel}")
        for j, season in enumerate(SEASONS):
            d = data.sel(season=season)
            draw_panel(axs[i, j], d.sel(year=late) - d.sel(year=early), "-")

    ## guide lines, titles, x labels
    finish_axes(axs, len(rows))

    ## legend: phases by color
    handles = []
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["warm"], label="El Niño"))
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["cold"], label="−La Niña"))

    ## the mean state in black
    handles.append(plt.Line2D([], [], color="k", label="mean state"))
    axs[0, 0].legend(
        handles=handles,
        fontsize=6,
        frameon=False,
        title=f"{late} − {early}",
        title_fontsize=6,
    )

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, "composite_differences", subdir=SUBDIR, png=True)

    return fig


def plot_rsst_total(profiles):
    """
    Total relative SST of the composites (climatology plus composite anomaly,
    minus the 15S-15N mean SST of the same samples): El Niño red, La Niña blue
    (not sign-flipped: totals), climatology black; 2010 solid, 2080 dashed.
    Saved under SAVE_FP/SUBDIR.

    Args:
        - profiles (xr.Dataset): output of compute_profiles

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## relative SST of the climatology, dims (season, year, longitude)
    rsst_clim = profiles["sst_clim"] - profiles["trop_clim"]

    ## relative SST of the composites: climatology plus anomaly, minus the
    ## tropical mean of the same samples (its climatology plus anomaly)
    rsst_comp = rsst_clim + profiles["sst"] - profiles["trop"]

    ## one row, one column per season
    fig, axs = plt.subplots(1, len(SEASONS), figsize=(9, 2.8), sharey=True)

    ## loop over seasons and windows
    for j, season in enumerate(SEASONS):
        ax = axs[j]
        for year in PLOT_YEARS:
            ls = YEAR_LS[year]

            ## composites, then the climatology
            draw_panel(ax, rsst_comp.sel(season=season, year=year), ls)
            draw_panel(ax, rsst_clim.sel(season=season, year=year), ls)

        ## Niño 3 bounds and zero line (zero: the tropical mean)
        for lon in NINO3_LONS:
            ax.axvline(lon, color="gray", lw=0.5, ls="--")
        ax.axhline(0, color="gray", lw=0.5)

        ## labels
        ax.set_title(season)
        ax.set_xlabel("Longitude (°E)")
    axs[0].set_ylabel("relative SST (K)")

    ## legend: phases by color, windows by line style
    handles = []
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["warm"], label="El Niño"))
    handles.append(plt.Line2D([], [], color=PHASE_COLORS["cold"], label="La Niña"))

    ## the climatology in black
    handles.append(plt.Line2D([], [], color="k", label="climatology"))

    ## windows by line style (gray, so they are not read as a black curve)
    for year in PLOT_YEARS:
        handles.append(
            plt.Line2D([], [], color="0.5", ls=YEAR_LS[year], label=str(year))
        )
    axs[0].legend(handles=handles, fontsize=6, frameon=False)

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, "composite_rsst_total", subdir=SUBDIR, png=True)

    return fig


if __name__ == "__main__":

    ## composites for every season and window (cached)
    fp = src.data.get_cache_fp(SUBDIR, "composites_by_window.nc")
    profiles = src.data.load_or_compute(fp, compute_profiles, recompute=RECOMPUTE)

    ## composites in 2010 and 2080, and their change
    plot_profiles(profiles)
    plot_differences(profiles)

    ## total relative SST of the composites
    plot_rsst_total(profiles)
