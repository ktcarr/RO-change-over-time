"""
ENSO's spatial structure by season and window (#13): the leading EOF of
tropical Pacific SST anomalies, and the SSH pattern that goes with it.

For each season (DJF, MAM, JJA, SON) and 40-year window (centred on 1870, 2010
and 2080):
    - SST: seasonal means of SST anomalies (ensemble mean removed) over
      120E-80W, 10S-10N, pooled over the 100 members and the years of the
      window; leading EOF by SVD with sqrt(cos(latitude)) weights. The pattern
      is shown as the regression of SST (unweighted) on the standardized PC
      (K per standard deviation of the PC), with the sign chosen so that the
      Niño 3 average is positive (El Niño)
    - SSH: the regression of SSH anomalies (same seasons, members and years)
      on the same standardized PC (cm per standard deviation)

Figure (eof_profiles): equatorial zonal profiles (5S-5N average) of the SST
pattern (top) and the SSH pattern (bottom), the three windows overlaid, one
column per season (DJF first). Gray lines mark Niño 3 (150W-90W). The legend
gives each window's explained variance in DJF.

Cache: the patterns and explained variances, in
CACHE_FP/structure/eof_by_window.nc (set RECOMPUTE = True to rebuild), for
later maps.

Outputs, in SAVE_FP/structure/: eof_profiles.png/pdf.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; on a
compute node):
    python explore/eof_by_window.py
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.constants
import src.data
import src.indices
import src.plot
import src.stats
import src.utils

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## EOF domain: 120E-80W (280E), 10S-10N
EOF_LATS = slice(-10, 10)
EOF_LONS = slice(120, 280)

## Niño 3 longitudes (degrees east), for the sign convention and the plot
NINO3_LONS = (210, 270)

## colors of the windows
COLORS = {1870: "tab:blue", 2010: "tab:orange", 2080: "tab:red"}

## output folder (under SAVE_FP) and cache subfolder (under CACHE_FP)
SUBDIR = "structure"
RECOMPUTE = False


def load_fields():
    """
    SST and SSH anomalies (ensemble mean removed) over the EOF domain, as EOF
    scores and patterns cut to the domain (not yet reconstructed).

    Returns:
        - anom (xr.Dataset): "sst" and "ssh" scores, dims (member, time, mode),
          and patterns "sst_comp", "ssh_comp", dims (mode, latitude, longitude)
          over the domain
    """

    ## consolidated (EOF-compressed) fields; the forced part isn't needed
    _, anom = src.data.load_eofs(["sst", "ssh"])

    ## cut the patterns to the domain: the reconstruction is then only there
    domain = dict(latitude=EOF_LATS, longitude=EOF_LONS)
    for name in ["sst_comp", "ssh_comp"]:
        anom[name] = anom[name].sel(domain)

    ## drop the patterns' grid outside the domain (now all NaN coordinates)
    anom = anom.sel(domain)

    return anom


def get_season_fields(anom, year, start_month):
    """
    Seasonal-mean SST and SSH anomaly fields in one window.

    The seasonal means are taken of the EOF scores, then the fields are
    reconstructed: the reconstruction is linear, so this equals the seasonal
    means of the fields, and it is 3 times cheaper.

    Args:
        - anom (xr.Dataset): scores and patterns (load_fields)
        - year (int): window centre (src.data.get_window)
        - start_month (int): first month of the season (12 for DJF, ...)

    Returns:
        - fields (xr.Dataset): "sst" (K) and "ssh" (CESM units), dims (member,
          time, latitude, longitude), one value per full season in the window
    """

    ## scores in the window (January of year - 20 to December of year + 19)
    scores = src.data.get_window(anom[["sst", "ssh"]], year, WINDOW_SIZE)

    ## 3-month means of the chosen season, full seasons only
    scores = src.data.get_season(scores, start_month)

    ## put the patterns back, then reconstruct the fields
    eofs = xr.merge([scores, anom[["sst_comp", "ssh_comp"]]])
    fields = src.data.reconstruct_field(eofs).load()

    return fields


def get_leading_eof(sst, ssh):
    """
    Leading EOF of SST anomalies (src.stats.get_leading_eof) and the
    regressions of SST and SSH on its standardized PC.

    Args:
        - sst (xr.DataArray): SST anomalies (K), dims (member, time, latitude,
          longitude)
        - ssh (xr.DataArray): SSH anomalies, same dims and samples

    Returns:
        - result (xr.Dataset): "sst_pattern" (K per standard deviation of the
          PC) and "ssh_pattern" (SSH units per standard deviation), dims
          (latitude, longitude), and "frac_var" (fraction of the weighted SST
          variance explained by the EOF), dims ()
    """

    ## standardized PC (dims (member, time)) and explained variance
    pc, frac_var = src.stats.get_leading_eof(sst, sample_dims=("member", "time"))

    ## departures from the mean over the samples (near zero already)
    sst_dev = sst - sst.mean(["member", "time"])
    ssh_dev = ssh - ssh.mean(["member", "time"])

    ## regression on the PC: mean over samples of departure * PC (the PC is
    ## standardized, so this is the change per standard deviation of the PC)
    sst_pattern = (sst_dev * pc).mean(["member", "time"])
    ssh_pattern = (ssh_dev * pc).mean(["member", "time"])

    ## sign: El Niño (positive Niño 3 SST)
    nino3_avg = src.utils.spatial_avg(
        sst_pattern.sel(latitude=slice(-5, 5), longitude=slice(*NINO3_LONS))
    )
    if nino3_avg < 0:
        sign = -1.0
    else:
        sign = 1.0

    ## one dataset
    result = xr.Dataset(
        dict(
            sst_pattern=sign * sst_pattern,
            ssh_pattern=sign * ssh_pattern,
            frac_var=frac_var,
        )
    )

    return result


def compute_eofs():
    """
    Leading SST EOF and the SSH regression for every season and window.

    Returns:
        - eofs (xr.Dataset): "sst_pattern", "ssh_pattern" (dims (season, year,
          latitude, longitude)) and "frac_var" (dims (season, year))
    """

    ## SST and SSH scores and patterns over the domain
    anom = load_fields()

    ## loop over seasons and windows
    by_season = []
    for season, start_month in SEASONS.items():
        by_year = []
        for year in YEARS:

            ## seasonal-mean fields in this window
            fields = get_season_fields(anom, year, start_month)

            ## leading EOF and regressions
            result = get_leading_eof(fields["sst"], fields["ssh"])
            by_year.append(result.expand_dims(year=[year]))

        ## stack the windows, then label the season
        by_season.append(xr.concat(by_year, dim="year").expand_dims(season=[season]))

    ## stack the seasons
    eofs = xr.concat(by_season, dim="season")

    return eofs


def plot_profiles(eofs):
    """
    Equatorial zonal profiles (LATS_EQ average) of the SST and SSH patterns,
    windows overlaid, one column per season; saved under SAVE_FP/SUBDIR.

    Args:
        - eofs (xr.Dataset): output of compute_eofs

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## equatorial profiles over the domain's longitudes, dims (season, year,
    ## longitude)
    profiles = src.indices.get_eq_profile(eofs, lons=(EOF_LONS.start, EOF_LONS.stop))

    ## rows: SST, SSH; columns: seasons
    fig, axs = plt.subplots(
        2, len(SEASONS), figsize=(9, 4.5), sharex=True, sharey="row"
    )

    ## loop over panels
    for j, season in enumerate(SEASONS):
        for i, (name, ylabel) in enumerate(
            [("sst_pattern", "SST (K)"), ("ssh_pattern", "SSH (cm)")]
        ):
            ax = axs[i, j]

            ## one line per window
            for year in YEARS:
                p = profiles[name].sel(season=season, year=year)
                frac = 100 * eofs["frac_var"].sel(season=season, year=year).item()
                ax.plot(
                    p.longitude,
                    p,
                    color=COLORS[year],
                    label=f"{year} ({frac:.0f}%)",
                )

            ## Niño 3 bounds and zero line
            for lon in NINO3_LONS:
                ax.axvline(lon, color="gray", lw=0.5, ls="--")
            ax.axhline(0, color="gray", lw=0.5)

            ## labels
            if i == 0:
                ax.set_title(season)
                ax.legend(fontsize=6, title="EV", title_fontsize=6, frameon=False)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Longitude (°E)")

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, "eof_profiles", subdir=SUBDIR, png=True)

    return fig


if __name__ == "__main__":

    ## patterns for every season and window (cached)
    fp = src.data.get_cache_fp(SUBDIR, "eof_by_window.nc")
    eofs = src.data.load_or_compute(fp, compute_eofs, recompute=RECOMPUTE)

    ## zonal profiles along the equator
    plot_profiles(eofs)
