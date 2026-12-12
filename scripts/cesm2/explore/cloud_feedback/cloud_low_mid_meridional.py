"""
Low and mid cloud by latitude after 2010 (#24, exploring Figure A): columns 1-2
of cloud_low_mid_post2010.py, with Niño 3's longitudes averaged and latitude
kept. Along the equator, low cloud's climatology changes most in the far east but
its response to T changes most further west; does the meridional structure
explain the mismatch?

One row per cloud (low, mid), all in OND, windows 2010 (1990-2029, solid) and
2080 (2060-2099, dashed), mean over 150°W-90°W at each latitude:
    1. the cloud fraction's climatology: the ensemble mean averaged over the
       window's OND months (%)
    2. beta_1, the cloud's linear response to the Niño 3 T (% K^-1, positive:
       more cloud over a warm Niño 3), fitted at each latitude on the Niño 3 T
       as the case's alpha is (src.ro_cases.fit_case_alpha), as
       src.ro_cases.get_cloud_alpha_profile does at each longitude
Gray lines: Niño 3's edges (5°S, 5°N).

Outputs, in SAVE_FP/cloud_feedback/figs/: cloud_low_mid_meridional (pdf/png),
and cloud_low_mid_meridional.txt (both columns at every latitude, and their
5°S-5°N means, cos-latitude weighted, to compare with the Niño 3 values in
cloud_low_mid_post2010.txt).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python explore/cloud_feedback/cloud_low_mid_meridional.py [--case ac1_alphaTc]
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot
import xarray as xr

import src.data
import src.plot
import src.ro
import src.ro_cases
import src.utils

## the windows compared, with their line styles (as cloud_low_mid_post2010.py)
YEAR_STYLES = {2010: "-", 2080: "--"}
YEARS = list(YEAR_STYLES)

## the season (as cloud_low_mid_post2010.py)
SEASON = "OND"
SEASON_MONTHS = [10, 11, 12]

## the rows: cloud variable -> (label, color)
CLOUDS = dict(cldlow=("Low", "C0"), cldmed=("Mid", "C1"))

## longitudes averaged (Niño 3's, degrees east), latitudes shown, and Niño 3's
## latitude edges (degrees north)
NINO3_LONS = (210, 270)
LATS = (-20, 20)
NINO3_LATS = (-5, 5)

## output folder under SAVE_FP, as the other cloud feedback scripts
SUBDIR = "cloud_feedback/figs"
NAME = "cloud_low_mid_meridional"


def get_lat_profile(x):
    """
    The mean over Niño 3's longitudes at each latitude.

    Args:
        - x (xr.DataArray or xr.Dataset): dims (..., latitude, longitude)

    Returns:
        - profile (xr.DataArray or xr.Dataset): dims (..., latitude)
    """

    ## the box, then its zonal mean (equal weights along a latitude circle)
    box = x.sel(latitude=slice(*LATS), longitude=slice(*NINO3_LONS))
    profile = box.mean("longitude")

    return profile


def load_clim_profiles(forced):
    """
    Column 1: the ensemble-mean cloud fractions at each latitude, averaged over
    each window's SEASON months.

    Args:
        - forced (xr.Dataset): the ensemble mean's EOF scores and patterns
          (src.data.load_eofs)

    Returns:
        - clim (xr.Dataset): CLOUDS variables (%), dims (year, latitude)
    """

    ## the profiles, dims (time, latitude), as a percentage
    clim = src.utils.reconstruct_wrapper(forced, fn=get_lat_profile)
    clim = 100 * clim[list(CLOUDS)]

    ## each window's mean over the season's months
    means = []
    for year in YEARS:
        window = src.data.get_window(clim, year, window_size=src.ro.WINDOW_SIZE)
        in_season = window.time.dt.month.isin(SEASON_MONTHS)
        means.append(window.sel(time=in_season).mean("time"))
    clim = xr.concat(means, dim=xr.DataArray(YEARS, dims="year"))

    return clim


def get_beta_profiles(tag, anom):
    """
    Column 2: each cloud's linear response to the Niño 3 T at each latitude,
    fitted as the case's alpha.

    Args:
        - tag (str): the RO case
        - anom (xr.Dataset): the anomalies' EOF scores and patterns
          (src.data.load_eofs)

    Returns:
        - beta (xr.Dataset): CLOUDS variables, beta_1 (% K^-1), SEASON means,
          dims (year, latitude)
    """

    ## the case's settings, and its folder (running the case if needed)
    case = src.ro_cases.CASES[tag]
    case_dir = src.ro_cases.ensure_case(tag)

    ## its T (non-dimensional) in the windows, and the fits' seasonal coordinate
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    data = data.sel(year=YEARS)
    cycle = xr.open_dataset(f"{case_dir}/fits.nc")["cycle"].load()

    ## cloud anomalies (%) at each latitude, cut into the RO's windows, dims
    ## (member, year, time, latitude)
    clouds = 100 * src.utils.reconstruct_wrapper(anom, fn=get_lat_profile)
    clouds = src.utils.get_windowed(
        clouds, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    clouds = clouds.sel(year=YEARS).load()

    ## one cloud and latitude at a time (the fit takes (member, year, time))
    beta = xr.Dataset()
    for name in CLOUDS:
        fits = []
        for lat in clouds.latitude.values:

            ## centered as the case centers its fluxes
            C = clouds[name].sel(latitude=lat, drop=True)
            C = src.ro_cases.center_like_case(C, case)
            C = C.transpose("member", "year", "time")

            ## the response is minus the fit (fit_case_alpha's alpha damps T)
            fit = -src.ro_cases.fit_case_alpha(case, data, C, cycle=cycle)
            fits.append(fit.sel(param="T1", drop=True))

        ## stacked along latitude; the linear term is already per kelvin (no
        ## factor of T_scale, as get_cloud_alpha_profile's T1)
        beta[name] = xr.concat(fits, dim=clouds.latitude)

    ## the season's mean
    beta = src.ro.get_month_mean(beta, SEASON_MONTHS)

    return beta


def plot_profiles(ax, profiles, color):
    """
    A profile in the two windows: 2010 solid, 2080 dashed.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - profiles (xr.DataArray): dims (year, latitude)
        - color (str): line color

    Returns:
        - None
    """

    ## one line per window
    for year, ls in YEAR_STYLES.items():
        x = profiles.sel(year=year)
        ax.plot(x.latitude, x, c=color, ls=ls, lw=1.5, label=str(year))

    ## zero, and Niño 3's edges
    ax.axhline(0, c="k", lw=0.5)
    for lat in NINO3_LATS:
        ax.axvline(lat, c="gray", lw=0.8)

    ## ticks
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.tick_params(labelsize=9)

    return None


def plot_figure(clim, beta):
    """
    The figure: a row per cloud, climatology and beta_1 by latitude.

    Args:
        - clim (xr.Dataset): from load_clim_profiles
        - beta (xr.Dataset): from get_beta_profiles

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: clouds; columns: climatology, beta_1
    fig, axs = plt.subplots(
        len(CLOUDS), 2, figsize=(6, 5), sharex=True, layout="constrained"
    )

    ## one row per cloud
    for i, (name, (label, color)) in enumerate(CLOUDS.items()):

        ## 1. climatology
        plot_profiles(axs[i, 0], clim[name], color)
        axs[i, 0].set_ylabel(f"{label} cloud (%)", fontsize=10)

        ## 2. beta_1
        plot_profiles(axs[i, 1], beta[name], color)
        axs[i, 1].set_ylabel(r"$\beta_1$ (% K$^{-1}$)", fontsize=10)

    ## titles
    axs[0, 0].set_title(f"Climatology, {SEASON}, 150°W–90°W", fontsize=10)
    axs[0, 1].set_title(rf"Response $\beta_1$, {SEASON}, 150°W–90°W", fontsize=10)

    ## x labels, and one legend for the line styles
    for ax in axs[-1]:
        ax.set_xlabel("Latitude (°N)", fontsize=10)
    axs[0, 0].legend(fontsize=8, frameon=False, handlelength=1.5)

    return fig


def write_table(clim, beta, tag, path):
    """
    Write both columns at every latitude, and their Niño 3 means, to a text
    file, and print them.

    Args:
        - clim, beta: as for plot_figure
        - tag (str): the RO case
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [
        f"RO case {tag} (beta's fit), {SEASON}, mean over 150°W-90°W: climatology "
        "(%) and beta_1 (% K^-1) by latitude.",
        "cloud   lat    clim 2010   2080    beta_1 2010   2080",
    ]

    ## one cloud at a time
    for name in CLOUDS:

        ## every grid point
        for lat in clim.latitude.values:
            c = clim[name].sel(latitude=lat)
            b = beta[name].sel(latitude=lat)

            ## one line per latitude
            lines.append(
                f"{name:8s}{lat:6.2f}{float(c.sel(year=YEARS[0])):8.2f}"
                f"{float(c.sel(year=YEARS[1])):8.2f}"
                f"  {float(b.sel(year=YEARS[0])):10.2f}"
                f"{float(b.sel(year=YEARS[1])):8.2f}"
            )

        ## Niño 3's latitudes, cos-latitude weighted
        means = []
        for x in [clim[name], beta[name]]:
            band = x.sel(latitude=slice(*NINO3_LATS))
            weights = np.cos(np.deg2rad(band.latitude))
            means.append(band.weighted(weights).mean("latitude"))
        c, b = means

        ## one line for the band
        lines.append(
            f"{name:8s}5S-5N{float(c.sel(year=YEARS[0])):7.2f}"
            f"{float(c.sel(year=YEARS[1])):8.2f}"
            f"  {float(b.sel(year=YEARS[0])):10.2f}"
            f"{float(b.sel(year=YEARS[1])):8.2f}"
        )

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## the case whose alpha fit beta uses, from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", default="ac1_alphaTc", choices=list(src.ro_cases.CASES)
    )
    tag = parser.parse_args().case

    ## the clouds' EOF scores and patterns, and the two columns
    forced, anom = src.data.load_eofs(list(CLOUDS))
    clim = load_clim_profiles(forced)
    beta = get_beta_profiles(tag, anom)

    ## the figure
    ro_tools.plot.set_plot_style()
    fig = plot_figure(clim, beta)
    src.plot.save_fig(fig, NAME, subdir=SUBDIR, png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/{SUBDIR}"
    write_table(clim, beta, tag, f"{out_dir}/{NAME}.txt")
