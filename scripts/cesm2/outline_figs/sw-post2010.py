"""
Outline figure: what changes the shortwave cloud feedback after 2010, the
source of the RO's variance drop (#24, Figure A), for one RO case.

sw-post2010, four panels:
    (i) alpha*_1, the linear coefficient of the shortwave cloud feedback
        (yr^-1, positive damps T), by calendar month: its change from the 2010
        window (1990-2029) to the 2080 window (2060-2099), for alpha* and its
        low and mid cloud parts (src.ro_cases.get_cloud_alpha, fitted as the
        case's alpha). As alpha-cloud-all's 1870 -> 2010 column (alpha-cloud.py).
    (ii) DJF means over Niño 3 of the relative SST (x: Niño 3 SST minus the
        15°S-15°N mean SST, total, so the forced change is included; K)
        against the net surface shortwave anomaly (y: ensemble mean removed,
        positive into the ocean; W m^-2), in the 2010 and 2080 windows side by
        side. Each point is one member's DJF in one year of the window (100
        members x 39 full DJFs); black dots, joined, are the mean of y in bins
        of x (2010's are repeated on the 2080 panel, dashed, in 2010's color);
        gray lines mark zero; the dashed vertical line is the window's mean
        relative SST, i.e. where on the curve the climate sits.
    (iii) alpha*_1 along the equator (5°S-5°N mean at each longitude,
        120°E-80°W), total and low/mid cloud parts, in 2010 (solid) and 2080
        (dashed), October-December mean (src.ro_cases.get_cloud_alpha_profile:
        each longitude's swcre fitted on the Niño 3 T as the case's alpha,
        split into clouds with k fitted at that longitude). Niño 3's edges in
        gray.
    (iv) beta_mid, mid cloud's linear response to the Niño 3 T (% K^-1,
        positive: more mid cloud over a warm Niño 3), along the equator in
        2010 and 2080, October-December mean, from the same fit.
    The profiles' season, OND, is where the change in alpha lowers the DJF
    variance most after 2010 (ro-seasonal.py).

Outputs, in SAVE_FP/outline/<case>/: sw-post2010 (pdf/png) and
sw-post2010.txt (panel (i)'s June-December means, to compare with
alpha-cloud.txt's 2010-2080 column; each window's mean relative SST; and the
Niño 3 means of (iii)-(iv)).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 3
minutes, plus ~4 to run the case if it isn't saved:
    python outline_figs/sw-post2010.py [--case ac1_alphaTc]
"""

import argparse
import calendar
import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot
import xarray as xr

import src.data
import src.plot
import src.ro
import src.ro_cases
import src.stats

## the windows compared: the start and end of the post-2010 period
MID_YEAR = 2010
END_YEAR = 2080

## the lines of panel (i): name in get_cloud_alpha -> (label, line style), as
## alpha-cloud.py's paper figure (C0-C9: ro_tools.plot.set_plot_style's palette)
PARTS = dict(
    total=(r"$\alpha^*$", dict(c="k", lw=2)),
    cldlow=("Low", dict(c="C0", lw=1.5)),
    cldmed=("Mid", dict(c="C1", lw=1.5)),
)

## the season of panel (i)'s table, as alpha-cloud.py
SEASON = "Jun-Dec"
SEASON_MONTHS = list(range(6, 13))

## the season of the profiles, (iii)-(iv): where the change in alpha lowers the
## DJF variance most after 2010 (ro-seasonal.txt for ac1_alphaTc: -0.92 K^2 in
## OND, -0.88 in NDJ, -0.62 in DJF); Jun-Dec is where alpha raised it before
PROFILE_SEASON = "OND"
PROFILE_MONTHS = [10, 11, 12]

## panel (ii): the flux on the y axis (src.data.load_F; "swcre" for the cloud
## effect alone), and the tropical-mean SST subtracted from Niño 3's
SW_FLUX = "fsns"
TROP_SST = "trop_sst_15"

## DJF: the season starting in December (src.data.get_season)
DJF_START = 12

## bins of relative SST (K) for the binned means, and the fewest points a bin
## needs for its mean to be drawn
RSST_BINS = np.arange(-4.25, 2.75, 0.5)
MIN_BIN_COUNT = 20

## window length (months), as the RO's
WINDOW_SIZE = src.ro.WINDOW_SIZE

## Niño 3's longitudes (degrees east), marked in (iii)-(iv) and averaged in
## the table
NINO3_LONS = (210, 270)

## line styles of the windows in (iii)-(iv)
YEAR_STYLES = {MID_YEAR: "-", END_YEAR: "--"}

## the windows' colors in panel (ii) (C0, C1 are taken by low and mid cloud)
YEAR_COLORS = {MID_YEAR: "C2", END_YEAR: "C3"}


def load_nino3_rsst():
    """
    Monthly Niño 3 relative SST: Niño 3 SST minus the tropical-mean SST, both
    totals (ensemble mean included).

    Returns:
        - rsst (xr.DataArray): K, dims (member, time), 1850-2100
    """

    ## Niño 3 SST (total), to December 2100 as the other data
    fp = os.path.join(os.environ["DATA_FP"], "cesm", "Th.nc")
    T3 = xr.open_dataset(fp)["T_3"].sel(time=slice(None, "2100-12"))

    ## the 15°S-15°N mean SST (all longitudes, ocean only)
    fp = os.path.join(os.environ["DATA_FP"], "cesm", "trop_sst.nc")
    trop = xr.open_dataset(fp)[TROP_SST]

    ## relative SST
    rsst = T3 - trop

    return rsst


def get_window_djf(x, year):
    """
    DJF means in one window, flattened over members and years.

    Args:
        - x (xr.DataArray): monthly data, dims (member, time)
        - year (int): window center (src.data.get_window)

    Returns:
        - x_djf (np.ndarray): 1-D, one value per member and full DJF
    """

    ## the window's months, then the DJF means (seasons cut by the window
    ## are dropped)
    window = src.data.get_window(x, year, window_size=WINDOW_SIZE)
    x_djf = src.data.get_season(window, DJF_START)

    ## flattened, members first
    x_djf = x_djf.transpose("member", "time").values.ravel()

    return x_djf


def get_scatter_data(rsst, flux):
    """
    Panel (ii)'s points: DJF relative SST and shortwave flux in each window.

    Args:
        - rsst (xr.DataArray): from load_nino3_rsst, dims (member, time)
        - flux (xr.DataArray): W m^-2, dims (member, time)

    Returns:
        - points (dict): year -> (x, y), 1-D arrays of matched points
    """

    ## the same months in both (the files can differ at the ends)
    rsst, flux = xr.align(rsst, flux, join="inner")

    ## each window's DJF means
    points = {}
    for year in [MID_YEAR, END_YEAR]:
        x = get_window_djf(rsst, year)
        y = get_window_djf(flux, year)

        ## drop missing values in either, keeping the pairs matched
        is_valid = np.isfinite(x) & np.isfinite(y)
        points[year] = (x[is_valid], y[is_valid])

    return points


def set_month_ticks(ax):
    """
    Label every third calendar month by name (all 12 don't fit), as
    alpha-cloud.py.

    Args:
        - ax (matplotlib.axes.Axes): axis with calendar months 1-12 on x

    Returns:
        - None
    """

    ## January, April, July, October
    months = [1, 4, 7, 10]
    ax.set_xticks(months)
    ax.set_xticklabels([calendar.month_abbr[m] for m in months])

    return None


def plot_alpha_change(ax, change):
    """
    Panel (i): the change of alpha*_1 and its low and mid parts by calendar
    month.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - change (xr.Dataset): the PARTS variables, END_YEAR minus MID_YEAR,
          dims (cycle, param)

    Returns:
        - None
    """

    ## one line per part, against calendar months 1-12
    months = np.arange(1, 13)
    for name, (label, style) in PARTS.items():
        ax.plot(months, change[name].sel(param="T1"), label=label, **style)

    ## zero; months on x
    ax.axhline(0, c="k", lw=0.5)
    set_month_ticks(ax)

    ## labels: a change of the linear coefficient
    ax.set_ylabel(r"$\Delta\alpha^*_1$ (yr$^{-1}$)", fontsize=10)
    ax.set_title(f"(i) {MID_YEAR} to {END_YEAR}", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, handlelength=1.2)

    return None


def plot_binned(ax, x, y, **style):
    """
    The mean of y in bins of x (RSST_BINS), as dots joined by a line.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - x (np.ndarray): DJF relative SST (K), 1-D
        - y (np.ndarray): DJF shortwave flux anomaly (W m^-2), 1-D
        - style: passed to ax.plot (color, label)

    Returns:
        - None
    """

    ## the bins with enough points, and their means
    centres, means = src.stats.get_binned_means(
        x, y, RSST_BINS, min_count=MIN_BIN_COUNT
    )

    ## dots joined by a line
    ax.plot(centres, means, marker="o", ms=2.5, lw=1.2, **style)

    return None


def plot_scatter(ax, x, y, year):
    """
    Panel (ii), one window: points, binned means and the mean relative SST.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - x (np.ndarray): DJF relative SST (K), 1-D
        - y (np.ndarray): DJF shortwave flux anomaly (W m^-2), 1-D
        - year (int): the window's center (title and color)

    Returns:
        - None
    """

    ## points: small and transparent, rasterized to keep the PDF small
    color = YEAR_COLORS[year]
    ax.scatter(x, y, s=1, alpha=0.15, color=color, rasterized=True)

    ## mean of y in bins of x (the curve's shape), connected
    plot_binned(ax, x, y, c="k", label=str(year))

    ## where the window sits: its mean relative SST
    ax.axvline(x.mean(), c="k", lw=1, ls="--")

    ## zero flux anomaly, and zero relative SST (Niño 3 as warm as the
    ## tropical mean)
    ax.axhline(0, c="gray", lw=0.5)
    ax.axvline(0, c="gray", lw=0.5)

    ## title and x label
    ax.set_title(f"(ii) {year}, DJF", fontsize=10, loc="left")
    ax.set_xlabel("Niño 3 relative SST (K)", fontsize=10)

    return None


def set_profile_axis(ax):
    """
    Zero, Niño 3's edges and the longitude label of a profile panel.

    Args:
        - ax (matplotlib.axes.Axes): axis with longitude (°E) on x

    Returns:
        - None
    """

    ## zero, and Niño 3's edges
    ax.axhline(0, c="k", lw=0.5)
    for lon in NINO3_LONS:
        ax.axvline(lon, c="gray", lw=0.8)

    ## x axis
    ax.set_xticks([150, 200, 250])
    ax.set_xlabel("Longitude (°E)", fontsize=10)

    return None


def plot_alpha_profiles(ax, profiles):
    """
    Panel (iii): alpha*_1 and its low and mid parts along the equator, 2010
    solid and 2080 dashed.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - profiles (xr.Dataset): season means from get_cloud_alpha_profile,
          dims (year, param, longitude)

    Returns:
        - None
    """

    ## one line per part and window
    for name, (label, style) in PARTS.items():
        for year, ls in YEAR_STYLES.items():

            ## label each part once (2010's line)
            if year == MID_YEAR:
                line_label = label
            else:
                line_label = None
            x = profiles[name].sel(year=year, param="T1")
            ax.plot(x.longitude, x, ls=ls, label=line_label, **style)

    ## zero, Niño 3 and longitudes
    set_profile_axis(ax)

    ## labels and legend
    ax.set_ylabel(r"$\alpha^*_1$ (yr$^{-1}$)", fontsize=10)
    ax.set_title(
        f"(iii) {PROFILE_SEASON}; {MID_YEAR} solid, {END_YEAR} dashed",
        fontsize=10,
        loc="left",
    )
    ax.legend(fontsize=8, frameon=False, handlelength=1.2, ncols=3)

    return None


def plot_beta_profiles(ax, profiles):
    """
    Panel (iv): mid cloud's linear response to T along the equator, 2010 solid
    and 2080 dashed.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - profiles (xr.Dataset): as for plot_alpha_profiles

    Returns:
        - None
    """

    ## one line per window, in mid cloud's color
    style = PARTS["cldmed"][1]
    for year, ls in YEAR_STYLES.items():
        x = profiles["beta_mid"].sel(year=year, param="T1")
        ax.plot(x.longitude, x, ls=ls, label=str(year), **style)

    ## zero, Niño 3 and longitudes
    set_profile_axis(ax)

    ## labels and legend
    ax.set_ylabel(r"$\beta_\mathrm{mid}$ (% K$^{-1}$)", fontsize=10)
    ax.set_title(f"(iv) {PROFILE_SEASON}", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, handlelength=1.5)

    return None


def plot_figure(change, points, profiles):
    """
    The figure: panels (i) and (ii) on top, (iii) and (iv) below.

    Args:
        - change (xr.Dataset): for plot_alpha_change
        - points (dict): from get_scatter_data
        - profiles (xr.Dataset): for plot_alpha_profiles

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## two rows: (i) and (ii)'s two windows; (iii), wider, and (iv)
    mosaic = [["i", "ii_mid", "ii_end"], ["iii", "iii", "iv"]]
    fig, ax_dict = plt.subplot_mosaic(mosaic, figsize=(7.5, 5), layout="constrained")
    axs = [ax_dict["i"], ax_dict["ii_mid"], ax_dict["ii_end"]]

    ## the scatter panels share both axes (y labels on the first only)
    axs[2].sharex(axs[1])
    axs[2].sharey(axs[1])
    axs[2].tick_params(labelleft=False)

    ## (i)
    plot_alpha_change(axs[0], change)

    ## (ii), one panel per window
    for ax, year in zip(axs[1:], [MID_YEAR, END_YEAR]):
        x, y = points[year]
        plot_scatter(ax, x, y, year)

    ## 2010's binned means on the 2080 panel too, to compare the curves
    x, y = points[MID_YEAR]
    plot_binned(axs[2], x, y, c=YEAR_COLORS[MID_YEAR], ls="--", label=str(MID_YEAR))
    axs[2].legend(fontsize=8, frameon=False, handlelength=1.5, loc="lower left")

    ## the flux's label once
    axs[1].set_ylabel(r"Shortwave anomaly (W m$^{-2}$)", fontsize=10)

    ## (iii) and (iv), sharing longitudes
    ax_dict["iv"].sharex(ax_dict["iii"])
    plot_alpha_profiles(ax_dict["iii"], profiles)
    plot_beta_profiles(ax_dict["iv"], profiles)

    ## tick sizes
    for ax in ax_dict.values():
        ax.tick_params(labelsize=9)

    return fig


def write_table(change, points, profiles, tag, path):
    """
    Write panel (i)'s seasonal means, panel (ii)'s window means and the Niño 3
    means of (iii)-(iv) to a text file, and print them.

    Args:
        - change (xr.Dataset): as for plot_alpha_change
        - points (dict): from get_scatter_data
        - profiles (xr.Dataset): as for plot_alpha_profiles
        - tag (str): the case
        - path (str): output file

    Returns:
        - None
    """

    ## panel (i): the change's mean over the season (compare alpha-cloud.txt's
    ## 2010-2080 column)
    lines = [
        f"RO case {tag}.",
        f"(i) change of alpha*_1 (yr^-1, positive damps T), {MID_YEAR} to "
        f"{END_YEAR}, {SEASON} mean:",
    ]
    change_season = src.ro.get_month_mean(change, SEASON_MONTHS)
    for name in PARTS:
        value = float(change_season[name].sel(param="T1"))
        lines.append(f"    {name:8s}{value:8.3f}")

    ## panel (ii): each window's mean DJF relative SST and flux, and the count
    lines.append(
        f"(ii) DJF Niño 3 relative SST (K) and {SW_FLUX} anomaly (W m^-2), "
        "window means:"
    )
    for year, (x, y) in points.items():
        lines.append(
            f"    {year}  rsst {x.mean():6.2f}  flux {y.mean():6.2f}  n {x.size}"
        )

    ## (iii)-(iv): the profiles' means over Niño 3's longitudes
    lines.append(
        f"(iii)-(iv) {PROFILE_SEASON} means over Niño 3's longitudes of the profiles: "
        "alpha*_1 (yr^-1), beta_mid (% K^-1):"
    )
    nino3 = profiles.sel(longitude=slice(*NINO3_LONS), param="T1").mean("longitude")
    for name in list(PARTS) + ["beta_mid"]:
        values = ""
        for year in YEAR_STYLES:
            values += f"  {year} {float(nino3[name].sel(year=year)):7.3f}"
        lines.append(f"    {name:8s}{values}")

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## the case, from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", default="ac1_alphaTc", choices=list(src.ro_cases.CASES)
    )
    tag = parser.parse_args().case

    ## (i) the cloud feedback's fits (running the case if needed), per kelvin,
    ## and their change between the windows
    alpha = src.ro_cases.get_cloud_alpha(tag)[list(PARTS)]
    change = alpha.sel(year=END_YEAR) - alpha.sel(year=MID_YEAR)

    ## (ii) Niño 3 relative SST and shortwave anomaly, their DJF means
    rsst = load_nino3_rsst()
    flux = src.data.load_F(SW_FLUX, region="3")
    points = get_scatter_data(rsst, flux)

    ## (iii)-(iv) the equatorial profiles in the two windows, season means
    profiles = src.ro_cases.get_cloud_alpha_profile(tag, list(YEAR_STYLES))
    profiles = src.ro.get_month_mean(profiles, PROFILE_MONTHS)

    ## the figure
    ro_tools.plot.set_plot_style()
    subdir = f"outline/{tag}"
    fig = plot_figure(change, points, profiles)
    src.plot.save_fig(fig, "sw-post2010", subdir=subdir, png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/{subdir}"
    write_table(change, points, profiles, tag, f"{out_dir}/sw-post2010.txt")
