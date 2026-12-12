"""
Low and mid cloud after 2010 (#24, exploring Figure A): why does mid cloud's
part of the shortwave cloud feedback alpha* grow over Niño 3 from 2010 to 2080
while low cloud's changes little? One row per cloud (low, mid), all in OND (the
season of sw-post2010's panels (ii)-(v)), windows 2010 (1990-2029) and 2080
(2060-2099):
    1. the cloud fraction's climatology along the equator (5°S-5°N mean at each
       longitude, 120°E-80°W): the ensemble mean averaged over the window's
       OND months (%); 2010 solid, 2080 dashed; Niño 3's edges in gray
    2. beta_1, the cloud's linear response to the Niño 3 T (% K^-1, positive:
       more cloud over a warm Niño 3) along the equator, fitted on T as the
       case's alpha (src.ro_cases.get_cloud_alpha_profile); same styles
    3. OND means over Niño 3 of the relative SST (x: Niño 3 SST minus the
       15°S-15°N mean, total; K) against the cloud's part of the shortwave
       cloud effect (y: -k C, with C the cloud anomaly and k the shortwave
       blocked per % of cloud, fitted over Niño 3 in each window and calendar
       month by src.ro_cases.get_cloud_sensitivity; W m^-2, positive into the
       ocean). This is the flux whose fit on T gives the cloud's part of alpha*
       in sw-post2010's panel (i). Both windows on one panel: points, binned
       means (joined), and each window's mean relative SST (dashed)
    4. OND means over Niño 3 of the relative SST (x: as column 3; K) against
       the cloud fraction (y: total, ensemble mean included, so a change in the
       climatology shows as a shift; %). Both windows on one panel, with binned
       means and each window's mean relative SST (dashed). Black lines: the
       curves' local slopes (tangents; % K^-1, printed in the panel), each a
       linear fit to the points within 0.75 K of a window's mean relative SST.
       Solid, each window's curve at its own mean; dotted, 2010's curve at
       2080's mean. Solid to dotted is the mean sliding along 2010's curve,
       dotted to solid the curve's own change
Points: one member's OND in one year of the window (100 members x 40 years).

Outputs, in SAVE_FP/cloud_feedback/figs/: cloud_low_mid_post2010 (pdf/png), and
cloud_low_mid_post2010.txt (the Niño 3 means of columns 1-2, the windows' means
of columns 3-4, and column 4's local slopes).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); ~3 minutes:
    python explore/cloud_feedback/cloud_low_mid_post2010.py [--case ac1_alphaTc]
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

## the windows compared, with their line styles (profiles) and colors (scatter)
MID_YEAR = 2010
END_YEAR = 2080
YEARS = [MID_YEAR, END_YEAR]
YEAR_STYLES = {MID_YEAR: "-", END_YEAR: "--"}
YEAR_COLORS = {MID_YEAR: "C2", END_YEAR: "C3"}

## the season (as sw-post2010.py): OND, where the change in alpha lowers the DJF
## variance most after 2010
SEASON = "OND"
SEASON_MONTHS = [10, 11, 12]

## the rows: cloud variable -> (label, color), colors as sw-post2010.py
CLOUDS = dict(cldlow=("Low", "C0"), cldmed=("Mid", "C1"))

## the profiles' beta variable for each cloud (get_cloud_alpha_profile)
BETA_NAMES = dict(cldlow="beta_low", cldmed="beta_mid")

## Niño 3's longitudes (degrees east)
NINO3_LONS = (210, 270)

## bins (K) of the scatter plots' x (relative SST, columns 3-4), and the fewest
## points a bin needs for its mean to be drawn
RSST_BINS = np.arange(-6.25, 2.75, 0.5)
MIN_BIN_COUNT = 20

## column 4's tangents: the points fitted, within this distance (K) of a mean,
## and how far each line is drawn on either side of it (K)
TANGENT_HALF_WIDTH = 0.75
TANGENT_HALF_LENGTH = 1.5

## the tangents drawn: (curve's window, window whose mean it is taken at) -> style
TANGENTS = {
    (MID_YEAR, MID_YEAR): "-",
    (MID_YEAR, END_YEAR): ":",
    (END_YEAR, END_YEAR): "-",
}

## output folder under SAVE_FP, as the other cloud feedback scripts
SUBDIR = "cloud_feedback/figs"
NAME = "cloud_low_mid_post2010"


def get_season_means(x):
    """
    The SEASON means of windowed or monthly data, full seasons only.

    Args:
        - x (xr.DataArray): monthly data with a "time" dimension

    Returns:
        - x_season (xr.DataArray): one value per full season
    """

    ## three-month means starting in the season's first month
    x_season = src.data.get_season(x, SEASON_MONTHS[0])

    return x_season


def load_clim_profiles():
    """
    Column 1: the ensemble-mean cloud fractions along the equator, averaged over
    each window's SEASON months.

    Returns:
        - clim (xr.Dataset): CLOUDS variables (%), dims (year, longitude)
    """

    ## the ensemble mean's EOF scores and patterns
    forced, _ = src.data.load_eofs(list(CLOUDS))

    ## its equatorial profiles, dims (time, longitude), as a percentage
    clim = src.utils.reconstruct_wrapper(forced, fn=src.data.get_eq_profile)
    clim = 100 * clim[list(CLOUDS)]

    ## each window's mean over the season's months
    means = []
    for year in YEARS:
        window = src.data.get_window(clim, year, window_size=src.ro.WINDOW_SIZE)
        in_season = window.time.dt.month.isin(SEASON_MONTHS)
        means.append(window.sel(time=in_season).mean("time"))
    clim = xr.concat(means, dim=xr.DataArray(YEARS, dims="year"))

    return clim


def load_cre_parts():
    """
    Column 3's y: each cloud's part of the shortwave cloud effect over Niño 3,
    -k C, in the RO's windows.

    Returns:
        - parts (xr.Dataset): CLOUDS variables (W m^-2, positive into the
          ocean), dims (member, year, time), YEARS only
    """

    ## cloud anomalies (%) and k (W m^-2 %^-1) over Niño 3, in every window
    clouds, k = src.ro_cases.get_cloud_sensitivity()

    ## -k C with each sample's window and calendar month's k
    parts = xr.Dataset()
    for name in CLOUDS:
        k_cloud = k.sel(predictor=name, drop=True)
        part = -(clouds[name].groupby("time.month") * k_cloud)
        parts[name] = part.drop_vars("month").sel(year=YEARS)

    return parts


def get_rsst_cre_points(rsst, parts):
    """
    Column 3's points: SEASON means of the relative SST and of each cloud's
    part of the cloud effect, in each window.

    Args:
        - rsst (xr.DataArray): monthly Niño 3 relative SST (K), dims (member,
          time) (src.data.load_nino3_rsst)
        - parts (xr.Dataset): from load_cre_parts

    Returns:
        - points (dict): (cloud, year) -> (x, y), 1-D arrays
    """

    ## the relative SST in the same windows, dims (member, year, time)
    rsst_w = src.utils.get_windowed(
        rsst, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    rsst_w = rsst_w.sel(year=YEARS)

    ## the season's means of both (the windows' times are labelled alike)
    rsst_s = get_season_means(rsst_w)
    parts_s = get_season_means(parts)

    ## flattened, one window and cloud at a time
    points = {}
    for name in CLOUDS:
        for year in YEARS:
            x = rsst_s.sel(year=year).transpose("member", "time").values.ravel()
            y = parts_s[name].sel(year=year).transpose("member", "time").values
            points[(name, year)] = (x, y.ravel())

    return points


def get_rsst_cloud_points(rsst):
    """
    Column 4's points: SEASON means of the relative SST and of each cloud's
    total fraction over Niño 3, in each window.

    Args:
        - rsst (xr.DataArray): monthly Niño 3 relative SST (K), dims (member,
          time) (src.data.load_nino3_rsst)

    Returns:
        - points (dict): (cloud, year) -> (x, y), 1-D arrays (K, %)
    """

    ## the clouds (total, %), dims (member, time)
    clouds = xr.Dataset()
    for name in CLOUDS:
        clouds[name] = 100 * src.data.load_region_avg(name, region="3", total=True)

    ## the same months in both (the files can differ at the ends)
    rsst, clouds = xr.align(rsst, clouds, join="inner")

    ## each window's season means, flattened
    points = {}
    for year in YEARS:
        window = src.data.get_window(rsst, year, src.ro.WINDOW_SIZE)
        x = get_season_means(window).transpose("member", "time").values.ravel()
        for name in CLOUDS:
            window = src.data.get_window(clouds[name], year, src.ro.WINDOW_SIZE)
            y = get_season_means(window).transpose("member", "time").values.ravel()
            points[(name, year)] = (x, y)

    return points


def get_tangent(points, name, curve_year, mean_year):
    """
    The local slope of one window's curve of y against x, at a window's mean x:
    a linear fit to the points within TANGENT_HALF_WIDTH of it.

    Args:
        - points (dict): (cloud, year) -> (x, y)
        - name (str): the cloud
        - curve_year (int): the window whose points are fitted
        - mean_year (int): the window whose mean x it is taken at

    Returns:
        - slope (float): y's units per unit of x
        - x0 (float): mean_year's mean x
        - y0 (float): the fitted line's value at x0
    """

    ## where the slope is taken
    x0 = float(np.nanmean(points[(name, mean_year)][0]))

    ## the curve's points near it (missing values compare as False)
    x, y = points[(name, curve_year)]
    is_near = (np.abs(x - x0) < TANGENT_HALF_WIDTH) & np.isfinite(y)

    ## fitted with x measured from x0, so that the intercept is the value there
    slope, y0 = np.polyfit(x[is_near] - x0, y[is_near], 1)

    return float(slope), x0, float(y0)


def plot_tangents(ax, points, name):
    """
    The TANGENTS on one of column 4's panels, with their slopes printed.

    Args:
        - ax (matplotlib.axes.Axes): axis with plot_scatter's points
        - points (dict): (cloud, year) -> (x, y)
        - name (str): the cloud

    Returns:
        - None
    """

    ## half the line's extent, around the mean
    dx = np.array([-TANGENT_HALF_LENGTH, TANGENT_HALF_LENGTH])

    ## one line per tangent, above the points and binned means
    handles = []
    for (curve_year, mean_year), ls in TANGENTS.items():
        slope, x0, y0 = get_tangent(points, name, curve_year, mean_year)
        ax.plot(x0 + dx, y0 + slope * dx, c="k", ls=ls, lw=1.5, zorder=5)

        ## its slope, in the curve's color, for the panel's text
        text = f"{curve_year} at {mean_year} mean: {slope:.1f}"
        handles.append((text, YEAR_COLORS[curve_year]))

    ## the corner the curve leaves empty: low cloud falls with x, mid cloud rises
    if name == "cldlow":
        x_text, ha = 0.98, "right"
    else:
        x_text, ha = 0.02, "left"

    ## white behind the text, which the windows' mean lines would cross
    box = dict(fc="white", ec="none", pad=0.8)

    ## the slopes, one line of text each, under a heading
    handles.insert(0, (r"Slope (% K$^{-1}$)", "k"))
    for i, (text, color) in enumerate(handles):
        y_text = 0.98 - 0.08 * i
        kwargs = dict(transform=ax.transAxes, ha=ha, va="top", fontsize=7.5)
        ax.text(x_text, y_text, text, color=color, bbox=box, zorder=6, **kwargs)

    return None


def set_profile_axis(ax):
    """
    Zero, Niño 3's edges and longitude ticks of a profile panel.

    Args:
        - ax (matplotlib.axes.Axes): axis with longitude (°E) on x

    Returns:
        - None
    """

    ## zero, and Niño 3's edges
    ax.axhline(0, c="k", lw=0.5)
    for lon in NINO3_LONS:
        ax.axvline(lon, c="gray", lw=0.8)

    ## ticks
    ax.set_xticks([150, 200, 250])

    return None


def plot_profiles(ax, profiles, color):
    """
    A profile in the two windows: 2010 solid, 2080 dashed.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - profiles (xr.DataArray): dims (year, longitude)
        - color (str): line color

    Returns:
        - None
    """

    ## one line per window
    for year, ls in YEAR_STYLES.items():
        x = profiles.sel(year=year)
        ax.plot(x.longitude, x, c=color, ls=ls, lw=1.5, label=str(year))

    ## zero, Niño 3, ticks
    set_profile_axis(ax)

    return None


def plot_scatter(ax, points, name, bins, mean_line):
    """
    Both windows' points on one panel, with their binned means.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - points (dict): (cloud, year) -> (x, y)
        - name (str): the cloud
        - bins (np.ndarray): bin edges of x
        - mean_line (bool): mark each window's mean x (dashed)

    Returns:
        - None
    """

    ## each window: points, then its binned means in the same color, edged
    for year in YEARS:
        x, y = points[(name, year)]

        ## drop missing values in either, keeping the pairs matched
        is_valid = np.isfinite(x) & np.isfinite(y)
        x = x[is_valid]
        y = y[is_valid]

        ## points: small and transparent, rasterized to keep the PDF small
        color = YEAR_COLORS[year]
        ax.scatter(x, y, s=1, alpha=0.1, color=color, rasterized=True)

        ## binned means, joined, dark-edged to stand out from the points
        src.plot.plot_binned_means(
            ax,
            x,
            y,
            bins,
            min_count=MIN_BIN_COUNT,
            c=color,
            mec="k",
            mew=0.5,
            label=str(year),
        )

        ## where the window sits
        if mean_line:
            ax.axvline(x.mean(), c=color, lw=1, ls="--")
        else:
            pass

    ## zero x
    ax.axvline(0, c="gray", lw=0.5)

    return None


def plot_figure(clim, profiles, points_cre, points_cloud):
    """
    The figure: a row per cloud, four columns (see the top of this file).

    Args:
        - clim (xr.Dataset): from load_clim_profiles
        - profiles (xr.Dataset): season means from get_cloud_alpha_profile,
          dims (year, param, longitude)
        - points_cre (dict): from get_rsst_cre_points
        - points_cloud (dict): from get_rsst_cloud_points

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: clouds; columns: climatology, beta_1, and the two scatter plots
    n_rows = len(CLOUDS)
    fig, axs = plt.subplots(n_rows, 4, figsize=(11, 5), layout="constrained")

    ## one row per cloud
    for i, (name, (label, color)) in enumerate(CLOUDS.items()):

        ## 1. climatology
        plot_profiles(axs[i, 0], clim[name], color)
        axs[i, 0].set_ylabel(f"{label} cloud (%)", fontsize=10)

        ## 2. beta_1
        beta = profiles[BETA_NAMES[name]].sel(param="T1")
        plot_profiles(axs[i, 1], beta, color)
        axs[i, 1].set_ylabel(r"$\beta_1$ (% K$^{-1}$)", fontsize=10)

        ## 3. relative SST against the cloud's part of the cloud effect
        plot_scatter(axs[i, 2], points_cre, name, RSST_BINS, mean_line=True)
        axs[i, 2].axhline(0, c="gray", lw=0.5)
        axs[i, 2].set_ylabel(rf"$-k_\mathrm{{{label.lower()}}} C$ (W m$^{{-2}}$)")

        ## 4. relative SST against the cloud fraction
        plot_scatter(axs[i, 3], points_cloud, name, RSST_BINS, mean_line=True)
        plot_tangents(axs[i, 3], points_cloud, name)
        axs[i, 3].set_ylabel(f"{label} cloud (%)", fontsize=10)

    ## column titles
    titles = [
        f"Climatology, {SEASON}",
        rf"Response $\beta_1$, {SEASON}",
        f"Cloud's shortwave, {SEASON}",
        f"Cloud fraction, {SEASON}",
    ]
    for ax, title in zip(axs[0], titles):
        ax.set_title(title, fontsize=10)

    ## x labels on the bottom row
    xlabels = [
        "Longitude (°E)",
        "Longitude (°E)",
        "Niño 3 relative SST (K)",
        "Niño 3 relative SST (K)",
    ]
    for ax, xlabel in zip(axs[-1], xlabels):
        ax.set_xlabel(xlabel, fontsize=10)

    ## legends once: line styles (profiles), colors (scatter)
    axs[0, 0].legend(fontsize=8, frameon=False, handlelength=1.5)
    axs[0, 3].legend(fontsize=8, frameon=False, handlelength=1.5)

    ## tick sizes, and the y labels' size
    for ax in axs.flat:
        ax.tick_params(labelsize=9)
        ax.yaxis.label.set_size(10)

    return fig


def write_table(clim, profiles, points_cre, points_cloud, tag, path):
    """
    Write the Niño 3 means of columns 1-2, the windows' means of columns 3-4 and
    column 4's local slopes to a text file, and print them.

    Args:
        - clim, profiles, points_cre, points_cloud: as for plot_figure
        - tag (str): the RO case
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [
        f"RO case {tag} (beta's fit), {SEASON}. Niño 3 longitudes' mean of the "
        "climatology (%) and beta_1 (% K^-1);",
        "window means of the relative SST (K), -k C (W m^-2) and the total "
        "cloud fraction (%).",
    ]

    ## the profiles over Niño 3's longitudes
    lons = slice(*NINO3_LONS)
    for name in CLOUDS:
        beta = profiles[BETA_NAMES[name]].sel(param="T1", longitude=lons)
        beta = beta.mean("longitude")
        clim_n3 = clim[name].sel(longitude=lons).mean("longitude")

        ## one line per window
        for year in YEARS:
            x_cre, y_cre = points_cre[(name, year)]
            _, y_cloud = points_cloud[(name, year)]
            lines.append(
                f"{name:8s}{year}  clim {float(clim_n3.sel(year=year)):6.2f}"
                f"  beta_1 {float(beta.sel(year=year)):6.2f}"
                f"  rsst {np.nanmean(x_cre):6.2f}  -kC {np.nanmean(y_cre):6.2f}"
                f"  cloud {np.nanmean(y_cloud):6.2f}"
            )

    ## column 4's local slopes: every curve at every window's mean
    lines.append(
        "Local slope of the cloud fraction against the relative SST (% K^-1), "
        f"points within {TANGENT_HALF_WIDTH} K of the mean:"
    )
    for name in CLOUDS:
        for curve_year in YEARS:
            for mean_year in YEARS:
                slope, x0, _ = get_tangent(points_cloud, name, curve_year, mean_year)
                lines.append(
                    f"{name:8s}{curve_year} curve at {mean_year} mean "
                    f"({x0:5.2f} K)  {slope:6.2f}"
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

    ## columns 1-2: climatology and beta_1 profiles, season means
    clim = load_clim_profiles()
    profiles = src.ro_cases.get_cloud_alpha_profile(tag, YEARS)
    profiles = src.ro.get_month_mean(profiles, SEASON_MONTHS)

    ## columns 3-4: the scatter plots' points, both against the relative SST
    rsst = src.data.load_nino3_rsst()
    points_cre = get_rsst_cre_points(rsst, load_cre_parts())
    points_cloud = get_rsst_cloud_points(rsst)

    ## the figure
    ro_tools.plot.set_plot_style()
    fig = plot_figure(clim, profiles, points_cre, points_cloud)
    src.plot.save_fig(fig, NAME, subdir=SUBDIR, png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/{SUBDIR}"
    write_table(clim, profiles, points_cre, points_cloud, tag, f"{out_dir}/{NAME}.txt")
