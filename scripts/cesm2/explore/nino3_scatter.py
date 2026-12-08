"""
Scatter plots of Niño 3 quantities against Niño 3 SST anomalies, by season and
window (#13).

Two figures, each 4 rows (DJF, MAM, JJA, SON) x 3 columns (40-year windows
centred on 1870, 2010 and 2080):
    - nino3_scatter_T50: the Niño 3 temperature averaged over the top 50 m
      (T_50) against Niño 3 SST. Both are anomalies from the ensemble mean
      (src.data.load_nino_anom), so the forced warming is removed. Does the
      relation between the RO's two choices of T change as the mixed layer and
      the thermocline shoal?
    - nino3_scatter_mld: the Niño 3 mixed-layer depth (the total: ensemble mean
      plus anomaly, so the shoaling shows as a shift; m) against Niño 3 SST
      anomalies. Is the mixed layer deeper in El Niño than in La Niña, and does
      that change?

Each point is one seasonal mean (3-month mean) of one member in one year of the
window: 100 members x 40 years (39 for DJF, whose first and last seasons are
cut by the window). Each panel gives the correlation r, the least-squares slope
of y on SST (thin line), and the mean of y in bins of SST (black dots), which
shows curvature (e.g. an El Niño / La Niña asymmetry) that the slope misses.

Outputs, in SAVE_FP/structure/: nino3_scatter_T50.png/pdf and
nino3_scatter_mld.png/pdf.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set; on a compute node:
it reconstructs the mixed-layer depth from the consolidated fields):
    python explore/nino3_scatter.py
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.data
import src.plot

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## bins of SST anomaly (K) for the binned means
SST_BINS = np.arange(-3.25, 3.75, 0.5)

## minimum number of points in a bin for its mean to be drawn
MIN_BIN_COUNT = 20

## output folder under SAVE_FP
SUBDIR = "structure"


def get_season_window(x, year, start_month):
    """
    Seasonal means of monthly data in one window, full seasons only.

    Args:
        - x (xr.DataArray): monthly data, dims (member, time)
        - year (int): window centre (src.data.get_window)
        - start_month (int): first month of the season (12 for DJF, ...)

    Returns:
        - x_season (xr.DataArray): one value per member and full season in the
          window, dims (member, time)
    """

    ## cut out the window (January of year - 20 to December of year + 19)
    window = src.data.get_window(x, year, WINDOW_SIZE)

    ## 3-month means of the chosen season; seasons cut by the window are dropped
    x_season = src.data.get_season(window, start_month)

    return x_season


def get_fit_stats(x, y):
    """
    Correlation, least-squares slope and intercept of y on x, pooling all points.

    Args:
        - x (np.ndarray): predictor values, 1-D
        - y (np.ndarray): predicted values, 1-D, same length as x

    Returns:
        - r (float): Pearson correlation of x and y
        - slope (float): least-squares slope of y on x (units of y per unit of x)
        - intercept (float): least-squares intercept (units of y)
    """

    ## departures from the means
    x_dev = x - x.mean()
    y_dev = y - y.mean()

    ## slope = cov(x, y) / var(x); the line passes through the means
    slope = np.sum(x_dev * y_dev) / np.sum(x_dev**2)
    intercept = y.mean() - slope * x.mean()

    ## correlation = cov(x, y) / (std(x) std(y))
    r = np.sum(x_dev * y_dev) / np.sqrt(np.sum(x_dev**2) * np.sum(y_dev**2))

    return r, slope, intercept


def get_binned_means(x, y, bins):
    """
    Mean of y in bins of x, for bins with enough points.

    Args:
        - x (np.ndarray): values that are binned, 1-D
        - y (np.ndarray): values averaged in each bin, 1-D, same length as x
        - bins (np.ndarray): bin edges, 1-D

    Returns:
        - centres (np.ndarray): centres of the bins kept
        - means (np.ndarray): mean of y in each bin kept
    """

    ## bin index of each point (1 = first bin; 0 and len(bins) are outside)
    idx = np.digitize(x, bins)

    ## mean of y in each bin with at least MIN_BIN_COUNT points
    centres = []
    means = []
    for i in range(1, len(bins)):
        in_bin = idx == i
        if in_bin.sum() >= MIN_BIN_COUNT:
            centres.append(0.5 * (bins[i - 1] + bins[i]))
            means.append(y[in_bin].mean())

    return np.array(centres), np.array(means)


def plot_scatter_grid(sst, y, ylabel, name):
    """
    4 x 3 grid of scatter plots of y against Niño 3 SST anomalies (rows:
    seasons; columns: windows), with r, the slope and binned means; saved
    under SAVE_FP/SUBDIR.

    Args:
        - sst (xr.DataArray): monthly Niño 3 SST anomalies (K), dims (member, time)
        - y (xr.DataArray): monthly values plotted on the y axis, dims
          (member, time), same times as sst
        - ylabel (str): y-axis label (with units)
        - name (str): file name without extension

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one row per season, one column per window; shared axes for comparison
    fig, axs = plt.subplots(
        len(SEASONS), len(YEARS), figsize=(7.5, 8.5), sharex=True, sharey=True
    )

    ## loop over panels
    for i, (season, start_month) in enumerate(SEASONS.items()):
        for j, year in enumerate(YEARS):
            ax = axs[i, j]

            ## seasonal means in this window, flattened over members and years
            x_s = get_season_window(sst, year, start_month).values.ravel()
            y_s = get_season_window(y, year, start_month).values.ravel()

            ## drop any missing values (in both, so the pairs stay matched)
            is_valid = np.isfinite(x_s) & np.isfinite(y_s)
            x_s = x_s[is_valid]
            y_s = y_s[is_valid]

            ## points: small and transparent, rasterized to keep the PDF small
            ax.scatter(x_s, y_s, s=1, alpha=0.15, color="tab:blue", rasterized=True)

            ## least-squares line of y on SST, over the range of the data
            r, slope, intercept = get_fit_stats(x_s, y_s)
            x_line = np.array([x_s.min(), x_s.max()])
            ax.plot(x_line, intercept + slope * x_line, color="tab:red", lw=1)

            ## binned means (curvature the slope misses)
            centres, means = get_binned_means(x_s, y_s, SST_BINS)
            ax.plot(centres, means, "ko", ms=2.5)

            ## correlation and slope in the corner
            ax.text(
                0.03,
                0.97,
                f"r = {r:.2f}\nslope = {slope:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=7,
            )

            ## guides at zero SST anomaly
            ax.axvline(0, color="gray", lw=0.5)

            ## titles on the top row, season labels on the left column
            if i == 0:
                ax.set_title(f"{year}")
            if j == 0:
                ax.set_ylabel(f"{season}\n{ylabel}")
            if i == len(SEASONS) - 1:
                ax.set_xlabel("Niño 3 SST anomaly (K)")

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, name, subdir=SUBDIR, png=True)

    return fig


if __name__ == "__main__":

    ## Niño 3 SST and T_50 anomalies (ensemble mean removed), dims (member, time)
    sst = src.data.load_nino_anom("sst")["T_3"]
    t50 = src.data.load_nino_anom("ml50")["T_3"]

    ## Niño 3 mixed-layer depth (total: forced plus anomaly), dims (member, time)
    mld = src.data.load_region_avg("mld", region="3", total=True)

    ## put all three on the same times (the files can differ at the ends)
    sst, t50, mld = xr.align(sst, t50, mld, join="inner")

    ## figure 1: T_50 against SST
    plot_scatter_grid(sst, t50, r"$T_{50}$ anomaly (K)", "nino3_scatter_T50")

    ## figure 2: mixed-layer depth against SST
    plot_scatter_grid(sst, mld, "MLD (m)", "nino3_scatter_mld")
