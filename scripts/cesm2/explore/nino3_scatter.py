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
The grid is drawn by src.plot.plot_season_window_scatter.

Outputs, in SAVE_FP/structure/: nino3_scatter_T50.png/pdf and
nino3_scatter_mld.png/pdf.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set; on a compute node:
it reconstructs the mixed-layer depth from the consolidated fields):
    python explore/nino3_scatter.py
"""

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


if __name__ == "__main__":

    ## Niño 3 SST and T_50 anomalies (ensemble mean removed), dims (member, time)
    sst = src.data.load_nino_anom("sst")["T_3"]
    t50 = src.data.load_nino_anom("ml50")["T_3"]

    ## Niño 3 mixed-layer depth (total: forced plus anomaly), dims (member, time)
    mld = src.data.load_region_avg("mld", region="3", total=True)

    ## put all three on the same times (the files can differ at the ends)
    sst, t50, mld = xr.align(sst, t50, mld, join="inner")

    ## figure 1: T_50 against SST
    fig = src.plot.plot_season_window_scatter(
        sst,
        t50,
        "Niño 3 SST anomaly (K)",
        r"$T_{50}$ anomaly (K)",
        SST_BINS,
        SEASONS,
        YEARS,
        window_size=WINDOW_SIZE,
        min_count=MIN_BIN_COUNT,
    )
    src.plot.save_fig(fig, "nino3_scatter_T50", subdir=SUBDIR, png=True)

    ## figure 2: mixed-layer depth against SST
    fig = src.plot.plot_season_window_scatter(
        sst,
        mld,
        "Niño 3 SST anomaly (K)",
        "MLD (m)",
        SST_BINS,
        SEASONS,
        YEARS,
        window_size=WINDOW_SIZE,
        min_count=MIN_BIN_COUNT,
    )
    src.plot.save_fig(fig, "nino3_scatter_mld", subdir=SUBDIR, png=True)
