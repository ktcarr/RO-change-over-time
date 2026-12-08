"""
Niño 3 SST against its difference from the top-50 m temperature, and the same
for their tendencies, by season and window (#14).

Yesterday's scatters of T_50 against SST (explore/nino3_scatter.py) gave
r = 0.98-1.00 everywhere, so any change in their relation is hard to see. Here
the difference T_3 - T_50 (SST minus the 50 m average, i.e. the near-surface
stratification anomaly) is plotted against T_3 itself, which removes the shared
part. Two figures, each 4 rows (DJF, MAM, JJA, SON) x 3 columns (40-year
windows centred on 1870, 2010 and 2080):
    - nino3_scatter_T3_minus_T50: T_3 - T_50 (K) against T_3 (K)
    - nino3_scatter_dT3_minus_dT50: d(T_3 - T_50)/dt against dT_3/dt
      (K/month), with centered differences as in the RO fits. If the RO's
      tendency for SST and for T_50 differ, it shows here.

T_3 and T_50 are Niño 3 anomalies from the ensemble mean
(src.data.load_nino_anom), so the forced warming is removed. A slope of zero
means SST and T_50 move together one-for-one; a positive slope means SST
anomalies are larger than T_50 anomalies (slope = 1 - slope of T_50 on T_3);
curvature in the binned means means the difference depends on the sign of the
event (El Niño vs La Niña).

Each point is one seasonal mean (3-month mean) of one member in one year of the
window: 100 members x 40 years (39 for DJF). Tendencies are computed monthly,
then averaged over the season.

Outputs, in SAVE_FP/structure/: nino3_scatter_T3_minus_T50.png/pdf and
nino3_scatter_dT3_minus_dT50.png/pdf.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python explore/t3_minus_t50.py
"""

import numpy as np
import xarray as xr

import src.data
import src.plot
import src.stats

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## bin edges for the binned means, in standard deviations of the x variable
## (scaled by each figure's pooled standard deviation)
BINS_SD = np.arange(-3.25, 3.75, 0.5)

## minimum number of points in a bin for its mean to be drawn
MIN_BIN_COUNT = 20

## output folder under SAVE_FP
SUBDIR = "structure"


if __name__ == "__main__":

    ## Niño 3 SST and T_50 anomalies (ensemble mean removed; K), dims
    ## (member, time), on the same times
    t3 = src.data.load_nino_anom("sst")["T_3"]
    t50 = src.data.load_nino_anom("ml50")["T_3"]
    t3, t50 = xr.align(t3, t50, join="inner")

    ## the difference: SST minus the 50 m average (K)
    diff = t3 - t50

    ## figure 1: T_3 - T_50 against T_3; bins in units of T_3's standard
    ## deviation over all members and times
    bins = BINS_SD * float(t3.std())
    fig = src.plot.plot_season_window_scatter(
        t3,
        diff,
        r"Niño 3 $T_3$ anomaly (K)",
        r"$T_3 - T_{50}$ (K)",
        bins,
        SEASONS,
        YEARS,
        window_size=WINDOW_SIZE,
        min_count=MIN_BIN_COUNT,
    )
    src.plot.save_fig(fig, "nino3_scatter_T3_minus_T50", subdir=SUBDIR, png=True)

    ## monthly tendencies by centered differences (K/month)
    dt3 = src.stats.get_centered_tendency(t3)
    ddiff = src.stats.get_centered_tendency(diff)

    ## figure 2: the tendency of the difference against the tendency of T_3;
    ## bins in units of dT_3/dt's standard deviation
    bins = BINS_SD * float(dt3.std())
    fig = src.plot.plot_season_window_scatter(
        dt3,
        ddiff,
        r"$dT_3/dt$ (K/month)",
        r"$d(T_3 - T_{50})/dt$ (K/month)",
        bins,
        SEASONS,
        YEARS,
        window_size=WINDOW_SIZE,
        min_count=MIN_BIN_COUNT,
    )
    src.plot.save_fig(fig, "nino3_scatter_dT3_minus_dT50", subdir=SUBDIR, png=True)
