"""
How the data are centered: two checks (#12).

A. Why the published settings match CESM2's changes in the warm and cold
   contributions better than ac1. For CESM2 and the one-change cases between
   published and ac1 (as in published_vs_ac1.py): the control's DJF statistics
   in 1870 and their changes 1870 -> 2010 and 2010 -> 2080; then the mean of
   monthly T in each case's fitting data (in units of T's standard deviation;
   removing each window's median instead of its mean leaves the mean - median
   offset) and the annual mean of the fitted R_1 and R_2.
B. Wu et al. (2025, ERL 20, 104077): removing the ensemble mean at each month
   may bias ENSO statistics (the member's own share of the mean, and ENSO's
   rectification). CESM2's DJF Nino 3 SST statistics per 40-year window with
   five centerings:
     1. "ens mean": the ensemble mean at each month removed (ours)
     2. "leave-1-out": the mean of the other 99 members removed
     3. "member run": each member's 31-year running mean of each calendar
        month removed from its total SST
     4. "ens mean + member run": 1, then each member's 31-year running mean of
        each calendar month of its anomaly removed
     5. "run ens mean": the 31-year running mean of each calendar month of the
        ensemble mean removed from each member's total SST
   Also: the standard deviation of the ensemble mean about its running mean,
   against the sampling level (spread over members / sqrt(N)).

Statistics (DJF means, per member, then mean over members or simulated copies,
leaving out copies that diverged):
    - total: mean square about the window's median (K^2)
    - warm, cold: the parts of total from DJF values above the window's 75th
      percentile / below its 25th (K^2; src.stats.get_variance_contributions)
    - asym: warm minus cold (K^2)
    - skew: skewness over time
Each is measured from each window's own median, so a later centering of the
window (its mean or median removed) doesn't change it.

The running means use 31 values of each calendar month, centered, and at least
16 of them: in the first and last 15 years of the record they are one-sided,
which affects the 1870 window (1850-1889) and the 2080 window (2060-2099).

Output: SAVE_FP/ro_sensitivity/centering.txt.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 10
minutes and 40 GB of memory (part B reconstructs the total SST from the EOFs),
so on a compute node:
    python ro_sensitivity/centering.py
"""

import os

import numpy as np
import scipy.stats
import xarray as xr

import src.data
import src.ro
import src.stats
import src.utils

## where the cases are saved, and the output table
OUT_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity"
TABLE_PATH = f"{OUT_DIR}/centering.txt"

## windows (center years) to report: the first, and the start and end of the late
## period
YEARS = [1870, 2010, 2080]

## the statistics, in table order
STATS = ["total", "warm", "cold", "asym", "skew"]

## part A's cases: the published settings, one of ac1's settings at a time, ac1
## with one published setting at a time, and the default
CASES = [
    "published",
    "pub_const",
    "pub_mean",
    "pub_center",
    "pub_lag2",
    "pub_ac1",
    "pub_hconst",
    "pub_fitnoise",
    "pub_alphaxro",
    "pub_fit",
    "ac1_noconst",
    "ac1_median",
    "ac1_lag1",
    "ac1",
    "ac1_alphaTc",
]

## number of values of each calendar month in the running means (31 years), and
## the fewest allowed at the ends of the record
RUN_YEARS = 31
RUN_MIN = 16


def get_djf_stats(T_djf):
    """
    Statistics of DJF T in each window, mean over members (or copies).

    Args:
        - T_djf (xr.DataArray): DJF means (K), dims (member, year, time); NaN
          for left-out copies

    Returns:
        - stats (xr.Dataset): "total", "warm", "cold", "asym" (K^2) and "skew",
          dims (year,)
    """

    ## warm and cold contributions about each window's median
    contrib = src.stats.get_variance_contributions(T_djf)

    ## skewness over time, for each member
    skew = xr.apply_ufunc(
        scipy.stats.skew,
        T_djf,
        input_core_dims=[["time"]],
        kwargs=dict(axis=-1, nan_policy="omit"),
    )

    ## the asymmetry, and everything in one dataset
    stats = contrib.assign(asym=contrib["warm"] - contrib["cold"], skew=skew)

    ## mean over members (NaN members, i.e. diverged copies, left out)
    stats = stats.mean("member")

    return stats


def format_row(name, stats):
    """
    One table row: each statistic in 1870, and its changes 1870 -> 2010 and
    2010 -> 2080.

    Args:
        - name (str): the row's label
        - stats (xr.Dataset): from get_djf_stats

    Returns:
        - row (str): the formatted row
    """

    ## the label, then three numbers per statistic
    row = f"{name:22s}"
    for stat in STATS:
        ## the values in the three windows
        start, mid, end = stats[stat].sel(year=YEARS).values

        ## the 1870 value and the two changes
        row += f" | {start:+.2f} {mid - start:+.2f} {end - mid:+.2f}"

    return row


def get_header():
    """
    The tables' column header.

    Returns:
        - header (str): two lines: the statistics, then what each number is
    """

    ## statistic names over their three columns
    line1 = f"{'':22s}"
    line2 = f"{'':22s}"
    for stat in STATS:
        line1 += f" | {stat:^15s}"
        line2 += " |  1870  ear  lat"

    return f"{line1}\n{line2}"


def get_case_rows():
    """
    Part A: the control statistics of CESM2 and each case, and each case's
    fitting-data mean and fitted R_1, R_2.

    Returns:
        - lines (list of str): the lines of part A's tables
    """

    ## the statistics table: CESM2 first (from ac1's data; the statistics don't
    ## depend on how the window was centered)
    lines = [get_header()]
    data = xr.open_dataset(f"{OUT_DIR}/ac1/data.nc")

    ## its DJF means in K, and their row
    T_djf = data.attrs["T_scale"] * src.data.get_djf(data["T_3"])
    lines.append(format_row("CESM2", get_djf_stats(T_djf)))

    ## each case's control, leaving out copies that diverged
    for tag in CASES:
        ## the case's T scale and its control simulations
        data = xr.open_dataset(f"{OUT_DIR}/{tag}/data.nc")
        sims = xr.open_dataset(f"{OUT_DIR}/{tag}/sims_ctrl.nc").load()

        ## DJF means in K, NaN for diverged copies
        T_djf = data.attrs["T_scale"] * src.data.get_djf(sims["T_3"])
        T_djf = T_djf.where(~src.ro.get_diverged(sims))
        lines.append(format_row(tag, get_djf_stats(T_djf)))

    ## the fitting data's mean T, and the fitted R_1, R_2 (annual means)
    lines.append("")
    lines.append(
        "Mean of monthly T in the fitting data (units of its standard deviation),"
        " and the annual-mean R_1, R_2 (1/yr), in 1870 / 2010 / 2080"
    )
    for tag in CASES:
        ## the case's data and fitted R coefficients, averaged over the cycle
        data = xr.open_dataset(f"{OUT_DIR}/{tag}/data.nc")
        fits = xr.open_dataset(f"{OUT_DIR}/{tag}/fits.nc")
        R = src.ro.get_R_coefs(fits).mean("cycle").sel(year=YEARS)

        ## mean of T over members and months in each window
        mu = data["T_3"].mean(["member", "time"]).sel(year=YEARS)

        ## one row: the three windows' values of each
        row = f"{tag:22s}"
        row += " | mean T " + " ".join(f"{v:+.3f}" for v in mu.values)

        ## then R_1 and R_2 (the first two of src.ro.R_PARAMS)
        row += " | R_1 " + " ".join(f"{v:+.2f}" for v in R.isel(param=0).values)
        row += " | R_2 " + " ".join(f"{v:+.3f}" for v in R.isel(param=1).values)
        lines.append(row)

    return lines


def get_running_clim(x):
    """
    Running mean of each calendar month over RUN_YEARS years, centered (and
    one-sided, with at least RUN_MIN values, at the ends of the record).

    Args:
        - x (xr.DataArray): monthly data, dims (..., time)

    Returns:
        - clim (xr.DataArray): same dims and times
    """

    ## each calendar month's running mean over years
    clims = []
    for month in range(1, 13):
        ## this month's values, one per year
        x_month = x.sel(time=x["time"].dt.month == month)

        ## centered running mean over RUN_YEARS of them
        clims.append(
            x_month.rolling(time=RUN_YEARS, center=True, min_periods=RUN_MIN).mean()
        )

    ## back into time order
    clim = xr.concat(clims, dim="time").sortby("time")

    return clim


def get_centering_rows():
    """
    Part B: CESM2's DJF Nino 3 SST statistics with five centerings, and the
    ensemble mean's spread about its running mean.

    Returns:
        - lines (list of str): the lines of part B's tables
    """

    ## total Nino 3 SST (ensemble mean plus anomaly), dims (member, time)
    total = src.data.load_region_avg("sst", region="3", total=True).load()
    n_member = total.sizes["member"]

    ## the ensemble mean, and its running mean of each calendar month
    ens_mean = total.mean("member")
    ens_mean_run = get_running_clim(ens_mean)

    ## 1. ensemble mean removed at each month
    anom = dict()
    anom["ens mean"] = total - ens_mean

    ## 2. the mean of the other members removed: (N mean - x_i) / (N - 1)
    anom["leave-1-out"] = total - (n_member * ens_mean - total) / (n_member - 1)

    ## 3. each member's own running mean removed
    anom["member run"] = total - get_running_clim(total)

    ## 4. ensemble mean removed, then each member's running mean of its anomaly
    anom["ens mean + member run"] = anom["ens mean"] - get_running_clim(
        anom["ens mean"]
    )

    ## 5. the ensemble mean's running mean removed from each member
    anom["run ens mean"] = total - ens_mean_run

    ## the ensemble mean's spread about its running mean, and the spread that
    ## sampling alone would give (spread over members / sqrt(N)), per window
    resid = src.utils.get_windowed(ens_mean - ens_mean_run, stride=120)
    sampling = src.utils.get_windowed(
        anom["ens mean"].std("member") / np.sqrt(n_member), stride=120
    )
    lines = [
        "Standard deviation of the monthly ensemble mean about its running mean,"
        " and the sampling level sqrt(mean(spread^2 / N)) (K)"
    ]
    for year in YEARS:
        ## both, over the window's months
        resid_std = float(resid.sel(year=year).std("time"))
        sampling_std = float(np.sqrt((sampling.sel(year=year) ** 2).mean("time")))
        lines.append(f"  {year}: {resid_std:.3f}, {sampling_std:.3f}")

    ## each centering's DJF statistics per window
    lines.append("")
    lines.append(get_header())
    for name, x in anom.items():
        ## 40-year windows every 10 years, then DJF means
        x_windowed = src.utils.get_windowed(x, stride=120)
        T_djf = src.data.get_djf(x_windowed)
        lines.append(format_row(name, get_djf_stats(T_djf)))

    return lines


## part A
lines = [
    "Statistics of DJF T: value in 1870, change 1870 -> 2010 (ear), change"
    " 2010 -> 2080 (lat); total, warm, cold, asym in K^2",
    "",
    "A. Control simulations against CESM2 (mean over members / copies)",
]
lines += get_case_rows()

## part B
lines += ["", "B. CESM2 Nino 3 SST with five centerings (mean over members)"]
lines += get_centering_rows()

## save and show
with open(TABLE_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
