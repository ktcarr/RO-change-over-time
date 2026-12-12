"""
Is the change in low and mid cloud's part of the shortwave cloud feedback
alpha* only the climate's mean relative SST moving along a fixed curve? (#24,
exploring Figure A.) In cloud_low_mid_post2010.py's column 4, the Niño 3 cloud
fraction against the Niño 3 relative SST (Niño 3 SST minus the 15°S-15°N mean,
total) is nearly the same curve in 2010 and 2080; here that curve and k (the
shortwave blocked per % of cloud) are kept as in 2010, and alpha_1 is rebuilt
in every window with less and less held fixed.

For each cloud (low, mid) and window w, four fits of -k C, each as the case's
alpha (src.ro_cases.fit_case_alpha, after centering as the case does; T1 per
kelvin, yr^-1, positive damps T):
    1. actual: window w's k and clouds (src.ro_cases.get_cloud_alpha)
    2. k fixed: 2010's k on window w's clouds, fitted on w's T
    3. curve fixed: C replaced by 2010's curve at window w's relative SST,
       2010's k, fitted on w's T
    4. mean moves: C replaced by 2010's curve at 2010's relative SST plus the
       change in its mean (w minus 2010, each calendar month), 2010's k,
       fitted on 2010's T. Only the mean differs from 2010
so that 1 -> 2 is k's change, 2 -> 3 the curve's, 3 -> 4 the relative SST's
other changes (spread, skewness; and T's).

The curve: in each calendar month, the binned means of the total cloud fraction
(%) against the relative SST in 2010, pooling members and years (0.5 K bins
with at least 20 points), joined linearly between bin centres and extended
linearly beyond the end ones (the end segments' slopes: held flat, mid cloud's
convex curve would lose its steepest part).

Outputs, in SAVE_FP/cloud_feedback/figs/: alpha_mean_shift (pdf/png): a row per
cloud, alpha_1 against the window's centre year, OND (sw-post2010's season)
and Jun-Dec; alpha_mean_shift.txt: those numbers, and the share of each
window's samples beyond 2010's bins.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python explore/cloud_feedback/alpha_mean_shift.py [--case ac1_alphaTc]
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
import src.stats
import src.utils

## the window whose curve and k are kept
REF_YEAR = 2010

## the clouds (rows): name -> label
CLOUDS = dict(cldlow="Low", cldmed="Mid")

## bins of relative SST (K), and the fewest points a bin needs
RSST_BINS = np.arange(-7.25, 3.75, 0.5)
MIN_BIN_COUNT = 20

## the seasons (columns): OND (sw-post2010's), and Jun-Dec
SEASONS = {"OND": [10, 11, 12], "Jun-Dec": list(range(6, 13))}

## the fits (lines): name -> (label, style)
FITS = {
    "actual": ("actual", dict(c="k", lw=2)),
    "k_fixed": (f"k as {REF_YEAR}", dict(c="C0", lw=1.5)),
    "curve_fixed": (f"k, curve as {REF_YEAR}", dict(c="C1", lw=1.5, ls="--")),
    "mean_moves": (
        f"k, curve, SST as {REF_YEAR}\nbut its mean",
        dict(c="C3", lw=1.5, ls=":"),
    ),
}

## output folder under SAVE_FP
SUBDIR = "cloud_feedback/figs"
NAME = "alpha_mean_shift"


def interp_extrap(x_new, x, y):
    """
    Piecewise-linear interpolation, extended linearly beyond the ends with the
    end segments' slopes.

    Args:
        - x_new (np.ndarray): where to evaluate, any shape
        - x (np.ndarray): increasing nodes, 1-D, at least two
        - y (np.ndarray): values at the nodes, 1-D

    Returns:
        - y_new (np.ndarray): x_new's shape
    """

    ## inside the nodes (np.interp holds the end values outside them)
    y_new = np.interp(x_new, x, y)

    ## below the first node: the first segment's slope
    slope_lo = (y[1] - y[0]) / (x[1] - x[0])
    below = x_new < x[0]
    y_new = np.where(below, y[0] + slope_lo * (x_new - x[0]), y_new)

    ## above the last node: the last segment's slope
    slope_hi = (y[-1] - y[-2]) / (x[-1] - x[-2])
    above = x_new > x[-1]
    y_new = np.where(above, y[-1] + slope_hi * (x_new - x[-1]), y_new)

    return y_new


def apply_ref_curve(cloud, rsst, rsst_new):
    """
    REF_YEAR's curve of cloud fraction against relative SST, evaluated at other
    relative SSTs, one calendar month at a time.

    Args:
        - cloud (xr.DataArray): total cloud fraction (%), dims (member, year,
          time)
        - rsst (xr.DataArray): relative SST (K), same dims
        - rsst_new (xr.DataArray): where to evaluate it (K), dims (member,
          time), windowed times

    Returns:
        - cloud_new (xr.DataArray): rsst_new's dims
        - n_outside (int): samples of rsst_new beyond the curve's bin centres
    """

    ## REF_YEAR's window
    cloud_ref = cloud.sel(year=REF_YEAR)
    rsst_ref = rsst.sel(year=REF_YEAR)

    ## fill in one calendar month at a time
    cloud_new = xr.full_like(rsst_new, np.nan)
    n_outside = 0
    for month in range(1, 13):

        ## this month's samples in REF_YEAR, pooling members and years
        in_month = rsst_ref.time.dt.month == month
        x = rsst_ref.sel(time=in_month).values.ravel()
        y = cloud_ref.sel(time=in_month).values.ravel()

        ## its curve: binned means
        centres, means = src.stats.get_binned_means(
            x, y, RSST_BINS, min_count=MIN_BIN_COUNT
        )

        ## the curve at the new relative SST
        x_new = rsst_new.sel(time=in_month).values
        cloud_new[dict(time=in_month.values)] = interp_extrap(
            x_new, np.array(centres), np.array(means)
        )

        ## count the samples it extrapolates
        n_outside += int(((x_new < centres[0]) | (x_new > centres[-1])).sum())

    return cloud_new, n_outside


def fit_flux(case, data, Q, cycle, year, per_K):
    """
    Fit one flux, a single window's, on a window's T as the case's alpha.

    Args:
        - case (dict): the case's settings
        - data (xr.Dataset): the case's RO data, dims (member, year, time)
        - Q (xr.DataArray): the flux (yr^-1), dims (member, time)
        - cycle (xr.DataArray): the fits' seasonal coordinate
        - year (int): the window whose T is used
        - per_K (xr.DataArray): T_scale^(n-1) by param

    Returns:
        - alpha_1 (xr.DataArray): the linear coefficient (yr^-1), dims (cycle,)
    """

    ## the window's T, and the flux with that window's year, centered as T
    data_w = data.sel(year=[year])
    Q = Q.expand_dims(year=[year]).transpose("member", "year", "time")
    Q = src.ro_cases.center_like_case(Q, case)

    ## the fit, per kelvin; the linear coefficient only
    alpha = src.ro_cases.fit_case_alpha(case, data_w, Q, cycle=cycle)
    alpha_1 = alpha.sel(param="T1", year=year) / per_K.sel(param="T1")

    return alpha_1.drop_vars(["param", "year"])


def load_windowed(years):
    """
    The Niño 3 relative SST and total cloud fractions in the RO's windows.

    Args:
        - years (np.ndarray): the windows' centre years to keep

    Returns:
        - rsst (xr.DataArray): relative SST (K), dims (member, year, time)
        - clouds (xr.Dataset): CLOUDS' total fractions (%), same dims
    """

    ## monthly, dims (member, time)
    rsst = src.data.load_nino3_rsst()
    clouds = xr.Dataset()
    for name in CLOUDS:
        clouds[name] = 100 * src.data.load_region_avg(name, region="3", total=True)

    ## the same months in both (the files can differ at the ends)
    rsst, clouds = xr.align(rsst, clouds, join="inner")

    ## the RO's windows
    windowed = []
    for x in [rsst, clouds]:
        x_w = src.utils.get_windowed(
            x, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
        )
        windowed.append(x_w.sel(year=years).transpose("member", "year", "time"))
    rsst, clouds = windowed

    return rsst.load(), clouds.load()


def get_fits(tag):
    """
    The four fits of each cloud in every window.

    Args:
        - tag (str): the RO case

    Returns:
        - fits (xr.Dataset): variables "<cloud>_<fit>" (fits as FITS' keys),
          alpha_1 (yr^-1), dims (year, cycle)
        - outside (xr.Dataset): share of samples beyond the curve's bins, for
          the curve_fixed and mean_moves fits, variables "<cloud>_<fit>",
          dims (year,)
    """

    ## the case's settings and folder (running the case if needed)
    case = src.ro_cases.CASES[tag]
    case_dir = src.ro_cases.ensure_case(tag)

    ## its data, T's scale and the fits' seasonal coordinate
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    T_scale = data.attrs["T_scale"]
    cycle = xr.open_dataset(f"{case_dir}/fits.nc")["cycle"].load()

    ## coefficient n per kelvin: divided by T_scale^(n-1)
    per_K = xr.DataArray(
        [1.0, T_scale, T_scale**2], coords=dict(param=src.ro.R_PARAMS), dims="param"
    )

    ## W m^-2 -> the T equation's units (a float: this script assumes a
    ## constant mixed-layer depth)
    factor = float(src.ro_cases.get_flux_factor(case, T_scale))

    ## the actual fits, every window, linear coefficient
    actual = src.ro_cases.get_cloud_alpha(tag).sel(param="T1")
    years = data.year.values

    ## cloud anomalies (as the actual fits use) and k; REF_YEAR's k by month
    anoms, k = src.ro_cases.get_cloud_sensitivity()
    k_ref = k.sel(year=REF_YEAR, drop=True)

    ## total relative SST and clouds in the same windows
    rsst, clouds = load_windowed(years)

    ## each window's change in mean relative SST since REF_YEAR, by month
    rsst_clim = rsst.groupby("time.month").mean(["member", "time"])
    d_rsst = rsst_clim - rsst_clim.sel(year=REF_YEAR)

    ## REF_YEAR's relative SST, moved by that change (dims member, year, time)
    rsst_moved = (
        rsst.sel(year=REF_YEAR, drop=True).groupby("time.month") + d_rsst
    ).drop_vars("month")

    ## the fits and the shares beyond the bins, one cloud at a time
    fits = xr.Dataset()
    outside = xr.Dataset()
    for name in CLOUDS:

        ## this cloud's REF_YEAR k by month, and the samples per window
        k_name = k_ref.sel(predictor=name, drop=True)
        n_samples = rsst.sel(year=REF_YEAR).size

        ## 1. actual
        fits[f"{name}_actual"] = actual[name].drop_vars("param")

        ## 2-4, window by window: lists of fits, and of shares beyond the bins
        fixed = dict(k_fixed=[], curve_fixed=[], mean_moves=[])
        n_out = dict(curve_fixed=[], mean_moves=[])
        for year in years:

            ## 2. REF_YEAR's k on this window's cloud anomalies
            C = anoms[name].sel(year=year)
            Q = -(C.groupby("time.month") * k_name).drop_vars("month") * factor
            fixed["k_fixed"].append(fit_flux(case, data, Q, cycle, year, per_K))

            ## 3. REF_YEAR's curve at this window's relative SST
            C, n = apply_ref_curve(clouds[name], rsst, rsst.sel(year=year))

            ## its flux, fit and share beyond the bins
            Q = -(C.groupby("time.month") * k_name).drop_vars("month") * factor
            fixed["curve_fixed"].append(fit_flux(case, data, Q, cycle, year, per_K))
            n_out["curve_fixed"].append(n / n_samples)

            ## 4. REF_YEAR's curve at REF_YEAR's relative SST, mean moved; on
            ## REF_YEAR's T
            C, n = apply_ref_curve(clouds[name], rsst, rsst_moved.sel(year=year))

            ## its flux, fit and share beyond the bins
            Q = -(C.groupby("time.month") * k_name).drop_vars("month") * factor
            fixed["mean_moves"].append(fit_flux(case, data, Q, cycle, REF_YEAR, per_K))
            n_out["mean_moves"].append(n / n_samples)

            ## progress
            print(name, year, flush=True)

        ## stack the windows
        year_dim = xr.DataArray(years, dims="year")
        for key, values in fixed.items():
            fits[f"{name}_{key}"] = xr.concat(values, dim=year_dim)
        for key, values in n_out.items():
            outside[f"{name}_{key}"] = ("year", np.array(values))

    outside = outside.assign_coords(year=years)

    return fits, outside


def plot_figure(fits):
    """
    A row per cloud, a column per season: the four fits of alpha_1 against
    the window's centre year.

    Args:
        - fits (xr.Dataset): from get_fits

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: clouds; columns: seasons
    fig, axs = plt.subplots(
        len(CLOUDS),
        len(SEASONS),
        figsize=(6.5, 4.5),
        layout="constrained",
        sharex=True,
    )

    ## one panel per cloud and season
    for i, (name, label) in enumerate(CLOUDS.items()):
        for j, (season, months) in enumerate(SEASONS.items()):
            ax = axs[i, j]

            ## one line per fit
            for key, (fit_label, style) in FITS.items():
                x = src.ro.get_month_mean(fits[f"{name}_{key}"], months)
                ax.plot(x.year, x, label=fit_label, **style)

            ## zero, and REF_YEAR
            ax.axhline(0, c="k", lw=0.5)
            ax.axvline(REF_YEAR, c="gray", lw=0.8, ls="--")

            ## labels
            ax.set_title(f"{label}, {season}", fontsize=10)
            if j == 0:
                ax.set_ylabel(r"$\alpha_1$ (yr$^{-1}$)", fontsize=10)
            else:
                pass

    ## x labels on the bottom row, legend once
    for ax in axs[-1]:
        ax.set_xlabel("Window centre year", fontsize=10)
    axs[0, 0].legend(fontsize=7, frameon=False)

    ## tick sizes
    for ax in axs.flat:
        ax.tick_params(labelsize=9)

    return fig


def write_table(fits, outside, tag, path):
    """
    Write each fit's seasonal means by window, and the share of samples beyond
    the curve's bins, to a text file, and print them.

    Args:
        - fits, outside (xr.Dataset): from get_fits
        - tag (str): the RO case
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [
        f"RO case {tag}: alpha_1 (yr^-1, positive damps T) of low and mid "
        f"cloud's -k C, with k, the curve and the relative SST held as in "
        f"{REF_YEAR} (see alpha_mean_shift.py);",
        "out_curve, out_mean: share of samples beyond the curve's bins.",
    ]

    ## one block per cloud and season
    for name in CLOUDS:
        for season, months in SEASONS.items():
            lines.append(f"\n{name} {season}")
            header = f"{'year':>6s}" + "".join(f"{key:>13s}" for key in FITS)
            lines.append(header + f"{'out_curve':>11s}{'out_mean':>10s}")

            ## each fit's season means
            means = {}
            for key in FITS:
                means[key] = src.ro.get_month_mean(fits[f"{name}_{key}"], months)

            ## one line per window: the fits, then the shares beyond the bins
            for year in fits.year.values:
                values = ""
                for key in FITS:
                    values += f"{float(means[key].sel(year=year)):13.3f}"

                ## the shares beyond the bins
                out_c = float(outside[f"{name}_curve_fixed"].sel(year=year))
                out_m = float(outside[f"{name}_mean_moves"].sel(year=year))
                lines.append(f"{year:6d}{values}{out_c:11.3f}{out_m:10.3f}")

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## the case whose alpha fit is used, from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", default="ac1_alphaTc", choices=list(src.ro_cases.CASES)
    )
    tag = parser.parse_args().case

    ## the fits
    fits, outside = get_fits(tag)

    ## the figure
    ro_tools.plot.set_plot_style()
    fig = plot_figure(fits)
    src.plot.save_fig(fig, NAME, subdir=SUBDIR, png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/{SUBDIR}"
    write_table(fits, outside, tag, f"{out_dir}/{NAME}.txt")
