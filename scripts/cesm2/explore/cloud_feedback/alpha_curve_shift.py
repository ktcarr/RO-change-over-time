"""
Does the shortwave cloud feedback alpha* weaken after 2010 because the climate
moves along a fixed curve of shortwave against relative SST, or because the
curve itself changes? (#24, exploring Figure A's panel (ii).)

In each window and calendar month, the "curve" is the binned mean of a flux
against the Niño 3 relative SST (Niño 3 SST minus the 15°S-15°N mean, total;
0.5 K bins with at least 20 points, joined linearly between the bin centres,
held at the end values beyond them), pooling members and years. Each flux
sample is then replaced by the curve's value at its relative SST, and the
result fitted on T exactly as the case's alpha (src.ro_cases.fit_case_alpha,
after centering as the case does). Three fits per flux, linear coefficient
alpha_1 (yr^-1, positive damps T; T1 per kelvin as get_cloud_alpha):
    - actual(w): the flux itself in window w (get_cloud_alpha's fit)
    - curve(w): window w's own curve at window w's relative SST
    - shifted: 2010's curve at 2080's relative SST
so that, from 2010 to 2080,
    change = [shifted - curve(2010)]           mean moves along 2010's curve
           + [curve(2080) - shifted]           the curve changes
           + [scatter(2080) - scatter(2010)]   the rest, scatter = actual - curve
The three add up to the change in actual exactly.

Fluxes: the shortwave cloud effect swcre (fsns - fsnsc, Niño 3; alpha*), and
low and mid cloud's parts, -k C (src.ro_cases.get_cloud_sensitivity), all as
the warming rate of the case's mixed layer divided by T_scale.

Outputs, in SAVE_FP/cloud_feedback/figs/: alpha_curve_shift (pdf/png): one row
per flux; left, alpha_1 by calendar month (actual and curve in 2010 and 2080,
and shifted); right, the split of the OND and the Jun-Dec mean change (bars).
alpha_curve_shift.txt: those numbers.

Caveats: the curve's x is the total relative SST but the fit's T is the Niño 3
SST anomaly (they differ by the tropical-mean anomaly); 2080 points beyond
2010's bins take the end bin's value.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); ~3 minutes:
    python explore/cloud_feedback/alpha_curve_shift.py [--case ac1_alphaTc]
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
import src.utils

## the windows compared
MID_YEAR = 2010
END_YEAR = 2080
YEARS = [MID_YEAR, END_YEAR]

## the fluxes (rows): name -> label
FLUXES = dict(total=r"$\alpha^*$ (swcre)", cldlow="Low", cldmed="Mid")

## bins of relative SST (K), and the fewest points a bin needs
RSST_BINS = np.arange(-7.25, 3.75, 0.5)
MIN_BIN_COUNT = 20

## the seasons of the split (bars): OND (sw-post2010's), and Jun-Dec
SEASONS = {"OND": [10, 11, 12], "Jun-Dec": list(range(6, 13))}

## the split's parts: name -> (label, color)
SPLIT = dict(
    change=("Change", "k"),
    shift=("Mean moves\nalong curve", "C2"),
    curve=("Curve\nchanges", "C3"),
    scatter=("Scatter", "0.6"),
)

## the lines of the monthly panels: fit -> (label, style)
LINES = {
    f"actual_{MID_YEAR}": (f"actual {MID_YEAR}", dict(c="C2", lw=2)),
    f"actual_{END_YEAR}": (f"actual {END_YEAR}", dict(c="C3", lw=2)),
    f"curve_{MID_YEAR}": (f"curve {MID_YEAR}", dict(c="C2", lw=1.2, ls="--")),
    f"curve_{END_YEAR}": (f"curve {END_YEAR}", dict(c="C3", lw=1.2, ls="--")),
    "shifted": (f"{MID_YEAR} curve,\n{END_YEAR} SST", dict(c="k", lw=1.2, ls=":")),
}

## output folder under SAVE_FP
SUBDIR = "cloud_feedback/figs"
NAME = "alpha_curve_shift"


def load_fluxes(case, T_scale):
    """
    The fluxes as non-dimensional warming rates, uncentered within windows
    except as their sources are (anomalies from the ensemble mean).

    Args:
        - case (dict): the case's settings
        - T_scale (float): T's standard deviation (K)

    Returns:
        - flux (xr.Dataset): FLUXES variables (yr^-1), dims (member, year,
          time), YEARS only
    """

    ## W m^-2 -> the T equation's units (a float for a constant depth)
    factor = src.ro_cases.get_flux_factor(case, T_scale)

    ## the cloud effect over Niño 3 (anomaly), windowed
    swcre = src.data.load_F("swcre", region="3")
    swcre = src.utils.get_windowed(
        swcre, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    flux = xr.Dataset(dict(total=swcre.sel(year=YEARS) * factor))

    ## low and mid cloud's parts, -k C (already windowed and centered)
    clouds, k = src.ro_cases.get_cloud_sensitivity()
    for name in ["cldlow", "cldmed"]:
        k_cloud = k.sel(predictor=name, drop=True)
        part = -(clouds[name].groupby("time.month") * k_cloud).drop_vars("month")
        flux[name] = part.sel(year=YEARS) * factor

    return flux.transpose("member", "year", "time").load()


def apply_curve(rsst_curve, flux_curve, rsst_new):
    """
    One calendar month's binned curve of flux against relative SST, evaluated
    at other relative SSTs.

    Args:
        - rsst_curve (np.ndarray): the curve's relative SST (K), 1-D
        - flux_curve (np.ndarray): the curve's flux, 1-D, same length
        - rsst_new (np.ndarray): where to evaluate it (K), any shape

    Returns:
        - flux_new (np.ndarray): the curve's values, rsst_new's shape
    """

    ## the binned means (bins with enough points)
    centres, means = src.stats.get_binned_means(
        rsst_curve, flux_curve, RSST_BINS, min_count=MIN_BIN_COUNT
    )

    ## linear between centres, flat beyond them
    flux_new = np.interp(rsst_new, centres, means)

    return flux_new


def get_curve_flux(flux, rsst, curve_year, x_year):
    """
    A flux replaced by curve_year's curve at x_year's relative SST, month by
    month.

    Args:
        - flux (xr.DataArray): dims (member, year, time)
        - rsst (xr.DataArray): relative SST (K), same dims
        - curve_year (int): the window whose curve is used
        - x_year (int): the window whose relative SST is used

    Returns:
        - flux_new (xr.DataArray): dims (member, time), x_year's times
    """

    ## the two windows
    flux_c = flux.sel(year=curve_year)
    rsst_c = rsst.sel(year=curve_year)
    rsst_x = rsst.sel(year=x_year)

    ## fill in one calendar month at a time
    flux_new = xr.full_like(rsst_x, np.nan)
    for month in range(1, 13):

        ## this month's samples in both windows
        in_month = rsst_x.time.dt.month == month
        x_c = rsst_c.sel(time=in_month).values.ravel()
        y_c = flux_c.sel(time=in_month).values.ravel()

        ## the curve at x_year's relative SST
        x_new = rsst_x.sel(time=in_month).values
        flux_new[dict(time=in_month.values)] = apply_curve(x_c, y_c, x_new)

    return flux_new


def fit_one(case, data, Q, cycle, year, per_K):
    """
    Fit one flux in one window as the case's alpha.

    Args:
        - case (dict): the case's settings
        - data (xr.Dataset): the case's RO data, dims (member, year, time)
        - Q (xr.DataArray): the flux, dims (member, time), the window's times
        - cycle (xr.DataArray): the fits' seasonal coordinate
        - year (int): the window
        - per_K (xr.DataArray): T_scale^(n-1) by param

    Returns:
        - alpha (xr.DataArray): dims (cycle, param), per kelvin
    """

    ## the window's T, and the flux with a year dim, centered as the case
    data_w = data.sel(year=[year])
    Q = Q.expand_dims(year=[year]).transpose("member", "year", "time")
    Q = src.ro_cases.center_like_case(Q, case)

    ## the fit, in kelvin units
    alpha = src.ro_cases.fit_case_alpha(case, data_w, Q, cycle=cycle)
    alpha = alpha.sel(param=src.ro.R_PARAMS, year=year) / per_K

    return alpha


def get_fits(tag):
    """
    The actual, curve and shifted fits of every flux.

    Args:
        - tag (str): the RO case

    Returns:
        - fits (xr.Dataset): variables "<flux>_<fit>" (fits as LINES' keys),
          dims (cycle, param)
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

    ## the fluxes, and the relative SST in the same windows
    flux = load_fluxes(case, T_scale)
    rsst = src.utils.get_windowed(
        src.data.load_nino3_rsst(),
        window_size=src.ro.WINDOW_SIZE,
        stride=src.ro.STRIDE,
    )
    rsst = rsst.sel(year=YEARS).transpose("member", "year", "time").load()

    ## each flux's fits
    fits = xr.Dataset()
    for name in FLUXES:

        ## actual, and each window's own curve
        for year in YEARS:
            Q = flux[name].sel(year=year)
            fits[f"{name}_actual_{year}"] = fit_one(case, data, Q, cycle, year, per_K)

            ## the window's own curve at its own relative SST
            Q_curve = get_curve_flux(flux[name], rsst, year, year)
            fits[f"{name}_curve_{year}"] = fit_one(
                case, data, Q_curve, cycle, year, per_K
            )

        ## 2010's curve at 2080's relative SST, fitted on 2080's T
        Q_shift = get_curve_flux(flux[name], rsst, MID_YEAR, END_YEAR)
        fits[f"{name}_shifted"] = fit_one(case, data, Q_shift, cycle, END_YEAR, per_K)
        print(name, flush=True)

    return fits


def get_split(fits, name):
    """
    The change in alpha from 2010 to 2080 and its three parts.

    Args:
        - fits (xr.Dataset): from get_fits
        - name (str): the flux

    Returns:
        - split (xr.Dataset): SPLIT's variables, dims (cycle, param)
    """

    ## the fits of this flux
    f = {key: fits[f"{name}_{key}"] for key in LINES}
    a0, a1 = f[f"actual_{MID_YEAR}"], f[f"actual_{END_YEAR}"]
    c0, c1 = f[f"curve_{MID_YEAR}"], f[f"curve_{END_YEAR}"]

    ## the change and its parts (they add up exactly)
    split = xr.Dataset(
        dict(
            change=a1 - a0,
            shift=f["shifted"] - c0,
            curve=c1 - f["shifted"],
            scatter=(a1 - c1) - (a0 - c0),
        )
    )

    return split


def plot_figure(fits):
    """
    A row per flux: alpha_1 by calendar month (left), the split of the
    seasonal mean change (right).

    Args:
        - fits (xr.Dataset): from get_fits

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: fluxes; columns: monthly lines, bars
    n_rows = len(FLUXES)
    fig, axs = plt.subplots(
        n_rows,
        2,
        figsize=(7.5, 2.2 * n_rows),
        layout="constrained",
        width_ratios=[1.2, 1],
    )
    months = np.arange(1, 13)

    ## one row per flux
    for i, (name, label) in enumerate(FLUXES.items()):

        ## alpha_1 by calendar month
        ax = axs[i, 0]
        for key, (line_label, style) in LINES.items():
            ax.plot(
                months, fits[f"{name}_{key}"].sel(param="T1"), label=line_label, **style
            )

        ## zero, and every third month on x by name
        ax.axhline(0, c="k", lw=0.5)
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xticklabels([calendar.month_abbr[m] for m in [1, 4, 7, 10]])

        ## the flux's label
        ax.set_ylabel(rf"{label}: $\alpha_1$ (yr$^{{-1}}$)", fontsize=9)

        ## the split, one group of bars per season
        ax = axs[i, 1]
        split = get_split(fits, name).sel(param="T1")

        ## bars side by side within each season's group
        width = 0.8 / len(SPLIT)
        for j, (season, season_months) in enumerate(SEASONS.items()):
            means = src.ro.get_month_mean(split, season_months)
            for k, (part, (part_label, color)) in enumerate(SPLIT.items()):

                ## label each part once (first season)
                if j == 0:
                    bar_label = part_label
                else:
                    bar_label = None
                x = j + (k - (len(SPLIT) - 1) / 2) * width
                ax.bar(x, float(means[part]), width, color=color, label=bar_label)

        ## seasons on x, zero line
        ax.set_xticks(range(len(SEASONS)))
        ax.set_xticklabels(list(SEASONS))
        ax.axhline(0, c="k", lw=0.5)

        ## the change's label
        ax.set_ylabel(
            rf"$\Delta\alpha_1$, {MID_YEAR}-{END_YEAR} (yr$^{{-1}}$)", fontsize=9
        )

    ## legends on the top row, outside on the right
    for ax in axs[0]:
        ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))

    ## tick sizes
    for ax in axs.flat:
        ax.tick_params(labelsize=8)

    return fig


def write_table(fits, tag, path):
    """
    Write the split of each flux's seasonal mean change to a text file, and
    print it.

    Args:
        - fits (xr.Dataset): from get_fits
        - tag (str): the RO case
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [
        f"RO case {tag}: change of alpha_1 (yr^-1, positive damps T), "
        f"{MID_YEAR} to {END_YEAR}, and its split",
        "(change = shift + curve + scatter; see alpha_curve_shift.py).",
        f"{'':10s}{'season':9s}" + "".join(f"{p:>9s}" for p in SPLIT),
    ]

    ## one line per flux and season
    for name in FLUXES:
        split = get_split(fits, name).sel(param="T1")
        for season, season_months in SEASONS.items():
            means = src.ro.get_month_mean(split, season_months)
            values = "".join(f"{float(means[p]):9.3f}" for p in SPLIT)
            lines.append(f"{name:10s}{season:9s}{values}")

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
    fits = get_fits(tag)

    ## the figure
    ro_tools.plot.set_plot_style()
    fig = plot_figure(fits)
    src.plot.save_fig(fig, NAME, subdir=SUBDIR, png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/{SUBDIR}"
    write_table(fits, tag, f"{out_dir}/{NAME}.txt")
