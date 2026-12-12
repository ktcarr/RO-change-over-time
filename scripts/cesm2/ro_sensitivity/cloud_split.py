"""
Which clouds' part of the shortwave feedback lowers ENSO's variance after 2010,
and is its linear coefficient enough? (#24; one step below late_baseline.py,
whose experiments stop at the whole shortwave feedback.)

The shortwave feedback alpha_sw (src.ro_cases' alpha["fsns"], net surface
shortwave) is split over Niño 3 into
    - low: low cloud's part, -k_low C_low (src.ro_cases.get_cloud_alpha)
    - mid: mid cloud's part, -k_mid C_mid (includes the high cloud that varies
      with mid cloud)
    - rest: alpha_sw minus the two: high cloud not shared with mid, what the
      three clouds don't explain of the shortwave cloud effect, and the clear-sky
      shortwave
which add up to alpha_sw exactly. Each experiment keeps one part at its 2010
(1990-2029) values while everything else changes (src.ro.remove_change_in_R,
R = R_o - alpha), with all its coefficients (T, T^2, T^3) or only the linear one
("_T1"). The effect of the part's change is control minus experiment in 2080
(2060-2099), with the same noise in both (src.ro.get_effect_and_se: mean over
500 copies, and its standard error). The effects need not add up: the RO is
nonlinear, and the variance is too in its growth rate. "lowmid" removes low and
mid cloud's changes together, to see how far their effects do.

In which months does each cloud's change matter? Further experiments remove the
change of all shortwave, low cloud or mid cloud (all coefficients) in one running
3-month window only, as outline_figs/ro-seasonal.py does for the net heat flux
feedback. The windows overlap (each month is in three), so their effects don't
add up to the all-months one; and with one seasonal harmonic, removing a change
in 3 months gives a stepwise seasonal cycle that the fit never produced.

Statistics of DJF Niño 3 SST (T): the variance about the window's median (K^2),
its warm and cold contributions (the warmest and coldest quarters of DJFs; the
middle half makes up the rest of it), and the skewness.

Reuses the case's fits and control, and late_baseline.py's whole-shortwave
experiment (alpha_fsns), simulated here if missing. New simulations are saved
in the same folder, SAVE_FP/ro_sensitivity/<case>_late2010/ (on scratch).

Outputs, in SAVE_FP/ro_sensitivity/: cloud_split (pdf/png): effects on the
variance and the skewness, bars (all coefficients, and the linear one);
cloud_split.txt: those numbers, the warm and cold contributions, and each part's
change in the coefficients. cloud_split_season (pdf/png/txt): the change in
alpha_1 by calendar month, and the 3-month windows' effects on the variance.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); a few
minutes:
    python ro_sensitivity/cloud_split.py [--case ac1_alphaTc]
"""

import argparse
import calendar
import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot
import xarray as xr

import src.plot
import src.ro
import src.ro_cases

## the period: the experiments keep the parts at their START_YEAR values, and
## the effects are read in END_YEAR
START_YEAR = 2010
END_YEAR = 2080

## the parts of the shortwave feedback: name -> (label, color), the clouds'
## colors as in outline_figs/sw-post2010.py
PARTS = dict(
    fsns=("All\nshortwave", "k"),
    lowmid=("Low + mid\ntogether", "0.5"),
    low=("Low\ncloud", "C0"),
    mid=("Mid\ncloud", "C1"),
    rest=("Rest", "0.75"),
)

## the figure's statistics, with their labels (K^2, and no unit)
PANELS = dict(total="Variance of DJF $T$ (K$^2$)", skew="Skewness of DJF $T$")

## the parts with experiments by season (removing one 3-month window's change)
SEASON_PARTS = ["fsns", "low", "mid"]

## the season of the table's coefficients (as outline_figs/sw-post2010.py)
SEASON = "OND"
SEASON_MONTHS = [10, 11, 12]


def get_parts(tag):
    """
    The shortwave feedback and its cloud parts, in the RO's units.

    Args:
        - tag (str): the RO case (a key of src.ro_cases.CASES), already run

    Returns:
        - parts (dict): name (a key of PARTS) -> alpha (xr.DataArray; positive
          damps T, non-dimensional T as in alpha.nc), dims (year, cycle, param),
          param T1, T2, T3, windows START_YEAR to END_YEAR
        - T_scale (float): standard deviation of T (K)
    """

    ## T's scale (K), and the whole shortwave feedback as the experiments use it
    case_dir = src.ro_cases.get_case_dir(tag)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    alpha_sw = xr.open_dataset(f"{case_dir}/alpha.nc")["fsns"].load()

    ## its T terms only (some cases' alpha also has an h term)
    alpha_sw = alpha_sw.sel(param=src.ro.R_PARAMS)

    ## the clouds' parts are per kelvin: coefficient n times T_scale^(n-1)
    ## brings them back to the RO's units
    clouds = src.ro_cases.get_cloud_alpha(tag)
    per_K = xr.DataArray(
        [1.0, T_scale, T_scale**2], coords=dict(param=src.ro.R_PARAMS), dims="param"
    )
    clouds = clouds * per_K

    ## low and mid cloud, together, and the rest
    parts = dict(fsns=alpha_sw)
    parts["lowmid"] = clouds["cldlow"] + clouds["cldmed"]

    ## each on its own
    parts["low"] = clouds["cldlow"]
    parts["mid"] = clouds["cldmed"]

    ## what is left of the shortwave feedback
    parts["rest"] = alpha_sw - parts["lowmid"]

    ## only the windows of the period
    for name in parts:
        parts[name] = parts[name].sel(year=slice(START_YEAR, END_YEAR))

    return parts, T_scale


def simulate(tag, parts):
    """
    Simulate the experiments: each part kept at its START_YEAR values, with all
    its coefficients and with the linear one only. Those already saved are kept.

    Args:
        - tag (str): the RO case
        - parts (dict): from get_parts

    Returns:
        - None
    """

    ## the case's fits in the period's windows
    case_dir = src.ro_cases.get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    fits = fits.sel(year=slice(START_YEAR, END_YEAR))

    ## each part's two experiments (its part of R is -alpha)
    fits_fixed = dict()
    for name, alpha in parts.items():
        fits_fixed[f"alpha_{name}"] = src.ro.remove_change_in_R(
            fits, -alpha, ref_year=START_YEAR
        )
        fits_fixed[f"alpha_{name}_T1"] = src.ro.remove_change_in_R(
            fits, -alpha.sel(param=["T1"]), ref_year=START_YEAR
        )

    ## with the control's seed and initial condition, in late_baseline.py's
    ## folder
    out_dir = src.ro_cases.make_case_dir(f"{tag}_late{START_YEAR}")
    src.ro_cases.simulate_missing(tag, fits_fixed, out_dir)

    return None


def get_effects(tag, T_scale):
    """
    Each experiment's effect in END_YEAR.

    Args:
        - tag (str): the RO case
        - T_scale (float): standard deviation of T (K)

    Returns:
        - effects (dict): (part, "all" or "T1") -> (effect, se), each an
          xr.Dataset of src.ro.EFFECT_STATS without dims
    """

    ## the control in END_YEAR
    case_dir = src.ro_cases.get_case_dir(tag)
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[END_YEAR])

    ## control minus experiment, paired by copy
    out_dir = src.ro_cases.get_case_dir(f"{tag}_late{START_YEAR}")
    effects = dict()
    for name in PARTS:
        for coefs, suffix in dict(all="", T1="_T1").items():
            path = f"{out_dir}/sims_alpha_{name}{suffix}.nc"
            sims = xr.open_dataset(path).sel(year=[END_YEAR])
            effect, se = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

            ## without the single year
            effects[(name, coefs)] = (
                effect.squeeze("year", drop=True),
                se.squeeze("year", drop=True),
            )

    return effects


def get_running_sets():
    """
    The running 3-month windows, ordered by their middle month (as
    outline_figs/ro-seasonal.py).

    Returns:
        - sets (dict): name (e.g. "DJF") -> calendar months (list of int); the
          k-th (from 0) is centered on calendar month k + 1
    """

    ## the 3-month sets, by middle month
    by_middle = dict()
    for name, months in src.ro_cases.MONTH_SETS.items():
        if len(months) == 3:
            by_middle[months[1]] = name
        else:
            pass

    ## January (DJF) to December (NDJ)
    sets = dict()
    for month in sorted(by_middle):
        name = by_middle[month]
        sets[name] = src.ro_cases.MONTH_SETS[name]

    return sets


def get_season_effects(tag, parts, T_scale):
    """
    The effect in END_YEAR of each SEASON_PARTS part's change since START_YEAR
    in one running 3-month window. Simulates those not saved yet (END_YEAR only).

    Args:
        - tag (str): the RO case
        - parts (dict): from get_parts
        - T_scale (float): standard deviation of T (K)

    Returns:
        - effects (xr.DataArray): effect on the variance of DJF T (K^2), dims
          (part, month), month the window's middle calendar month
        - se (xr.DataArray): its standard error, same dims
    """

    ## the case's fits in the period's windows
    case_dir = src.ro_cases.get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    fits = fits.sel(year=slice(START_YEAR, END_YEAR))

    ## the experiments: one part's change (its part of R is -alpha) kept in a
    ## window's months only, then removed
    fits_fixed = dict()
    for name in SEASON_PARTS:
        for set_name, months in get_running_sets().items():
            part_months = src.ro.restrict_part_to_months(
                -parts[name], months, ref_year=START_YEAR
            )

            ## without that change
            fixed = src.ro.remove_change_in_R(fits, part_months, ref_year=START_YEAR)

            ## only the window whose effect is read
            fits_fixed[f"alpha_{name}_{set_name}"] = fixed.sel(year=[END_YEAR])

    ## simulate those not saved yet, in the folder of the other experiments
    out_dir = src.ro_cases.make_case_dir(f"{tag}_late{START_YEAR}")
    src.ro_cases.simulate_missing(tag, fits_fixed, out_dir)

    ## control minus experiment, paired by copy
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[END_YEAR])

    ## one value per part and window
    effects = np.zeros((len(SEASON_PARTS), 12))
    ses = np.zeros_like(effects)
    for i, name in enumerate(SEASON_PARTS):
        for k, set_name in enumerate(get_running_sets()):
            sims = xr.open_dataset(f"{out_dir}/sims_alpha_{name}_{set_name}.nc")
            effect, se = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

            ## the variance's, in the only year
            effects[i, k] = float(effect["total"].squeeze())
            ses[i, k] = float(se["total"].squeeze())

    ## labelled
    coords = dict(part=SEASON_PARTS, month=np.arange(1, 13))
    effects = xr.DataArray(effects, coords=coords, dims=["part", "month"])
    ses = xr.DataArray(ses, coords=coords, dims=["part", "month"])

    return effects, ses


def plot_season_figure(parts, effects):
    """
    By calendar month: each part's change in alpha_1 (left), and the effect of
    its change in the 3-month window around the month (right).

    Args:
        - parts (dict): from get_parts
        - effects (xr.DataArray): from get_season_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## two panels, calendar months on x
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained")
    month = np.arange(1, 13)

    ## one line per part
    for name in SEASON_PARTS:
        label, color = PARTS[name]
        style = dict(c=color, marker="o", ms=2.5, lw=1.5)

        ## the linear coefficient's change (per kelvin as it is: T_scale^0)
        alpha_1 = parts[name].sel(param="T1")
        change = alpha_1.sel(year=END_YEAR) - alpha_1.sel(year=START_YEAR)
        axs[0].plot(month, change, label=label.replace("\n", " "), **style)

        ## the windows' effects, at their middle months
        axs[1].plot(month, effects.sel(part=name), **style)

    ## zero lines, and every third month by name
    for ax in axs:
        ax.axhline(0, c="k", lw=0.5)

        ## the names
        ax.set_xticks(month[::3])
        ax.set_xticklabels([calendar.month_abbr[m] for m in month[::3]])
        ax.tick_params(labelsize=8)

    ## titles and labels
    axs[0].set_title(r"Change in $\alpha_1$ (yr$^{-1}$)", fontsize=10)
    axs[1].set_title(r"Effect on DJF variance (K$^2$)", fontsize=10)

    ## what the x axes are
    axs[0].set_xlabel("Calendar month", fontsize=9)
    axs[1].set_xlabel("Middle of 3-month window", fontsize=9)

    ## one legend
    axs[0].legend(fontsize=8, frameon=False, handlelength=1.2)

    return fig


def write_season_table(effects, ses, tag, path):
    """
    Write the seasonal effects and their standard errors to a text file, and
    print them.

    Args:
        - effects, ses (xr.DataArray): from get_season_effects
        - tag (str): the RO case
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [
        f"RO case {tag}: effect on the variance of DJF T in {END_YEAR} (K^2) of "
        f"each part's change since {START_YEAR}",
        "in one 3-month window (control minus experiment, mean ± standard error "
        "over copies). The windows overlap.",
        f"{'window':<8}" + "".join(f"{name:>16}" for name in SEASON_PARTS),
    ]

    ## one row per window
    for k, set_name in enumerate(get_running_sets()):
        row = f"{set_name:<8}"
        for name in SEASON_PARTS:
            value = float(effects.sel(part=name, month=k + 1))
            error = float(ses.sel(part=name, month=k + 1))
            row += f"{value:>9.3f} ±{error:.3f}"
        lines.append(row)

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


def plot_figure(effects):
    """
    The effects on the variance and the skewness: a pair of bars per part, all
    coefficients (filled) and the linear one (outlined).

    Args:
        - effects (dict): from get_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one panel per statistic
    fig, axs = plt.subplots(1, len(PANELS), figsize=(8, 3), layout="constrained")
    width = 0.38

    ## loop over statistics, then parts
    for ax, (stat, label) in zip(axs, PANELS.items()):
        for i, (name, (_, color)) in enumerate(PARTS.items()):

            ## all coefficients: filled, with the standard error
            effect, se = effects[(name, "all")]
            ax.bar(i - width / 2, effect[stat], width, yerr=se[stat], color=color)

            ## the linear coefficient only: outlined
            effect, se = effects[(name, "T1")]

            ## in the part's color
            style = dict(facecolor="none", edgecolor=color, linewidth=1.5)
            ax.bar(i + width / 2, effect[stat], width, yerr=se[stat], **style)

        ## zero line, the statistic and the parts' names
        ax.axhline(0, c="k", lw=0.5)
        ax.set_title(label, fontsize=10)

        ## one tick per part
        ax.set_xticks(range(len(PARTS)))
        ax.set_xticklabels([label for label, _ in PARTS.values()])
        ax.tick_params(labelsize=8)

    ## what the two kinds of bars are, once (empty bars for the legend)
    axs[0].bar(0, 0, color="k", label=r"$T$, $T^2$, $T^3$ terms")
    axs[0].bar(0, 0, facecolor="none", edgecolor="k", label=r"$T$ term only")
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")

    ## the bars' meaning
    axs[0].set_ylabel(f"Effect in {END_YEAR} of\nchange since {START_YEAR}", fontsize=9)

    return fig


def write_table(parts, effects, tag, T_scale, path):
    """
    Write each part's change in its coefficients and the experiments' effects to
    a text file, and print them.

    Args:
        - parts (dict): from get_parts
        - effects (dict): from get_effects
        - tag (str): the RO case
        - T_scale (float): standard deviation of T (K)
        - path (str): output file

    Returns:
        - None
    """

    ## the control's own change over the period, for scale
    ctrl = src.ro_cases.get_case_effects(tag)["ctrl"]
    ctrl_change = ctrl.sel(year=END_YEAR) - ctrl.sel(year=START_YEAR)

    ## header
    lines = [
        f"RO case {tag}: effect in {END_YEAR} of each part of the shortwave "
        f"feedback's change since {START_YEAR}",
        "(control minus experiment, mean over 500 copies; se: standard error).",
        "total, warm, cold: variance of DJF T about the window's median and its "
        "contributions (warmest and coldest quarters; K^2); skew: skewness.",
        "rest = all shortwave - low - mid. T1: the linear coefficient only.",
        "",
        f"{'part':<8}{'coefs':<6}{'total':>8}{'se':>7}{'warm':>8}{'cold':>8}"
        f"{'skew':>8}{'se':>7}",
        f"{'control':<14}{float(ctrl_change['total']):8.3f}{'':7}"
        f"{float(ctrl_change['warm']):8.3f}{float(ctrl_change['cold']):8.3f}"
        f"{float(ctrl_change['skew']):8.3f}",
    ]

    ## one line per experiment
    for (name, coefs), (effect, se) in effects.items():
        lines.append(
            f"{name:<8}{coefs:<6}{float(effect['total']):8.3f}"
            f"{float(se['total']):7.3f}{float(effect['warm']):8.3f}"
            f"{float(effect['cold']):8.3f}{float(effect['skew']):8.3f}"
            f"{float(se['skew']):7.3f}"
        )

    ## the sum of the separate effects, to compare with "fsns"
    for coefs in ["all", "T1"]:
        total = 0.0
        skew = 0.0

        ## the three parts that add up to the whole feedback
        for name in ["low", "mid", "rest"]:
            total += float(effects[(name, coefs)][0]["total"])
            skew += float(effects[(name, coefs)][0]["skew"])
        lines.append(f"{'sum':<8}{coefs:<6}{total:8.3f}{'':23}{skew:8.3f}")

    ## the coefficients' changes, per kelvin: coefficient n / T_scale^(n-1)
    lines += [
        "",
        f"Change of alpha_1 (yr^-1), alpha_2 (K^-1 yr^-1), alpha_3 (K^-2 yr^-1), "
        f"{START_YEAR} to {END_YEAR} (positive damps T):",
        f"{'part':<8}" + f"{SEASON:>24}" + f"{'annual':>24}",
    ]
    for name, alpha in parts.items():
        change = alpha.sel(year=END_YEAR) - alpha.sel(year=START_YEAR)

        ## the season's mean, then the annual mean
        row = f"{name:<8}"
        for months in [SEASON_MONTHS, list(range(1, 13))]:
            mean = src.ro.get_month_mean(change, months)
            for n, param in enumerate(src.ro.R_PARAMS):
                row += f"{float(mean.sel(param=param)) / T_scale**n:8.3f}"
        lines.append(row)

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## the case, from the command line (run first if needed)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", default="ac1_alphaTc", choices=list(src.ro_cases.CASES)
    )
    tag = parser.parse_args().case
    src.ro_cases.ensure_case(tag)

    ## the parts, the experiments and their effects
    parts, T_scale = get_parts(tag)
    simulate(tag, parts)
    effects = get_effects(tag, T_scale)

    ## the figure
    ro_tools.plot.set_plot_style()
    fig = plot_figure(effects)
    src.plot.save_fig(fig, "cloud_split", subdir="ro_sensitivity", png=True)

    ## its numbers
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    write_table(parts, effects, tag, T_scale, f"{out_dir}/cloud_split.txt")

    ## the experiments by season: figure and numbers
    season_effects, season_ses = get_season_effects(tag, parts, T_scale)
    fig = plot_season_figure(parts, season_effects)
    src.plot.save_fig(fig, "cloud_split_season", subdir="ro_sensitivity", png=True)
    write_season_table(
        season_effects, season_ses, tag, f"{out_dir}/cloud_split_season.txt"
    )
