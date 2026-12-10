"""
Which calendar months of the SST growth rate R carry its effect on DJF skewness
after 2010? (#14)

R is the T equation's R_1 T + R_2 T^2 + R_3 T^3 (the full R, before any split
into R_o and alpha). Each experiment takes the ac1 case's fits (centered
differences, lag 2, ac_order 1; simulate_case.py) and fixes R_1, R_2 and R_3 to
their 2010 values in some calendar months only (src.ro.fix_terms with
src.ro.restrict_terms_to_months), so the experiment's 2080 window has R's
2080 values in the other months and 2010's in these. The effect of those
months' change in R is then control minus experiment in 2080.

Month sets (MONTH_SETS):
    - the 12 running 3-month windows (JFM, FMA, ..., DJF), which include the
      four standard seasons
    - Jun-Dec (the months averaged for alpha's spatial structure), Jan-May,
      and Aug-Jan (ASO and NDJ, where R's effect on skewness is largest)
    - all months (R's whole change since 2010)

Only the windows from 2010 on are simulated. Each window uses the same seed as
the ac1 control (src.ro.simulate_over_time), so effects are paired differences,
copy by copy (src.ro.get_effect_and_se: mean and standard error over the 500
copies, leaving out copies that diverged in either run).

Caveats: with ac_order 1, R's seasonal cycle is one harmonic, so fixing it in
some months gives a stepwise cycle the fit never produced. DJF skewness is the
paper's metric; the RO's seasonal phase of skewness in 2080 is wrong in every
case (docs/reports/ro_robustness.md), so this says which months of the RO's R
matter, not necessarily CESM2's.

Steps (first command-line argument):
    - simulate: build the experiments' parameters and simulate them; saves
      SAVE_FP/ro_sensitivity/ac1_seasonR/sims_<set>.nc (T_3 only, float32)
    - plot: the effects in 2080, and R's change from 2010 to 2080
      (SAVE_FP/ro_sensitivity/):
        - season_R_effects.png/pdf: effects on DJF skewness (top) and on the
          warm and cold contributions to the variance of DJF T (K^2; bottom)
          of each running 3-month window, at its centre month, with standard
          errors; horizontal lines: the all-months, Jun-Dec and Jan-May effects
        - season_R_effects_4.png/pdf: the same for four non-overlapping
          windows covering the year (NDJ, FMA, MJJ, ASO)
        - season_R_effects_time.png/pdf: the effects over time (2010-2080):
          columns NDJ, FMA, MJJ, ASO, Aug-Jan, all months; rows the variance
          of DJF T and its skewness (mean over copies, 10-90% range over
          copies shaded), and the warm and cold contributions
        - season_R_dR.png/pdf: R(T) in 2080 minus 2010 (yr^-1) by calendar
          month, for T = -2, -1, +1, +2 standard deviations
        - season_R_effects.txt: the 2080 effects, and two checks (the four
          seasons' sum against all months; all months against the existing R
          experiment, which fixes R to 1870)

Period (optional second command-line argument, src.ro.PERIODS): "late" (the
default) is 2010 -> 2080 as above; "early" repeats everything for 1870 ->
2010 (#18), with tag ac1_seasonR_early and output names ending in _early.

Case (optional third command-line argument, src.ro.get_split_case): ac1 by
default; another case (e.g. ac2, ac1_t50) uses its own fits and control, tags
<case>_..., and output names ending in _<case> after the period's suffix.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python ro_sensitivity/season_R.py simulate [early [case]]   (heavy: PBS)
    python ro_sensitivity/season_R.py plot [early [case]]
"""

import calendar
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.plot
import src.ro

## the period (late: 2010 -> 2080, early: 1870 -> 2010), from the optional
## second command-line argument
PERIOD = src.ro.get_period(sys.argv)

## the case whose fits and control are reused (optional third argument; ac1
## by default), and this test's folder
CASE, CASE_SUFFIX = src.ro.get_split_case(sys.argv)
TAG = f"{CASE}_seasonR" + PERIOD["suffix"]

## the reference window: R is fixed to its value here
REF_YEAR = PERIOD["ref_year"]

## the window the effects are reported in
END_YEAR = PERIOD["end_year"]

## the suffix of the output files: the period's, then the case's (none for ac1)
SUFFIX = PERIOD["suffix"] + CASE_SUFFIX

## the four standard seasons, among the running 3-month windows
SEASON_NAMES = ["DJF", "MAM", "JJA", "SON"]

## four non-overlapping 3-month windows covering the year, one of them ASO
## (where R's effect on skewness is largest)
SEASON_NAMES_ASO = ["NDJ", "FMA", "MJJ", "ASO"]

## the experiments in the effects-over-time figure: name -> column title
OVER_TIME_SETS = {
    "NDJ": "R in NDJ",
    "FMA": "R in FMA",
    "MJJ": "R in MJJ",
    "ASO": "R in ASO",
    "Aug-Jan": "R in Aug-Jan",
    "all": "R (all months)",
}

## quantiles over the simulated copies for the effects' ranges
QUANTILES = [0.1, 0.9]


def get_month_sets():
    """
    The experiments' sets of calendar months: the 12 running 3-month windows,
    Jun-Dec, Jan-May, Aug-Jan and all months.

    Returns:
        - month_sets (dict): name (str, e.g. "JFM") -> calendar months (list
          of int, 1-12)
    """

    ## running 3-month windows, named by their months' initials (e.g. NDJ)
    month_sets = dict()
    for start in range(1, 13):

        ## the window's three months, wrapping past December
        months = []
        for k in range(3):
            months.append((start - 1 + k) % 12 + 1)

        ## the name from the initials
        name = ""
        for month in months:
            name = name + calendar.month_abbr[month][0]
        month_sets[name] = months

    ## the longer sets: second half of the year, and its complement
    month_sets["Jun-Dec"] = list(range(6, 13))
    month_sets["Jan-May"] = list(range(1, 6))

    ## ASO and NDJ together, and all months
    month_sets["Aug-Jan"] = [8, 9, 10, 11, 12, 1]
    month_sets["all"] = list(range(1, 13))

    return month_sets


## the month sets, by name
MONTH_SETS = get_month_sets()


def get_case_dir(tag):
    """
    A case's folder of cached fits and simulations.

    Args:
        - tag (str): the case's tag

    Returns:
        - case_dir (str): SAVE_FP/ro_sensitivity/<tag>
    """

    ## under SAVE_FP, as in simulate_case.py
    case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{tag}"

    return case_dir


def simulate():
    """
    Simulate each experiment (R fixed to REF_YEAR in its months) in the windows
    from REF_YEAR on, and save T_3.

    Returns:
        - None
    """

    ## the case's settings (from simulate_case.py)
    case_dir = get_case_dir(CASE)
    with open(f"{case_dir}/config.json") as f:
        case = json.load(f)

    ## its data (for the initial condition) and fitted parameters
    data = xr.open_dataset(f"{case_dir}/data.nc")
    fits = xr.open_dataset(f"{case_dir}/fits.nc")

    ## only the windows from the reference to the end (the others aren't used)
    fits = fits.sel(year=slice(REF_YEAR, END_YEAR))

    ## the model and simulation settings, as in simulate_case.py
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )
    sim_kwargs = dict(src.ro.SIM_KWARGS, noise_scale=case["noise_scale"])

    ## the same initial condition as the control
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## output folder (a symlink to scratch, like the other case folders)
    out_dir = get_case_dir(TAG)
    os.makedirs(out_dir, exist_ok=True)

    ## one experiment per month set
    for name, months in MONTH_SETS.items():

        ## experiments already simulated are skipped (delete the file to redo)
        path = f"{out_dir}/sims_{name}.nc"
        if os.path.exists(path):
            print(f"exists: {name}", flush=True)
        else:

            ## R's terms in these months, fixed to the reference window
            terms = src.ro.restrict_terms_to_months(
                src.ro.RO_TERMS["R"], fits["cycle"], months
            )
            fits_exp = src.ro.fix_terms(fits, terms, ref_year=REF_YEAR)

            ## simulate, and keep T in single precision (as simulate_case.py)
            sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
            sims[["T_3"]].astype(np.float32).to_netcdf(path)
            print(f"simulated: {name}", flush=True)


def get_effects():
    """
    The effects of every experiment in each window from REF_YEAR on, with
    standard errors, and those of the existing R experiment (R fixed to 1870)
    since REF_YEAR, for the check.

    Returns:
        - effects (xr.Dataset): src.ro.EFFECT_STATS, mean over copies, dims
          (month_set, year)
        - se (xr.Dataset): their standard errors, dims (month_set, year)
        - q (xr.Dataset): their QUANTILES over the copies, dims (quantile,
          month_set, year)
        - ctrl_change (xr.Dataset): the control's change from REF_YEAR to
          END_YEAR (mean over copies), dims ()
        - R_1870 (xr.Dataset): the R experiment's (R fixed to 1870) effect in
          END_YEAR minus its effect in REF_YEAR, dims ()
    """

    ## T's scale (K per unit of non-dimensional T)
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]

    ## the control, in the windows simulated for the experiments
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")
    sims_ctrl = sims_ctrl.sel(year=slice(REF_YEAR, END_YEAR))

    ## each experiment's effect in each window
    diff_list = []
    for name in MONTH_SETS:
        sims = xr.open_dataset(f"{get_case_dir(TAG)}/sims_{name}.nc")
        sims = sims.sel(year=slice(REF_YEAR, END_YEAR))

        ## paired effect of each copy in each window (NaN where diverged)
        diff_list.append(src.ro.get_effect_by_copy(sims_ctrl, sims, T_scale))

    ## stack along the month sets, dims (month_set, member, year)
    month_set = xr.DataArray(list(MONTH_SETS), dims="month_set")
    diff = xr.concat(diff_list, dim=month_set)

    ## mean, standard error and quantiles over the copies kept
    n_kept = diff["total"].notnull().sum("member")
    effects = diff.mean("member")
    se = diff.std("member") / np.sqrt(n_kept)

    ## quantiles skip the NaNs of diverged copies
    q = diff.quantile(QUANTILES, dim="member")

    ## the control in the two windows compared
    sims_ctrl = sims_ctrl.sel(year=[REF_YEAR, END_YEAR])

    ## its contributions and skewness, mean over the copies that didn't diverge
    stats = src.ro.get_contributions(sims_ctrl, T_scale)
    stats["skew"] = src.ro.get_djf_skew(sims_ctrl, T_scale)
    stats = src.ro.mean_over_copies(stats, src.ro.get_diverged(sims_ctrl))

    ## the change between the two windows
    stats = stats[src.ro.EFFECT_STATS]
    ctrl_change = stats.sel(year=END_YEAR) - stats.sel(year=REF_YEAR)

    ## the existing R experiment (fixed to 1870): its effect's change since
    ## REF_YEAR, comparable with the all-months experiment
    sims_R = xr.open_dataset(f"{case_dir}/sims_R.nc").sel(year=[REF_YEAR, END_YEAR])
    effect_R, _ = src.ro.get_effect_and_se(sims_ctrl, sims_R, T_scale)
    R_1870 = effect_R.sel(year=END_YEAR) - effect_R.sel(year=REF_YEAR)

    return effects, se, q, ctrl_change, R_1870


def get_running_names():
    """
    The running 3-month windows, ordered by their centre month (DJF first).

    Returns:
        - names (list of str): window names
    """

    ## the middle month of each 3-month window
    centres = dict()
    for name, months in MONTH_SETS.items():
        if len(months) == 3:
            centres[name] = months[1]
        else:
            pass

    ## sorted by that month
    names = sorted(centres, key=centres.get)

    return names


def plot_effects(effects, se, names, xlabel):
    """
    Bar chart of the 2080 effects of some 3-month windows, with the longer
    month sets as horizontal lines.

    Args:
        - effects (xr.Dataset): from get_effects, in END_YEAR, dims (month_set,)
        - se (xr.Dataset): their standard errors, dims (month_set,)
        - names (list of str): the 3-month windows, in the order drawn
        - xlabel (str): x-axis label

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one bar position per window, in the order given
    x = np.arange(len(names))

    ## the longer sets as lines: name -> line style
    long_sets = {"all": "-", "Jun-Dec": "--", "Jan-May": ":"}

    ## two rows: skewness, then the warm and cold contributions
    fig, axs = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)

    ## top: skewness, with standard errors
    ax = axs[0]
    ax.bar(
        x,
        effects["skew"].sel(month_set=names),
        yerr=se["skew"].sel(month_set=names),
        color="0.5",
        width=0.7,
    )

    ## the longer sets' skewness effects
    for name, ls in long_sets.items():
        ax.axhline(float(effects["skew"].sel(month_set=name)), c="k", ls=ls, lw=1)
    ax.set_ylabel("effect on skewness")

    ## bottom: warm and cold contributions side by side, with standard errors
    ax = axs[1]

    ## colors, and bar offsets from the centre month
    colors = dict(warm="tab:red", cold="tab:blue")
    offsets = dict(warm=-0.18, cold=0.18)
    for stat in ["warm", "cold"]:

        ## this contribution's bars, beside the other's
        ax.bar(
            x + offsets[stat],
            effects[stat].sel(month_set=names),
            yerr=se[stat].sel(month_set=names),
            color=colors[stat],
            width=0.35,
            label=stat,
        )

        ## the longer sets' effects on this contribution
        for name, ls in long_sets.items():
            ax.axhline(
                float(effects[stat].sel(month_set=name)), c=colors[stat], ls=ls, lw=1
            )

    ## labels
    ax.set_ylabel("effect on contribution (K$^2$)")
    ax.legend(fontsize=8, loc="best")

    ## legend for the line styles, on the top panel
    for name, ls in long_sets.items():
        axs[0].plot([], [], c="k", ls=ls, lw=1, label=name)
    axs[0].legend(fontsize=8, loc="best", title="R fixed in", title_fontsize=8)

    ## zero lines, and the windows' names at their centre months
    for ax in axs:
        ax.axhline(0, c="k", lw=0.5)

    ## ticks, axis label and title
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(names, fontsize=8)
    axs[1].set_xlabel(xlabel)

    ## title: what the effect is
    axs[0].set_title(
        f"Effect of R's change since {REF_YEAR}, in {END_YEAR} (control − experiment)",
        fontsize=9,
    )

    ## tidy
    fig.tight_layout()

    return fig


def plot_effects_time(effects, q):
    """
    Effects over time (REF_YEAR to END_YEAR), one column per experiment in
    OVER_TIME_SETS: on the variance of DJF T (total contribution, K^2) and its
    skewness, with the 10-90% range over the simulated copies shaded; and on
    the warm (red) and cold (blue) contributions (K^2).

    Args:
        - effects (xr.Dataset): from get_effects, dims (month_set, year)
        - q (xr.Dataset): their quantiles over copies, dims (quantile,
          month_set, year)

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: variance, skewness, warm and cold; one column per experiment
    fig, axs = plt.subplots(
        3,
        len(OVER_TIME_SETS),
        figsize=(11, 5.5),
        sharex=True,
        sharey="row",
        layout="constrained",
    )

    ## the two rows with a range: statistic -> y-axis label
    range_rows = dict(total="variance (K$^2$)", skew="skewness")

    ## draw each column
    for j, (name, label) in enumerate(OVER_TIME_SETS.items()):
        e = effects.sel(month_set=name)
        q_set = q.sel(month_set=name)
        year = e["year"]

        ## variance and skewness: mean, with the 10-90% range shaded
        for i, stat in enumerate(range_rows):
            ax = axs[i, j]
            ax.fill_between(
                year,
                q_set[stat].sel(quantile=QUANTILES[0]),
                q_set[stat].sel(quantile=QUANTILES[1]),
                color="0.85",
                lw=0,
            )
            ax.plot(year, e[stat], c="k")

        ## warm and cold contributions in one panel
        ax = axs[2, j]
        ax.plot(year, e["warm"], c="tab:red", label="warm")
        ax.plot(year, e["cold"], c="tab:blue", label="cold")

        ## zero lines, and the column title
        for ax in axs[:, j]:
            ax.axhline(0, c="gray", lw=0.5)
        axs[0, j].set_title(f"effect of {label}", fontsize=10)

    ## row labels
    for i, ylabel in enumerate(range_rows.values()):
        axs[i, 0].set_ylabel(ylabel)
    axs[2, 0].set_ylabel("warm, cold (K$^2$)")

    ## one legend: the lines and the shaded range
    axs[2, 0].fill_between([], [], [], color="0.85", lw=0, label="10-90% of copies")
    fig.legend(
        *axs[2, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )

    return fig


def plot_dR():
    """
    R(T) in END_YEAR minus REF_YEAR by calendar month, for anomalies of -2,
    -1, +1, +2 standard deviations (src.ro.get_R_at).

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## the case's fits and data
    case_dir = get_case_dir(CASE)
    fits = xr.open_dataset(f"{case_dir}/fits.nc")
    data = xr.open_dataset(f"{case_dir}/data.nc")

    ## anomaly sizes (standard deviations) and their colors: cold blue, warm red
    sizes = [-2, -1, 1, 2]
    colors = ["tab:blue", "lightskyblue", "lightsalmon", "tab:red"]

    ## one line per anomaly size
    fig, ax = plt.subplots(figsize=(5, 3))
    months = np.arange(1, 13)
    for n_sigma, color in zip(sizes, colors):
        R = src.ro.get_R_at(fits, data, n_sigma)
        dR = R.sel(year=END_YEAR) - R.sel(year=REF_YEAR)
        ax.plot(months, dR, c=color, marker="o", ms=3, label=f"T = {n_sigma:+d}σ")

    ## zero line, and the months' initials
    ax.axhline(0, c="k", lw=0.5)
    ax.set_xticks(months)
    ax.set_xticklabels([calendar.month_abbr[m][0] for m in months])

    ## labels
    ax.set_ylabel(f"R({END_YEAR}) − R({REF_YEAR}) (yr$^{{-1}}$)")
    ax.legend(fontsize=8, ncols=2)

    ## tidy
    fig.tight_layout()

    return fig


def write_table(effects, se, ctrl_change, R_1870, path):
    """
    Text table of the 2080 effects and the two checks.

    Args:
        - effects, se (xr.Dataset): from get_effects, in END_YEAR, dims
          (month_set,)
        - ctrl_change (xr.Dataset): the control's change since REF_YEAR
        - R_1870 (xr.Dataset): the 1870 R experiment's effect since REF_YEAR
        - path (str): output file

    Returns:
        - None
    """

    ## header: what each column is
    lines = [
        f"Effects in {END_YEAR} of fixing R (R_1, R_2, R_3) to its {REF_YEAR} values "
        f"in some calendar months ({CASE}; control - experiment; mean ± standard error "
        "over 500 copies). warm, cold, total: contributions to the variance of "
        "DJF T (K^2); skew: skewness of DJF T.",
        "",
        f"{'months':>8}" + "".join(f"{s:>16}" for s in src.ro.EFFECT_STATS),
    ]

    ## one row per month set
    for name in MONTH_SETS:
        row = f"{name:>8}"
        for stat in src.ro.EFFECT_STATS:
            value = float(effects[stat].sel(month_set=name))
            error = float(se[stat].sel(month_set=name))
            row = row + f"{value:>10.3f} ±{error:.3f}"
        lines.append(row)

    ## check 1: the four seasons' sum against all months
    seasons_sum = effects.sel(month_set=SEASON_NAMES).sum("month_set")

    ## one line per statistic
    lines.append("")
    lines.append("Check: the four seasons' sum, all months, and their difference")
    for stat in src.ro.EFFECT_STATS:
        total = float(effects[stat].sel(month_set="all"))
        lines.append(
            f"{stat:>8}: sum {float(seasons_sum[stat]):.3f}, all {total:.3f}, "
            f"difference {float(seasons_sum[stat]) - total:.3f}"
        )

    ## check 1b: the same for the non-overlapping set with ASO
    seasons_sum = effects.sel(month_set=SEASON_NAMES_ASO).sum("month_set")

    ## one line per statistic
    lines.append("")
    lines.append(f"Check: the sum of {', '.join(SEASON_NAMES_ASO)}, all months")
    for stat in src.ro.EFFECT_STATS:
        total = float(effects[stat].sel(month_set="all"))
        lines.append(
            f"{stat:>8}: sum {float(seasons_sum[stat]):.3f}, all {total:.3f}, "
            f"difference {float(seasons_sum[stat]) - total:.3f}"
        )

    ## check 2: all months against the existing experiment fixed to 1870
    lines.append("")
    lines.append(
        f"Check: all months (fixed to {REF_YEAR}) against the R experiment fixed to "
        f"1870 (its effect in {END_YEAR} minus in {REF_YEAR}); the control's "
        f"change {REF_YEAR} -> {END_YEAR} for scale"
    )
    for stat in src.ro.EFFECT_STATS:
        lines.append(
            f"{stat:>8}: all {float(effects[stat].sel(month_set='all')):.3f}, "
            f"1870 experiment {float(R_1870[stat]):.3f}, "
            f"control change {float(ctrl_change[stat]):.3f}"
        )

    ## write, and echo to the log
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":

    ## the step to run
    step = sys.argv[1]
    if step == "simulate":
        simulate()
    elif step == "plot":

        ## the effects in every window, and in END_YEAR
        effects, se, q, ctrl_change, R_1870 = get_effects()
        effects_end = effects.sel(year=END_YEAR)
        se_end = se.sel(year=END_YEAR)

        ## the table and checks
        out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
        path = f"{out_dir}/season_R_effects{SUFFIX}.txt"
        write_table(effects_end, se_end, ctrl_change, R_1870, path)

        ## bars: the 12 running 3-month windows
        fig = plot_effects(
            effects_end,
            se_end,
            get_running_names(),
            f"3-month window in which R keeps its {REF_YEAR} values",
        )
        src.plot.save_fig(
            fig, f"season_R_effects{SUFFIX}", subdir="ro_sensitivity", png=True
        )

        ## bars: four non-overlapping windows, one of them ASO
        fig = plot_effects(
            effects_end,
            se_end,
            SEASON_NAMES_ASO,
            f"3-month window in which R keeps its {REF_YEAR} values",
        )
        src.plot.save_fig(
            fig, f"season_R_effects_4{SUFFIX}", subdir="ro_sensitivity", png=True
        )

        ## effects over time, with ranges over the copies
        fig = plot_effects_time(effects, q)
        src.plot.save_fig(
            fig, f"season_R_effects_time{SUFFIX}", subdir="ro_sensitivity", png=True
        )

        ## R's change by calendar month
        fig = plot_dR()
        src.plot.save_fig(
            fig, f"season_R_dR{SUFFIX}", subdir="ro_sensitivity", png=True
        )
    else:
        raise ValueError(f"unknown step {step}: use simulate or plot")
