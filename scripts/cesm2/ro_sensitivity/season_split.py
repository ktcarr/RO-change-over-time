"""
In which calendar months do R_o's and α's changes after 2010 lower the RO's
DJF skewness? (#17, for #14)

season_R.py found that R's effect on skewness after 2010 comes from Aug-Jan,
mostly ASO. term_split.py (#16) found that R_o and α lower skewness equally
(-0.17 each), R_o mostly through its T^2 term and α through its T^1 and T^2
terms. This script splits each part's effect by season:
    - coefs: the seasonal cycles of R, R_o = R + α and -α (T^1, T^2, T^3
      coefficients; ac1's fits.nc and alpha.nc, net heat flux, H = 50 m) in
      1870, 2010 and 2080, and their change from 2010 to 2080
    - experiments: each part's change since 2010 removed in some calendar
      months only (src.ro.restrict_part_to_months, then
      src.ro.remove_change_in_R), for season_R.py's month sets (the 12 running
      3-month windows, Jun-Dec, Jan-May, Aug-Jan, all months); and in ASO, the
      T^1 and T^2 terms alone
Experiment names: <part>_<month set> and <part>_<term>_ASO, part Ro or alpha.

Only the windows from 2010 on are simulated, each with the control's seed and
initial condition, so effects are paired differences (control minus
experiment in 2080; mean and standard error over the 500 copies,
src.ro.get_effect_and_se).

Caveats (as season_R.py): with one harmonic, removing a change in some months
gives a stepwise seasonal cycle the fit never produced; the RO's seasonal phase
of skewness in 2080 is off (docs/reports/ro_robustness.md).

Steps (first command-line argument):
    - coefs: SAVE_FP/ro_sensitivity/season_split_coefs.png/pdf (T^1-T^3 in
      1870, 2010, 2080 and their change) and season_split_coefs_compact.png/pdf
      (T^1 and T^2 in 2010, their change to 2080, and its annual and Aug-Jan
      means; laid out like the effects figure; for "early" also T^3)
    - simulate: SAVE_FP/ro_sensitivity/ac1_seasonsplit/sims_<experiment>.nc
      (T_3 only, float32); experiments already simulated are skipped
    - plot: SAVE_FP/ro_sensitivity/season_split_effects.png/pdf (effects in
      2080 on DJF skewness and on the warm and cold contributions to the DJF
      variance, by running 3-month window, R_o and α, with season_R.py's R for
      reference) and season_split_effects.txt (the numbers, the ASO term
      experiments, and the checks: all months against term_split.py's Ro_all
      and alpha_all, and the four non-overlapping windows' sum against all
      months)

Period (optional second command-line argument, src.ro.PERIODS): "late" (the
default) is 2010 -> 2080 as above; "early" repeats everything for 1870 ->
2010 (#18), with tag ac1_seasonsplit_early, season_R.py's and term_split.py's
early experiments for reference, and output names ending in _early.

Case (optional third command-line argument, src.ro.get_split_case): ac1 by
default; another case (e.g. ac2, ac1_t50) uses its own fits and control, tags
<case>_..., and output names ending in _<case> after the period's suffix.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python ro_sensitivity/season_split.py coefs [early [case]]
    python ro_sensitivity/season_split.py simulate [early [case]]
    python ro_sensitivity/season_split.py plot [early [case]]
"""

import calendar
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import ro_tools.plot

import src.plot
import src.ro

## the case table and season_R.py's month sets (both next to this script;
## Python puts the script's folder on the import path)
import cases
import season_R

## the period (late: 2010 -> 2080, early: 1870 -> 2010), from the optional
## second command-line argument
PERIOD = src.ro.get_period(sys.argv)
PERIOD_SUFFIX = PERIOD["suffix"]

## the case whose fits and control are reused, this test's folder, and the
## folders of the experiments it is checked against (the same period's)
## (the case is the optional third argument; ac1 by default)
CASE, CASE_SUFFIX = src.ro.get_split_case(sys.argv)
TAG = f"{CASE}_seasonsplit" + PERIOD_SUFFIX
TAG_TERMS = f"{CASE}_terms" + PERIOD_SUFFIX
TAG_SEASON_R = f"{CASE}_seasonR" + PERIOD_SUFFIX

## the suffix of the output files: the period's, then the case's (none for ac1)
SUFFIX = PERIOD_SUFFIX + CASE_SUFFIX

## the reference window, and the window the effects are reported in
REF_YEAR = PERIOD["ref_year"]
END_YEAR = PERIOD["end_year"]

## the windows whose seasonal cycles are drawn
COEF_YEARS = [1870, 2010, 2080]

## the terms in the compact coefficient figure: param -> row label; before
## 2010 also the cubic term, whose change (weaker cubic damping, from R_o)
## carries R's Aug-Oct effect on the variance while R's linear change is ~0
COMPACT_TERMS = dict(T1="Linear (T$^1$)", T2="Quadratic (T$^2$)")
if PERIOD["name"] == "early":
    COMPACT_TERMS["T3"] = "Cubic (T$^3$)"
else:
    pass

## the parts in the compact coefficient figure: name -> (label, color), in the
## effects figure's colors (-α is α's part of R, so R = R_o + (-α))
COMPACT_PARTS = dict(
    Ro=(r"R$_o$", "tab:blue"),
    alpha=(r"$-\alpha$ (net flux)", "tab:red"),
    R=("R", "0.5"),
)

## the month sets averaged for the compact figure's bars: name -> label
MEAN_SETS = {"all": "Annual\nmean", "Aug-Jan": "Aug–\nJan"}

## the month sets (name -> calendar months), from season_R.py
MONTH_SETS = season_R.MONTH_SETS

## the running 3-month windows (the first 12 sets), and their centre months
RUNNING_SETS = list(MONTH_SETS)[:12]

## the four non-overlapping windows covering the year (their sum is checked
## against all months)
SEASONS_4 = ["NDJ", "FMA", "MJJ", "ASO"]

## the terms removed alone in ASO
ASO_TERMS = ["T1", "T2"]

## the parts: label and bar/line color
PARTS = dict(Ro=(r"R$_o$", "tab:blue"), alpha=(r"$\alpha$ (net flux)", "tab:red"))

## the effects in the table: name in src.ro.EFFECT_STATS -> label
SHOW_STATS = dict(
    total="DJF variance (K$^2$)",
    skew="DJF skewness",
    warm="Warm contribution (K$^2$)",
    cold="Cold contribution (K$^2$)",
)

## the effects in the figure, top to bottom
FIG_STATS = ["total", "skew"]

## the long month sets shown as bars next to the seasonal curves in the
## effects figure: name -> bar group label
LONG_SETS = {"all": "All\nmonths", "Aug-Jan": "Aug–\nJan"}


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


def load_parts():
    """
    The case's fits (CASE), and the coefficients of R, R_o and -α.

    Returns:
        - fits (xr.Dataset): fitted parameters (fits.nc)
        - parts (dict): "R", "Ro", "alpha" -> xr.DataArray, dims (year, cycle,
          param); R and R_o have param T1-T3, -α (named "alpha", the part of R
          that α's change is removed from) has T1-T3 and h
    """

    ## the fits, and α from the net heat flux (alpha.nc, H = 50 m)
    case_dir = get_case_dir(CASE)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"].load()

    ## R, and R_o = R + α on R's terms (as simulate_case.py)
    R = src.ro.get_R_coefs(fits)
    parts = dict(R=R, Ro=R + alpha.sel(param=src.ro.R_PARAMS))

    ## α's part of R (and of F1, through its h term) is -α
    parts["alpha"] = -alpha

    return fits, parts


def plot_coefs(parts):
    """
    Seasonal cycles of R, R_o and -α in COEF_YEARS, and their change from
    REF_YEAR to END_YEAR: rows T^1, T^2, T^3; columns R, R_o, -α, change.

    Args:
        - parts (dict): from load_parts

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## the parts drawn, with column titles and colors for the change column
    cols = dict(
        R=("R", "0.3"), Ro=(r"R$_o$", "tab:blue"), alpha=(r"$-\alpha$", "tab:red")
    )

    ## rows: terms; columns: parts and the change
    params = src.ro.R_PARAMS
    fig, axs = plt.subplots(
        len(params), len(cols) + 1, figsize=(10, 6), sharex=True, sharey="row"
    )

    ## calendar months (1-12) on x, and the windows' line colors
    month = np.arange(1, 13)
    year_colors = plt.cm.viridis(np.linspace(0, 0.85, len(COEF_YEARS)))

    ## loop over terms and parts
    for i, param in enumerate(params):
        for j, (name, (title, color)) in enumerate(cols.items()):
            x = parts[name].sel(param=param)

            ## one curve per window
            for year, year_color in zip(COEF_YEARS, year_colors):
                axs[i, j].plot(month, x.sel(year=year), c=year_color, label=str(year))

            ## the change, in the last column
            change = x.sel(year=END_YEAR) - x.sel(year=REF_YEAR)
            axs[i, -1].plot(month, change, c=color, label=title)

            ## the top row's titles
            if i == 0:
                axs[i, j].set_title(title)
            else:
                pass

        ## the last column's title, and the term on the left
        axs[0, -1].set_title(f"{END_YEAR} $-$ {REF_YEAR}")
        axs[i, 0].set_ylabel(f"{param} coefficient (yr$^{{-1}}$)", fontsize=8)

    ## zero lines, and the ASO months shaded
    for ax in axs.flat:
        ax.axhline(0, c="k", lw=0.5)
        ax.axvspan(7.5, 10.5, color="0.9", zorder=0)

        ## month initials on x
        ax.set_xticks(month)
        ax.set_xticklabels([calendar.month_abbr[m][0] for m in month], fontsize=7)

    ## legends: windows, and the parts in the change column
    axs[0, 0].legend(fontsize=7)
    axs[0, -1].legend(fontsize=7)

    ## tight layout
    fig.tight_layout()

    return fig


def plot_coefs_compact(parts):
    """
    The linear and quadratic (and, before 2010, cubic) coefficients of R_o,
    -α and R: their seasonal
    cycle in REF_YEAR and in END_YEAR (left, same y scale), its change
    (middle), and that change averaged over the year and over Aug-Jan (right,
    bars). Rows: COMPACT_TERMS.
    Laid out like plot_effects.

    Args:
        - parts (dict): from load_parts

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## one row per term: the two windows' cycles, change, bars of the change's
    ## means
    n_row = len(COMPACT_TERMS)
    fig, axs = plt.subplots(
        n_row,
        4,
        figsize=(8.8, 2.35 * n_row),
        sharex="col",
        gridspec_kw=dict(width_ratios=[2.8, 2.8, 2.8, 1.2]),
    )

    ## the two windows' panels share each row's y scale
    for i in range(n_row):
        axs[i, 1].sharey(axs[i, 0])

    ## calendar months (1-12) on x, and the bars' positions (one group per
    ## month set, one bar per part)
    month = np.arange(1, 13)
    x_bar = np.arange(len(MEAN_SETS))
    width = 0.27

    ## loop over rows (terms) and parts
    for i, (param, row_label) in enumerate(COMPACT_TERMS.items()):
        for k, (name, (label, color)) in enumerate(COMPACT_PARTS.items()):
            x = parts[name].sel(param=param)

            ## the two windows' cycles, and the change
            x_ref = x.sel(year=REF_YEAR)
            x_end = x.sel(year=END_YEAR)
            change = x_end - x_ref

            ## all as curves (the label once, for the legend)
            axs[i, 0].plot(month, x_ref, c=color, marker="o", ms=2.5, lw=1.2)
            axs[i, 1].plot(month, x_end, c=color, marker="o", ms=2.5, lw=1.2)
            axs[i, 2].plot(
                month, change, c=color, marker="o", ms=2.5, lw=1.2, label=label
            )

            ## the change averaged over each month set, as bars
            for g, set_name in enumerate(MEAN_SETS):
                months = MONTH_SETS[set_name]
                mean = float(change.isel(cycle=np.array(months) - 1).mean())
                axs[i, 3].bar(x_bar[g] + (k - 1) * width, mean, width, color=color)

        ## zero lines in every panel, few y ticks, small tick labels
        for ax in axs[i]:
            ax.axhline(0, c="k", lw=0.5)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=7)

        ## Aug-Oct shaded in the seasonal panels, and the row's label
        for ax in axs[i, :3]:
            ax.axvspan(7.5, 10.5, color="0.9", zorder=0)
        axs[i, 0].set_ylabel(f"{row_label}\ncoefficient (yr$^{{-1}}$)", fontsize=8)

    ## every third month on x, by abbreviation
    for ax in axs[-1, :3]:
        ax.set_xticks(month[::3])
        ax.set_xticklabels([calendar.month_abbr[m] for m in month[::3]])

    ## the bar groups' labels
    axs[-1, 3].set_xticks(x_bar)
    axs[-1, 3].set_xticklabels(list(MEAN_SETS.values()))

    ## column titles: the two windows
    axs[0, 0].set_title(f"{REF_YEAR}", fontsize=9)
    axs[0, 1].set_title(f"{END_YEAR}", fontsize=9)

    ## and the change, as curves and as means
    axs[0, 2].set_title(f"Change ({END_YEAR} $-$ {REF_YEAR})", fontsize=9)
    axs[0, 3].set_title("Change, means", fontsize=9)

    ## legend below the panels, so it covers no curve
    handles, labels = axs[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)

    ## tight layout, leaving room for the legend
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    return fig


def get_experiment_fits(fits, parts):
    """
    The experiments' parameters: each part's change since REF_YEAR removed in
    some months (all its terms, for each month set), or in one term in ASO.

    Args:
        - fits (xr.Dataset): fitted parameters, windows from REF_YEAR on
        - parts (dict): from load_parts, windows from REF_YEAR on

    Returns:
        - fits_fixed (dict): experiment name -> xr.Dataset of parameters
    """

    ## each part and month set
    fits_fixed = dict()
    for part_name in PARTS:
        for set_name, months in MONTH_SETS.items():

            ## the part's change kept in these months only, then removed
            part = src.ro.restrict_part_to_months(
                parts[part_name], months, ref_year=REF_YEAR
            )
            fits_fixed[f"{part_name}_{set_name}"] = src.ro.remove_change_in_R(
                fits, part, ref_year=REF_YEAR
            )

        ## one term at a time, in ASO
        for param in ASO_TERMS:
            part = parts[part_name].sel(param=[param])
            part = src.ro.restrict_part_to_months(
                part, MONTH_SETS["ASO"], ref_year=REF_YEAR
            )
            fits_fixed[f"{part_name}_{param}_ASO"] = src.ro.remove_change_in_R(
                fits, part, ref_year=REF_YEAR
            )

    return fits_fixed


def simulate():
    """
    Simulate each experiment in the windows from REF_YEAR on, and save T_3.

    Returns:
        - None
    """

    ## the case's settings, data (for the initial condition), fits and parts
    case = cases.CASES[CASE]
    data = xr.open_dataset(f"{get_case_dir(CASE)}/data.nc").load()
    fits, parts = load_parts()

    ## only the windows from the reference to the end (the others aren't used)
    fits = fits.sel(year=slice(REF_YEAR, END_YEAR))
    for name in parts:
        parts[name] = parts[name].sel(year=slice(REF_YEAR, END_YEAR))

    ## the model and simulation settings, as in simulate_case.py
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )
    sim_kwargs = dict(src.ro.SIM_KWARGS, noise_scale=case["noise_scale"])

    ## the same initial condition as the control
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## output folder on scratch, linked from the results folder like the others
    out_dir = get_case_dir(TAG)
    scratch_dir = f"/glade/derecho/scratch/kcarr/ro_sensitivity/{TAG}"
    os.makedirs(scratch_dir, exist_ok=True)

    ## the link, unless it's there already
    if os.path.exists(out_dir):
        pass
    else:
        os.symlink(scratch_dir, out_dir)

    ## simulate each experiment not yet simulated (delete a file to redo it)
    fits_fixed = get_experiment_fits(fits, parts)
    for name, fits_exp in fits_fixed.items():
        path = f"{out_dir}/sims_{name}.nc"
        if os.path.exists(path):
            print(f"exists: {name}", flush=True)
        else:

            ## T in single precision (as simulate_case.py)
            sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
            sims[["T_3"]].astype(np.float32).to_netcdf(path)
            print(f"simulated: {name}", flush=True)

    return None


def get_effect(path, sims_ctrl, T_scale):
    """
    An experiment's effect in END_YEAR, with its standard error.

    Args:
        - path (str): the experiment's simulation file
        - sims_ctrl (xr.Dataset): the control's simulations in END_YEAR
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - effect (xr.Dataset): src.ro.EFFECT_STATS, no year dim
        - se (xr.Dataset): their standard errors
    """

    ## the experiment in END_YEAR, and its paired effect
    sims = xr.open_dataset(path).sel(year=[END_YEAR])
    effect, se = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

    ## drop the single window
    effect = effect.squeeze("year", drop=True)
    se = se.squeeze("year", drop=True)

    return effect, se


def get_effects():
    """
    Effects in END_YEAR of this script's experiments, of season_R.py's (R in
    the running windows and all months), and of term_split.py's Ro_all and
    alpha_all (for the check).

    Returns:
        - effects (dict): name -> (effect, se); season_R.py's named
          R_<month set>, term_split.py's <name>_terms
    """

    ## T's scale, and the control in the shown window
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[END_YEAR])

    ## this script's experiments: parts by month set, and the ASO terms
    effects = dict()
    for part_name in PARTS:
        names = []
        for set_name in MONTH_SETS:
            names.append(f"{part_name}_{set_name}")
        for param in ASO_TERMS:
            names.append(f"{part_name}_{param}_ASO")

        ## each one's effect
        for name in names:
            path = f"{get_case_dir(TAG)}/sims_{name}.nc"
            effects[name] = get_effect(path, sims_ctrl, T_scale)

    ## season_R.py's R experiments, for reference
    for set_name in RUNNING_SETS + list(LONG_SETS):
        path = f"{get_case_dir(TAG_SEASON_R)}/sims_{set_name}.nc"
        effects[f"R_{set_name}"] = get_effect(path, sims_ctrl, T_scale)

    ## term_split.py's all-terms experiments, for the check
    for name in ["Ro_all", "alpha_all"]:
        path = f"{get_case_dir(TAG_TERMS)}/sims_{name}.nc"
        effects[f"{name}_terms"] = get_effect(path, sims_ctrl, T_scale)

    return effects


def plot_effects(effects):
    """
    Effects in END_YEAR by running 3-month window (at its centre month), for
    R_o, α and R (left), and of the long month sets (right, bars). Rows:
    FIG_STATS. Standard errors (at most 0.008 for skewness, 0.02 K^2 for the
    variance) are too small to show.

    Args:
        - effects (dict): from get_effects

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## one row per effect: seasonal curves (left), long-set bars (right)
    n_row = len(FIG_STATS)
    fig, axs = plt.subplots(
        n_row,
        2,
        figsize=(4.0, 2.35 * n_row),
        sharex="col",
        gridspec_kw=dict(width_ratios=[2.8, 1.2]),
    )

    ## the running windows' centre months (the window starting in month m is
    ## centred on m + 1), and the curves: R_o, α, R
    centre = np.arange(1, 13) % 12 + 1
    order = np.argsort(centre)
    curves = dict(PARTS, R=("R (season_R.py)", "0.5"))

    ## the bars' positions: one group per long set, one bar per curve
    x_bar = np.arange(len(LONG_SETS))
    width = 0.27

    ## loop over rows
    for i, stat in enumerate(FIG_STATS):
        ax = axs[i, 0]
        ax_bar = axs[i, 1]

        ## loop over curves
        for k, (part_name, (label, color)) in enumerate(curves.items()):

            ## effect of each running window
            values = []
            for set_name in RUNNING_SETS:
                effect, _ = effects[f"{part_name}_{set_name}"]
                values.append(float(effect[stat]))

            ## sorted by centre month
            ax.plot(
                centre[order],
                np.array(values)[order],
                c=color,
                marker="o",
                ms=2.5,
                lw=1.2,
                label=label,
            )

            ## the long sets' effects, as bars
            for g, set_name in enumerate(LONG_SETS):
                effect, _ = effects[f"{part_name}_{set_name}"]
                ax_bar.bar(
                    x_bar[g] + (k - 1) * width, float(effect[stat]), width, color=color
                )

        ## zero lines in both panels
        ax.axhline(0, c="k", lw=0.5)
        ax_bar.axhline(0, c="k", lw=0.5)

        ## Aug-Oct shaded (centre months), and the row's label
        ax.axvspan(7.5, 10.5, color="0.9", zorder=0)
        ax.set_ylabel(SHOW_STATS[stat], fontsize=8)

        ## few y ticks, small tick labels
        for a in [ax, ax_bar]:
            a.yaxis.set_major_locator(plt.MaxNLocator(4))
            a.tick_params(labelsize=7)

    ## every third month on x (the window's centre month), by abbreviation
    month = np.arange(1, 13, 3)
    axs[-1, 0].set_xticks(month)
    axs[-1, 0].set_xticklabels([calendar.month_abbr[m] for m in month])

    ## the bar groups' labels
    axs[-1, 1].set_xticks(x_bar)
    axs[-1, 1].set_xticklabels(list(LONG_SETS.values()))

    ## x label, and the titles
    axs[-1, 0].set_xlabel("Centre month of 3-month window", fontsize=8)
    axs[0, 0].set_title(f"Effect ({END_YEAR} $-$ {REF_YEAR})", fontsize=9)
    axs[0, 1].set_title("Longer sets", fontsize=9)

    ## legend below the panels, so it covers no curve
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)

    ## tight layout, leaving room for the legend
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    return fig


def write_table(effects, path):
    """
    Write the effects in END_YEAR, the ASO term experiments and the checks to
    a text file.

    Args:
        - effects (dict): from get_effects
        - path (str): output file

    Returns:
        - None
    """

    ## one line per experiment and effect (this script's and the R ones)
    lines = [f"effect in {END_YEAR}, change since {REF_YEAR} removed in some months"]
    lines.append("experiment          stat   effect     se")
    for name, (effect, se) in effects.items():
        for stat in SHOW_STATS:
            e = float(effect[stat])
            s = float(se[stat])
            lines.append(f"{name:19s} {stat:5s} {e:8.3f} {s:7.3f}")

    ## check 1: all months against term_split.py (the same experiment)
    lines.append("")
    lines.append("check: all months vs term_split.py (should be equal)")
    for part_name in PARTS:
        for stat in SHOW_STATS:
            e = float(effects[f"{part_name}_all"][0][stat])
            e_terms = float(effects[f"{part_name}_all_terms"][0][stat])
            lines.append(f"  {part_name:6s} {stat:5s} {e:8.3f} {e_terms:8.3f}")

    ## check 2: the four non-overlapping windows' sum against all months
    lines.append("")
    lines.append(f"check: sum over {', '.join(SEASONS_4)} vs all months")
    for part_name in PARTS:
        for stat in SHOW_STATS:

            ## the four windows' effects summed
            total = 0.0
            for set_name in SEASONS_4:
                total = total + float(effects[f"{part_name}_{set_name}"][0][stat])

            ## against the all-months effect
            e_all = float(effects[f"{part_name}_all"][0][stat])
            lines.append(f"  {part_name:6s} {stat:5s} {total:8.3f} {e_all:8.3f}")

    ## write, and echo
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## the analyses' plot style (white background, no frame or grid), as the
    ## repo's other figure scripts
    ro_tools.plot.set_plot_style()

    ## the step to run, and where the figures and table go
    step = sys.argv[1]
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    if step == "coefs":

        ## the seasonal cycles
        _, parts = load_parts()
        fig = plot_coefs(parts)
        src.plot.save_fig(
            fig, f"season_split_coefs{SUFFIX}", subdir="ro_sensitivity", png=True
        )

        ## the compact version: COMPACT_TERMS, REF_YEAR, END_YEAR and change
        fig = plot_coefs_compact(parts)
        src.plot.save_fig(
            fig,
            f"season_split_coefs_compact{SUFFIX}",
            subdir="ro_sensitivity",
            png=True,
        )

    elif step == "simulate":
        simulate()

    elif step == "plot":

        ## effects, table and figure
        effects = get_effects()
        write_table(effects, f"{out_dir}/season_split_effects{SUFFIX}.txt")
        fig = plot_effects(effects)
        src.plot.save_fig(
            fig, f"season_split_effects{SUFFIX}", subdir="ro_sensitivity", png=True
        )

    else:
        raise ValueError(f"step must be 'coefs', 'simulate' or 'plot', not {step!r}")
