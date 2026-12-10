"""
Which of R_o's and α's terms lower the RO's skewness after 2010? (#16, for #14)

In the ac1 fits, R_o carries most of the drop in R's T^2 term after 2010, yet
removing R_o's change and removing α's change lower DJF skewness by about the
same amount. These experiments remove each part's change since 2010 one term
at a time, to see which terms carry each part's effect:
    - Ro_<term>: R_o's change removed in one term (T1, T2 or T3), or in all
      three (Ro_all); R_o = R + α (net heat flux, 50 m), as in simulate_case.py
    - alpha_<term>: α's change removed in one term (T1, T2, T3 or h), in its T
      terms only (alpha_Tall), or in all four (alpha_all)
    - R: R's T, T^2 and T^3 terms fixed to 2010 (src.ro.fix_terms); since
      R = R_o - α on these terms, Ro_all and alpha_Tall should add up to it if
      the effects are linear in the parts
The reference window is 2010 (as in season_R.py), so the effects in 2080 are
those of the changes after 2010. α is read from the ac1 case's alpha.nc (its
constant is left out, as in the existing experiments; fix_constant.py showed
it barely matters).

Every window from the reference to the shown one is simulated with the control's seed and initial condition, so
effects are paired differences, control minus experiment, per copy
(src.ro.get_effect_by_copy). Sums of effects (all single terms; Ro_all +
alpha_Tall) are summed copy by copy, so their standard errors account for the
copies' correlation.

Steps (first command-line argument):
    - simulate: SAVE_FP/ro_sensitivity/ac1_terms/sims_<experiment>.nc (T_3
      only, float32)
    - plot: SAVE_FP/ro_sensitivity/term_split_effects.png/pdf, the 2080 effects
      on DJF skewness and on the warm and cold contributions to the DJF
      variance; term_split_effects.txt, the same numbers, and the checks: the
      all-terms effects against the existing 1870-referenced experiments'
      2080 minus 2010 effects; term_split_variance.png/pdf and
      term_split_skewness.png/pdf, the summary groups only (summed, all
      terms, R), for the DJF variance and skewness

Period (optional second command-line argument, src.ro.PERIODS): "late" (the
default) is 2010 -> 2080 as above; "early" repeats everything for 1870 ->
2010 (#18), with tag ac1_terms_early and output names ending in _early. Its
check against the 1870-referenced experiments compares the same experiment
twice, so the two must agree exactly.

Case (optional third command-line argument, src.ro.get_split_case): ac1 by
default; another case (e.g. ac2, ac1_t50) uses its own fits and control, tags
<case>_..., and output names ending in _<case> after the period's suffix.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python ro_sensitivity/term_split.py simulate [early [case]]
    python ro_sensitivity/term_split.py plot [early [case]]
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import ro_tools.plot

import src.data
import src.plot
import src.ro

## the case table (cases.py, next to this script; Python puts the script's
## folder on the import path), as simulate_case.py
import cases

## the period (late: 2010 -> 2080, early: 1870 -> 2010), from the optional
## second command-line argument
PERIOD = src.ro.get_period(sys.argv)

## the case whose fits and control are reused (optional third argument; ac1
## by default), and this test's folder
CASE, CASE_SUFFIX = src.ro.get_split_case(sys.argv)
TAG = f"{CASE}_terms" + PERIOD["suffix"]

## the experiments' reference window: the changes after it are removed
REF_YEAR = PERIOD["ref_year"]

## the window whose effects are shown
SHOW_YEAR = PERIOD["end_year"]

## the suffix of the output files: the period's, then the case's (none for ac1)
SUFFIX = PERIOD["suffix"] + CASE_SUFFIX

## the terms of each part, by the experiment-name suffix
RO_SUBSETS = dict(T1=["T1"], T2=["T2"], T3=["T3"], all=src.ro.R_PARAMS)
ALPHA_SUBSETS = dict(
    T1=["T1"],
    T2=["T2"],
    T3=["T3"],
    h=["h"],
    Tall=src.ro.R_PARAMS,
    all=src.ro.FLUX_PARAMS,
)

## the single terms (summed to check additivity), and the bar groups in the
## figure: label -> (R_o experiment, α experiment), None where there's none
SINGLE_TERMS = dict(Ro=["T1", "T2", "T3"], alpha=["T1", "T2", "T3", "h"])
GROUPS = {
    "T$^1$": ("Ro_T1", "alpha_T1"),
    "T$^2$": ("Ro_T2", "alpha_T2"),
    "T$^3$": ("Ro_T3", "alpha_T3"),
    "h": (None, "alpha_h"),
    "sum of\nsingle terms": ("Ro_sum", "alpha_sum"),
    "all terms": ("Ro_all", "alpha_all"),
}

## bar colors: R_o and α, and R with the sum of its parts
BAR_COLORS = dict(Ro="tab:blue", alpha="tab:red", R="0.4", R_sum="0.75")

## the effects shown: name in src.ro.EFFECT_STATS -> axis label
SHOW_STATS = dict(
    skew="DJF skewness",
    warm="Warm contribution\nto DJF variance (K$^2$)",
    cold="Cold contribution\nto DJF variance (K$^2$)",
)

## the existing experiments (1870-referenced, in the ac1 folder) that the
## all-terms experiments are checked against
CHECKS = dict(Ro_all="Ro", alpha_all="alpha_nhf")
CHECK_YEARS = [REF_YEAR, SHOW_YEAR]

## the experiments whose skewness is compared with an amplitude-only scaling
## (get_scaling_check)
SCALING_EXPERIMENTS = ["Ro_T1", "alpha_T1", "Ro_T2", "alpha_T2", "Ro_all", "alpha_all"]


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


def get_experiment_fits(fits, alpha):
    """
    The experiments' parameters: each part's change since REF_YEAR removed in
    some of its terms, and R fixed to REF_YEAR.

    Args:
        - fits (xr.Dataset): the case's fitted parameters (fits.nc)
        - alpha (xr.DataArray): the net heat flux feedback α, dims (year,
          cycle, param), param = src.ro.FLUX_PARAMS (alpha.nc)

    Returns:
        - fits_fixed (dict): experiment name -> xr.Dataset of parameters
    """

    ## R_o = R + α on R's terms (as in simulate_case.py)
    part_Ro = src.ro.get_R_coefs(fits) + alpha.sel(param=src.ro.R_PARAMS)

    ## R_o's terms, one subset at a time
    fits_fixed = dict()
    for suffix, params in RO_SUBSETS.items():
        part = part_Ro.sel(param=params)
        fits_fixed[f"Ro_{suffix}"] = src.ro.remove_change_in_R(
            fits, part, ref_year=REF_YEAR
        )

    ## α's terms (its part of R and F1 is -α), one subset at a time
    for suffix, params in ALPHA_SUBSETS.items():
        part = -alpha.sel(param=params)
        fits_fixed[f"alpha_{suffix}"] = src.ro.remove_change_in_R(
            fits, part, ref_year=REF_YEAR
        )

    ## R's terms fixed to REF_YEAR
    fits_fixed["R"] = src.ro.fix_terms(fits, src.ro.RO_TERMS["R"], ref_year=REF_YEAR)

    return fits_fixed


def simulate():
    """
    Build the experiments' parameters, simulate them in every window, and save
    T_3.

    Returns:
        - None
    """

    ## the case's settings and folder
    case = cases.CASES[CASE]
    case_dir = get_case_dir(CASE)

    ## its data, fits and α (net heat flux)
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"].load()

    ## only the windows from the reference to the shown one (the others
    ## aren't used)
    fits = fits.sel(year=slice(REF_YEAR, SHOW_YEAR))
    alpha = alpha.sel(year=slice(REF_YEAR, SHOW_YEAR))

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

    ## simulate each experiment, keeping T in single precision (as
    ## simulate_case.py)
    fits_fixed = get_experiment_fits(fits, alpha)
    for name, fits_exp in fits_fixed.items():
        sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
        sims[["T_3"]].astype(np.float32).to_netcdf(f"{out_dir}/sims_{name}.nc")
        print(f"simulated: {name}", flush=True)

    return None


def mean_and_se(diff):
    """
    Mean over copies, and its standard error, of per-copy effects.

    Args:
        - diff (xr.Dataset): per-copy effects (src.ro.get_effect_by_copy), NaN
          where a copy diverged, dims (..., member)

    Returns:
        - effect (xr.Dataset): mean over the copies kept
        - se (xr.Dataset): std over copies / sqrt of the number kept
    """

    ## copies kept, mean and standard error (as src.ro.get_effect_and_se)
    n_kept = diff["total"].notnull().sum("member")
    effect = diff.mean("member")
    se = diff.std("member") / np.sqrt(n_kept)

    return effect, se


def get_effects():
    """
    Per-copy effects in SHOW_YEAR of every experiment, and of the sums used in
    the checks, reduced to mean and standard error.

    Returns:
        - effects (dict): name -> (effect, se), xr.Datasets of
          src.ro.EFFECT_STATS (no year dim); names: the experiments, Ro_sum and
          alpha_sum (the single terms summed), and R_sum (Ro_all + alpha_Tall)
    """

    ## T's scale and the control in the shown window
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[SHOW_YEAR])

    ## the experiments' names, from the subsets
    names = []
    for suffix in RO_SUBSETS:
        names.append(f"Ro_{suffix}")

    ## α's, then R
    for suffix in ALPHA_SUBSETS:
        names.append(f"alpha_{suffix}")
    names.append("R")

    ## per-copy effects (dims member), in the shown window
    diffs = dict()
    for name in names:
        sims = xr.open_dataset(f"{get_case_dir(TAG)}/sims_{name}.nc")
        diff = src.ro.get_effect_by_copy(sims_ctrl, sims.sel(year=[SHOW_YEAR]), T_scale)
        diffs[name] = diff.squeeze("year", drop=True)

    ## the single terms summed copy by copy, for each part
    for part, terms in SINGLE_TERMS.items():
        total = 0
        for term in terms:
            total = total + diffs[f"{part}_{term}"]
        diffs[f"{part}_sum"] = total

    ## R_o's and α's T-term changes together (R = R_o - α on these terms)
    diffs["R_sum"] = diffs["Ro_all"] + diffs["alpha_Tall"]

    ## mean and standard error of each
    effects = dict()
    for name, diff in diffs.items():
        effects[name] = mean_and_se(diff)

    return effects


def get_djf_std_and_skew(path, T_scale):
    """
    Standard deviation and skewness of DJF T in SHOW_YEAR, each per copy, then
    averaged over the copies that didn't diverge.

    Args:
        - path (str): a simulation file (T_3, dims year, time, member)
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - std (float): standard deviation of DJF-mean T (K)
        - skew (float): skewness of DJF-mean T
    """

    ## the shown window's simulations, and the copies to drop
    sims = xr.open_dataset(path).sel(year=[SHOW_YEAR]).load()
    diverged = src.ro.get_diverged(sims)

    ## per-copy statistics of the DJF means (K)
    T_djf = T_scale * src.data.get_djf(sims["T_3"])
    std = T_djf.std("time")
    skew = src.ro.get_djf_skew(sims, T_scale)

    ## averaged over the copies kept
    std = float(src.ro.mean_over_copies(std, diverged))
    skew = float(src.ro.mean_over_copies(skew, diverged))

    return std, skew


def get_scaling_check():
    """
    Does a term's effect on skewness come only from the change in ENSO's
    amplitude? Written in units of its standard deviation σ, T's equation has
    nonlinear coefficients R_2 σ and R_3 σ^2, so if one quadratic term dominated
    and nothing else changed, skewness would scale with σ. For each
    experiment, compare its skewness with the control's skewness times the
    ratio of their standard deviations.

    Returns:
        - lines (list of str): one line per experiment
    """

    ## T's scale, and the control's statistics
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    std_ctrl, skew_ctrl = get_djf_std_and_skew(f"{case_dir}/sims_ctrl.nc", T_scale)

    ## header, and the control's line
    lines = [f"amplitude-only scaling, {SHOW_YEAR}: std (K), skewness, and the"]
    lines.append("skewness predicted from the control's by the ratio of std")
    lines.append(f"  ctrl       std {std_ctrl:6.3f}  skew {skew_ctrl:7.3f}")

    ## one line per experiment
    for name in SCALING_EXPERIMENTS:
        path = f"{get_case_dir(TAG)}/sims_{name}.nc"
        std, skew = get_djf_std_and_skew(path, T_scale)

        ## the amplitude-only prediction
        predicted = skew_ctrl * std / std_ctrl
        lines.append(
            f"  {name:10s} std {std:6.3f}  skew {skew:7.3f}  predicted {predicted:7.3f}"
        )

    return lines


def get_checks():
    """
    The all-terms experiments (2010-referenced) against the existing
    1870-referenced ones: their effect in 2080 minus their effect in 2010.
    They differ only by the nonlinearity of the effects in the parameters.

    Returns:
        - lines (list of str): one line per check and effect
    """

    ## T's scale and the control
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

    ## one comparison per experiment
    lines = [
        f"check: {REF_YEAR}-referenced effect in {SHOW_YEAR} vs 1870-referenced "
        f"({SHOW_YEAR} - {REF_YEAR})"
    ]
    for new, old in CHECKS.items():

        ## the new experiment's effect in 2080
        sims_new = xr.open_dataset(f"{get_case_dir(TAG)}/sims_{new}.nc")
        effect_new, _ = src.ro.get_effect_and_se(
            sims_ctrl.sel(year=[SHOW_YEAR]), sims_new.sel(year=[SHOW_YEAR]), T_scale
        )

        ## the existing experiment's effects in 2010 and 2080, and their change
        sims_old = xr.open_dataset(f"{case_dir}/sims_{old}.nc")
        effect_old, _ = src.ro.get_effect_and_se(
            sims_ctrl.sel(year=CHECK_YEARS), sims_old.sel(year=CHECK_YEARS), T_scale
        )
        change_old = effect_old.sel(year=CHECK_YEARS[1]) - effect_old.sel(
            year=CHECK_YEARS[0]
        )

        ## one line per effect
        for stat in SHOW_STATS:
            e_new = float(effect_new[stat].sel(year=SHOW_YEAR))
            e_old = float(change_old[stat])
            lines.append(
                f"  {new:10s} vs {old:10s} {stat:5s} {e_new:8.3f} {e_old:8.3f}"
            )

    return lines


def plot_effects(effects):
    """
    Bars of the effects in SHOW_YEAR: one row per effect (SHOW_STATS); groups
    by term, R_o's and α's bars side by side, and a last group with R and the
    sum of its parts; ±1 standard error.

    Args:
        - effects (dict): from get_effects

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## one row per effect, shared x
    n_row = len(SHOW_STATS)
    fig, axs = plt.subplots(n_row, 1, figsize=(6.5, 2.0 * n_row), sharex=True)

    ## bar positions: one group per term, and a last group for R
    x = np.arange(len(GROUPS) + 1)
    width = 0.38

    ## loop over rows
    for ax, stat in zip(axs, SHOW_STATS):

        ## R_o's and α's bars in each term group (some are missing)
        for k, (name_Ro, name_alpha) in enumerate(GROUPS.values()):
            pairs = [(-1, name_Ro, "Ro"), (1, name_alpha, "alpha")]
            for offset, name, kind in pairs:
                if name is None:
                    pass
                else:
                    effect, se = effects[name]
                    ax.bar(
                        x[k] + offset * width / 2,
                        float(effect[stat]),
                        width,
                        yerr=float(se[stat]),
                        color=BAR_COLORS[kind],
                        capsize=2,
                    )

        ## the last group: R, and R_o's plus α's T-term effects
        for offset, name in [(-1, "R"), (1, "R_sum")]:
            effect, se = effects[name]
            ax.bar(
                x[-1] + offset * width / 2,
                float(effect[stat]),
                width,
                yerr=float(se[stat]),
                color=BAR_COLORS[name],
                capsize=2,
            )

        ## zero line, a divider between the single terms (T1-T3, h) and the
        ## summary groups, and the label
        ax.axhline(0, c="k", lw=0.8)
        ax.axvline(x[3] + 0.5, c="k", lw=0.5, ls=":")
        ax.set_ylabel(SHOW_STATS[stat], fontsize=8)

    ## group labels on the bottom row
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels(list(GROUPS) + ["R"], fontsize=8)

    ## title and legend, from proxy patches
    axs[0].set_title(
        f"Effect in {SHOW_YEAR} of removing the change since {REF_YEAR}", fontsize=9
    )

    ## one proxy patch per color, in BAR_COLORS order
    handles = []
    for color in BAR_COLORS.values():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color))

    ## their labels, then the legend
    labels = [
        r"R$_o$",
        r"$\alpha$ (net flux)",
        "R (fixed)",
        r"sum of R$_o$ + $\alpha$",
    ]
    axs[0].legend(handles, labels, fontsize=7, ncol=2)

    ## tight layout
    fig.tight_layout()

    return fig


def plot_summary(effects, stat, ylabel):
    """
    Bars of the effects in SHOW_YEAR on one statistic for the summary groups
    only: R_o's and α's single terms summed and all terms together, and R
    with the sum of its parts; ±1 standard error. A condensed plot_effects
    for the journal.

    Args:
        - effects (dict): from get_effects
        - stat (str): the statistic, in src.ro.EFFECT_STATS (e.g. "total",
          the warm plus cold contribution to the DJF variance, K^2, or "skew")
        - ylabel (str): its axis label

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## the summary groups: label -> (R_o experiment, α experiment)
    groups = {
        "sum of\nsingle terms": ("Ro_sum", "alpha_sum"),
        "all terms": ("Ro_all", "alpha_all"),
    }

    ## one panel; bar positions, one group each and a last group for R
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = np.arange(len(groups) + 1)
    width = 0.38

    ## R_o's and α's bars in each group
    for k, (name_Ro, name_alpha) in enumerate(groups.values()):
        for offset, name, kind in [(-1, name_Ro, "Ro"), (1, name_alpha, "alpha")]:
            effect, se = effects[name]
            ax.bar(
                x[k] + offset * width / 2,
                float(effect[stat]),
                width,
                yerr=float(se[stat]),
                color=BAR_COLORS[kind],
                capsize=2,
            )

    ## the last group: R, and R_o's plus α's T-term effects
    for offset, name in [(-1, "R"), (1, "R_sum")]:
        effect, se = effects[name]
        ax.bar(
            x[-1] + offset * width / 2,
            float(effect[stat]),
            width,
            yerr=float(se[stat]),
            color=BAR_COLORS[name],
            capsize=2,
        )

    ## zero line and axis label
    ax.axhline(0, c="k", lw=0.8)
    ax.set_ylabel(ylabel, fontsize=10)

    ## group names
    ax.set_xticks(x)
    ax.set_xticklabels(list(groups) + ["R"], fontsize=10)

    ## title
    ax.set_title(
        f"Effect in {SHOW_YEAR} of removing the change since {REF_YEAR}", fontsize=11
    )

    ## one proxy patch per color, in BAR_COLORS order, for the legend
    handles = []
    for color in BAR_COLORS.values():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color))

    ## their labels, then the legend
    labels = [
        r"R$_o$",
        r"$\alpha$ (net flux)",
        "R (fixed)",
        r"sum of R$_o$ + $\alpha$",
    ]
    fig.legend(handles, labels, loc="lower center", fontsize=8, ncol=4, frameon=False)

    ## room for the legend below the axes
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    return fig


def write_table(effects, checks, path):
    """
    Write the effects in SHOW_YEAR, with standard errors, and the checks, to a
    text file.

    Args:
        - effects (dict): from get_effects
        - checks (list of str): from get_checks
        - path (str): output file

    Returns:
        - None
    """

    ## one line per experiment and effect
    lines = [f"effect in {SHOW_YEAR}, change since {REF_YEAR} removed"]
    lines.append("experiment   stat   effect     se")
    for name, (effect, se) in effects.items():
        for stat in SHOW_STATS:
            e = float(effect[stat])
            s = float(se[stat])
            lines.append(f"{name:12s} {stat:5s} {e:8.3f} {s:7.3f}")

    ## the checks after the table
    lines = lines + [""] + checks

    ## write, and echo
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## the step to run
    step = sys.argv[1]
    ## the analyses' plot style (white background, no axes frame)
    ro_tools.plot.set_plot_style()
    if step == "simulate":
        simulate()

    elif step == "plot":

        ## effects, checks, table and figure
        effects = get_effects()
        checks = get_checks() + [""] + get_scaling_check()
        out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
        write_table(effects, checks, f"{out_dir}/term_split_effects{SUFFIX}.txt")
        fig = plot_effects(effects)
        src.plot.save_fig(
            fig, f"term_split_effects{SUFFIX}", subdir="ro_sensitivity", png=True
        )

        ## the condensed figures, for the DJF variance and skewness
        summaries = dict(
            variance=("total", "DJF variance (K$^2$)"),
            skewness=("skew", "DJF skewness"),
        )
        for label, (stat, ylabel) in summaries.items():
            fig = plot_summary(effects, stat, ylabel)
            src.plot.save_fig(
                fig, f"term_split_{label}{SUFFIX}", subdir="ro_sensitivity", png=True
            )

    else:
        raise ValueError(f"step must be 'simulate' or 'plot', not {step!r}")
