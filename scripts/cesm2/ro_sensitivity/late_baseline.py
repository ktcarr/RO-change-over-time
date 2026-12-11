"""
Do the late (2010 -> 2080) effects of the RO's parts change if the experiments
start from the 2010 window instead of 1870? (#12)

So far a part's late effect is the 1870-baseline effect in 2080 minus that in
2010: each experiment keeps the part at its 1870 values (src.ro_cases.REF_YEAR),
so the difference also contains the interaction between the part's pre- and
post-2010 changes. Here each experiment keeps the part at its 2010 values
instead (src.ro_cases.get_experiment_fits with ref_year=2010), so its effect in
2080 is that of the change since 2010 alone, as when comparing the 2010 and
2080 mean states.

Parts: R; R_o and the net heat flux feedback alpha (R = R_o - alpha); alpha's
shortwave, latent heat and longwave parts, and their latent + longwave sum
("other_fluxes"); and the RO's other terms (F1, F2 and eps, the noise).

Cases: the eight of the outline's case comparison (outline_figs/
compare-cases.py). Each case's fits, alpha and control are reused; only the
windows from 2010 to 2080 are simulated, each with the control's seed and
initial condition (src.ro_cases.simulate_missing), so effects are paired
differences, copy by copy (src.ro.get_effect_and_se: control minus experiment,
mean over the 500 copies that diverged in neither run).

Statistics (src.ro.EFFECT_STATS) of DJF Niño 3 SST (T; the top 50 m's
temperature in ac1_t50): the warm and cold contributions to the variance about
each window's median (K^2), their sum "total" (K^2), and the skewness.

Steps (first command-line argument):
    - simulate <case>: the experiments of one case; saves
      SAVE_FP/ro_sensitivity/<case>_late2010/sims_<part>.nc (T_3 only,
      float32; the folder links to scratch). Run by late_baseline.pbs, one PBS
      array job per case
    - summarize: both baselines' late effects for every case, in
      SAVE_FP/ro_sensitivity/:
        - late_baseline.txt: the 2080 effects, both baselines, with the
          2010-baseline standard errors and the control's own change
        - late_baseline.png/pdf: one panel per statistic, the parts along x,
          one colour per case; hollow: 1870 baseline, filled: 2010 baseline

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python ro_sensitivity/late_baseline.py simulate <case>   (heavy: PBS)
    python ro_sensitivity/late_baseline.py summarize
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.plot
import src.ro
import src.ro_cases

## the cases, as in outline_figs/compare-cases.py: tag -> label
CASES = dict(
    ac1_alphaTc=r"Reference ($\alpha$ on $T$)",
    ac1=r"$\alpha$ with $\hat{h}$, lag 2 (ac1)",
    ac3="ac1, 3 harmonics",
    fwd_ac1="ac1, forward differences",
    ac1_hmonth=r"ac1, $\hat{h}$ by month",
    ac1_hwin=r"ac1, $\hat{h}$ by window",
    ac1_t50="ac1, $T$: top 50 m",
    published="Published settings",
)

## the period: the experiments keep the parts at their START_YEAR values, and
## the effects are read in END_YEAR
START_YEAR = 2010
END_YEAR = 2080

## the experiments simulated (names of src.ro_cases.get_experiment_fits)
EXPERIMENTS = [
    "R",
    "Ro",
    "alpha_nhf",
    "alpha_fsns",
    "alpha_lhflx",
    "alpha_flns",
    "F1",
    "F2_eps",
    "noise",
]

## the parts shown: the experiments, and the latent + longwave sum (as
## src.ro_cases.get_case_effects's "other_fluxes")
PARTS = EXPERIMENTS[:4] + ["other_fluxes"] + EXPERIMENTS[4:]

## the statistics shown, with their labels
STATS = dict(
    total="Variance of DJF $T$ (K$^2$)",
    skew="Skewness of DJF $T$",
    warm="Warm contribution (K$^2$)",
    cold="Cold contribution (K$^2$)",
)


def get_out_tag(tag):
    """
    The folder name of a case's 2010-baseline experiments.

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - out_tag (str): "<tag>_late2010", a folder under SAVE_FP/ro_sensitivity
    """

    ## the case's tag with the baseline's suffix
    out_tag = f"{tag}_late{START_YEAR}"

    return out_tag


def simulate(tag):
    """
    Simulate a case's experiments that keep each part at its START_YEAR values,
    in the windows from START_YEAR to END_YEAR. Creates the case first if
    needed; experiments already saved (and newer than the case's fits) are
    kept.

    Args:
        - tag (str): the case (a key of src.ro_cases.CASES)

    Returns:
        - None
    """

    ## the case's saved fits and alpha (one variable per flux), created if needed
    case_dir = src.ro_cases.ensure_case(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc").load()

    ## only the windows of the period (the others aren't used)
    years = slice(START_YEAR, END_YEAR)
    fits = fits.sel(year=years)
    alpha = alpha.sel(year=years)

    ## the experiments' parameters, kept at their START_YEAR values
    case = src.ro_cases.CASES[tag]
    fits_all = src.ro_cases.get_experiment_fits(case, fits, alpha, ref_year=START_YEAR)

    ## only the experiments shown (not the subsets of alpha's coefficients)
    fits_fixed = dict()
    for name in EXPERIMENTS:
        fits_fixed[name] = fits_all[name]

    ## simulate those not saved yet, in the case's late-baseline folder
    out_dir = src.ro_cases.make_case_dir(get_out_tag(tag))
    src.ro_cases.simulate_missing(tag, fits_fixed, out_dir)

    return None


def get_late_effects(tag):
    """
    A case's effects in END_YEAR of each part's change since START_YEAR, with
    both baselines.

    Args:
        - tag (str): the case (a key of CASES), already simulated

    Returns:
        - effects (xr.Dataset): src.ro.EFFECT_STATS (K^2, and skewness), dims
          (baseline, part); baseline "1870" (1870-baseline effect in END_YEAR
          minus that in START_YEAR) or "2010" (2010-baseline effect in
          END_YEAR); part PARTS
        - se (xr.Dataset): the 2010-baseline effects' standard errors, dims
          (part,)
        - ctrl_change (xr.Dataset): the control's change from START_YEAR to
          END_YEAR, no dims
    """

    ## the 1870-baseline effects, every window (dims year)
    effects_1870 = src.ro_cases.get_case_effects(tag)

    ## the control in END_YEAR, and T's scale (K)
    case_dir = src.ro_cases.get_case_dir(tag)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[END_YEAR])

    ## loop over the experiments: each baseline's END_YEAR effect
    out_dir = src.ro_cases.get_case_dir(get_out_tag(tag))
    by_part = dict()
    se_by_part = dict()
    for name in EXPERIMENTS:

        ## 1870 baseline: the change of the effect over the period
        effect = effects_1870[name]
        late_1870 = effect.sel(year=END_YEAR, drop=True) - effect.sel(
            year=START_YEAR, drop=True
        )

        ## 2010 baseline: control minus experiment in END_YEAR, paired by copy
        sims = xr.open_dataset(f"{out_dir}/sims_{name}.nc").sel(year=[END_YEAR])
        late_2010, se = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

        ## drop the single year, and keep both
        late_2010 = late_2010.squeeze("year", drop=True)
        by_part[name] = [late_1870, late_2010]
        se_by_part[name] = se.squeeze("year", drop=True)

    ## the latent + longwave sum, for each baseline
    other = []
    for i in range(2):
        other.append(by_part["alpha_lhflx"][i] + by_part["alpha_flns"][i])
    by_part["other_fluxes"] = other

    ## its standard error, assuming the two experiments' errors independent
    se_other = (se_by_part["alpha_lhflx"] ** 2 + se_by_part["alpha_flns"] ** 2) ** 0.5
    se_by_part["other_fluxes"] = se_other

    ## stack each part's two baselines
    baseline = xr.DataArray(["1870", "2010"], dims="baseline")
    stacked = []
    for name in PARTS:
        stacked.append(xr.concat(by_part[name], dim=baseline))

    ## then the parts, in the order of PARTS
    part = xr.DataArray(PARTS, dims="part")
    effects = xr.concat(stacked, dim=part)

    ## the standard errors, in the same order of parts
    se_list = []
    for name in PARTS:
        se_list.append(se_by_part[name])
    se = xr.concat(se_list, dim=part)

    ## the control's own change over the period
    ctrl = effects_1870["ctrl"]
    ctrl_change = ctrl.sel(year=END_YEAR, drop=True) - ctrl.sel(
        year=START_YEAR, drop=True
    )

    return effects, se, ctrl_change


def write_table(results, path):
    """
    Write both baselines' late effects of every case to a text table.

    Args:
        - results (dict): case tag -> (effects, se, ctrl_change), from
          get_late_effects
        - path (str): the text file to write

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"Effects in {END_YEAR} of each part's change since {START_YEAR}, by RO case",
        "(control minus experiment, mean over 500 copies; src.ro.get_effect_and_se).",
        f"b1870: 1870-baseline effect in {END_YEAR} minus that in {START_YEAR}",
        "(the late effects so far); b2010: the experiment keeps the part at its",
        f"{START_YEAR} values; diff = b2010 - b1870; se: b2010's standard error.",
        "total, warm, cold: variance of DJF T about each window's median and its",
        "warm and cold contributions (K^2); skew: skewness of DJF T.",
        "other_fluxes = alpha_lhflx + alpha_flns. ctrl: the control's own change.",
        "",
    ]

    ## one block per statistic
    for stat in STATS:
        lines.append(f"== {stat}")
        header = (
            f"{'case':<12} {'part':<12} {'b1870':>8} {'b2010':>8} {'diff':>8} {'se':>7}"
        )
        lines.append(header)

        ## loop over cases, then parts
        for tag, (effects, se, ctrl_change) in results.items():
            lines.append(f"{tag:<12} {'ctrl':<12} {float(ctrl_change[stat]):8.3f}")
            for name in PARTS:

                ## the two baselines' values
                x = effects[stat].sel(part=name)
                b1870 = float(x.sel(baseline="1870"))
                b2010 = float(x.sel(baseline="2010"))

                ## the 2010 baseline's standard error, then the row with the
                ## difference between the baselines
                err = float(se[stat].sel(part=name))
                lines.append(
                    f"{tag:<12} {name:<12} {b1870:8.3f} {b2010:8.3f}"
                    f" {b2010 - b1870:8.3f} {err:7.3f}"
                )
        lines.append("")

    ## write it, and echo it
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


def plot_effects(results):
    """
    Both baselines' late effects of every case: one panel per statistic, the
    parts along x, one colour per case (offset within each part); hollow
    markers for the 1870 baseline, filled for the 2010 baseline, joined by a
    thin line.

    Args:
        - results (dict): case tag -> (effects, se, ctrl_change), from
          get_late_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one panel per statistic, stacked
    fig, axs = plt.subplots(len(STATS), 1, figsize=(7.5, 8.5), sharex=True)
    x = np.arange(len(PARTS))

    ## each case's offset within a part, and its colour
    n_cases = len(results)
    offsets = np.linspace(-0.3, 0.3, n_cases)
    colors = plt.get_cmap("tab10")(np.arange(n_cases))

    ## loop over statistics (panels), then cases
    for ax, (stat, label) in zip(axs, STATS.items()):
        for i, (tag, (effects, _, _)) in enumerate(results.items()):

            ## the two baselines at this case's offset
            b1870 = effects[stat].sel(baseline="1870").values
            b2010 = effects[stat].sel(baseline="2010").values
            xi = x + offsets[i]

            ## hollow: 1870 baseline; filled: 2010 baseline; a line joins them
            ax.vlines(xi, b1870, b2010, color=colors[i], lw=0.8)
            ax.scatter(xi, b1870, s=16, facecolors="none", edgecolors=colors[i])
            ax.scatter(xi, b2010, s=16, color=colors[i], label=CASES[tag])

        ## zero line, part separators, and the statistic's label
        ax.axhline(0, c="k", lw=0.6)
        for xs in x[:-1] + 0.5:
            ax.axvline(xs, c="0.85", lw=0.5)
        ax.set_ylabel(label)

    ## the parts' names on the bottom panel
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels(PARTS, rotation=30, ha="right")

    ## one legend for the cases, and a note on the markers
    axs[0].legend(fontsize=6.5, ncol=2, loc="lower left")
    axs[0].set_title(
        f"Effect in {END_YEAR} of the change since {START_YEAR}: "
        "hollow 1870 baseline, filled 2010 baseline",
        fontsize=9,
    )
    fig.tight_layout()

    return fig


if __name__ == "__main__":

    ## the step to run
    step = sys.argv[1]
    if step == "simulate":
        simulate(sys.argv[2])
    elif step == "summarize":

        ## both baselines for every case
        results = dict()
        for tag in CASES:
            results[tag] = get_late_effects(tag)

        ## the table and the figure
        out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
        write_table(results, f"{out_dir}/late_baseline.txt")
        fig = plot_effects(results)
        src.plot.save_fig(fig, "late_baseline", subdir="ro_sensitivity", png=True)
    else:
        raise ValueError(f"step must be 'simulate' or 'summarize', not {step!r}")
