"""
Round 3 of the RO sensitivity tests (README): which of the heat flux feedback's
coefficients weakens El Nino or La Nina by 2080, and does the answer depend on
how alpha is fitted? Both cases use the chosen RO settings (centered
differences, lag 2, ac_order 1, no T^3 bound) and differ only in alpha:
    - "on T, lag 0" (ac1_alphaT): one least-squares fit of each flux on T, T^2,
      T^3 (harmonics, src.ro.fit_alpha_harmonic), as in the paper drafts
    - "XRO fit" (ac1_split): XRO's own fit of each flux, with R's predictors
      (T, h_hat, T^2, T^3, constant) and the lag-2 instrument
      (src.ro.fit_flux_feedback); alpha then has an h_hat term
Each experiment removes the change since 1870 in part of one flux's alpha:
    - "all": every coefficient (alpha_1-alpha_3, and h for the XRO fit)
    - "T only": alpha_1-alpha_3 (the XRO fit only; equal to "all" otherwise)
    - "alpha_1", "alpha_2": one coefficient
Its effect is the control's warm / cold contribution to the DJF variance minus
the experiment's, in 2080 (median over the 500 simulated copies), as in
diagnostics.py. So comparing "on T" with "XRO, T only" shows the instrument's
effect (and that of h_hat as a predictor), and "T only" with "all" that of
fixing alpha's h_hat term.

Check: ac1_split has the same settings as round 2's ac1 and the same noise
seed, so its control and "all" simulations must equal ac1's.

Reads the caches of simulate_case.py (ac1, ac1_split, ac1_alphaT). Outputs, in
SAVE_FP/ro_sensitivity/: tables_round3_alpha.txt; alpha_split.png/.pdf (effects
in 2080, bars); alpha_split_time.png/.pdf (the same effects over time); and
alpha_split_Ro.png/.pdf (the control's and CESM2's contributions over time, and
the effects of R_o and of the net alpha)

Usage (from scripts/cesm2, with SAVE_FP set):
    python ro_sensitivity/alpha_split.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.plot
import src.ro


## where the cases' caches are
OUT_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity"

## the two ways of fitting alpha: (case tag, label)
CASES = dict(
    on_T=("ac1_alphaT", "on T, lag 0"),
    xro=("ac1_split", "XRO fit (T, h_hat), lag 2"),
)

## the fluxes, with labels
FLUXES = dict(nhf="net", fsns="shortwave", lhflx="latent", flns="longwave")

## the experiments (keys: suffix of the simulation file, see get_sim_name),
## with labels for the table and the figure
EXPERIMENTS = dict(
    all="all",
    Tall="T only",
    T1="alpha_1",
    T2="alpha_2",
)
PLOT_LABELS = dict(all="all", Tall="T only", T1=r"$\alpha_1$", T2=r"$\alpha_2$")

## the window whose effect is shown, and the reference window of the experiments
YEAR = 2080
REF_YEAR = 1870


def get_sim_name(flux, experiment, has_h):
    """
    File name (without "sims_" and ".nc") of one experiment's simulations.

    Args:
        - flux (str): flux type (key of FLUXES)
        - experiment (str): key of EXPERIMENTS
        - has_h (bool): whether this case's alpha has an h_hat term

    Returns:
        - name (str): the simulation name
    """

    ## all coefficients: the standard alpha experiment
    if experiment == "all":
        name = f"alpha_{flux}"

    ## T coefficients only: the same as "all" when alpha has no h term
    elif (experiment == "Tall") and (not has_h):
        name = f"alpha_{flux}"

    ## a subset: its own experiment
    else:
        name = f"alpha_{flux}_{experiment}"

    return name


def get_effect(case_dir, sim_name, contrib_ctrl, T_scale):
    """
    Effect of one experiment on the warm and cold contributions, in every
    window.

    Args:
        - case_dir (str): the case's cache folder
        - sim_name (str): experiment name (file sims_<sim_name>.nc)
        - contrib_ctrl (xr.Dataset): the control's contributions (from
          src.ro.get_contributions), dims (member, year)
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - effect (xr.Dataset): "warm", "cold" (K^2), control minus experiment,
          median over copies, dims (year,)
    """

    ## the experiment's simulations and contributions
    sims = xr.open_dataset(f"{case_dir}/sims_{sim_name}.nc")
    contrib = src.ro.get_contributions(sims, T_scale)

    ## control minus experiment, median over copies
    effect = (contrib_ctrl - contrib).median("member")

    return effect[["warm", "cold"]]


## check: ac1_split repeats ac1 (same settings and noise seed)
for name in ["ctrl", "alpha_nhf"]:
    ## T of both cases' simulations
    a = xr.open_dataset(f"{OUT_DIR}/ac1/sims_{name}.nc")["T_3"]
    b = xr.open_dataset(f"{OUT_DIR}/ac1_split/sims_{name}.nc")["T_3"]

    ## largest difference
    print(f"check, ac1_split vs ac1, {name}: max |dT| = {float(abs(a - b).max()):.2e}")

## effects, by case, flux and experiment; R_o's effect and the control's and
## CESM2's contributions, by case
effects = {}
alpha_change = {}
effects_Ro = {}
contribs_ctrl = {}
contribs_cesm = {}
for key, (tag, _) in CASES.items():
    ## the case's T scale, alpha and control
    case_dir = f"{OUT_DIR}/{tag}"
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")
    ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")
    contrib_ctrl = src.ro.get_contributions(ctrl, T_scale)

    ## the control's contributions (median over copies), CESM2's (median over
    ## members, as in diagnostics.py), and the effect of the changes in the ocean part R_o
    contribs_ctrl[key] = contrib_ctrl.median("member")
    data = xr.open_dataset(f"{case_dir}/data.nc")
    contribs_cesm[key] = src.ro.get_contributions(data, T_scale).median("member")
    effects_Ro[key] = get_effect(case_dir, "Ro", contrib_ctrl, T_scale)

    ## whether alpha has an h_hat term (XRO fit only)
    has_h = "h" in alpha["param"].values

    ## each flux and experiment
    effects[key] = {}
    alpha_change[key] = {}
    for flux in FLUXES:
        ## effect of each experiment
        effects[key][flux] = {}
        for experiment in EXPERIMENTS:
            sim_name = get_sim_name(flux, experiment, has_h)
            effects[key][flux][experiment] = get_effect(
                case_dir, sim_name, contrib_ctrl, T_scale
            )

        ## annual-mean change in alpha's coefficients, 1870 to 2080, for scale
        a = alpha[flux].mean("cycle")
        alpha_change[key][flux] = a.sel(year=YEAR) - a.sel(year=REF_YEAR)

## table: effects (warm / cold), one row per case and flux
lines = [
    f"effect on the warm / cold contributions in {YEAR} (K^2): control minus "
    "experiment, median over copies"
]
header = f"{'case':28s}{'flux':11s}"
for label in EXPERIMENTS.values():
    header += f"{label:>14s}"
lines.append(header)
for key, (_, case_label) in CASES.items():
    for flux, flux_label in FLUXES.items():
        ## one row: each experiment's warm / cold effect
        row = f"{case_label:28s}{flux_label:11s}"
        for experiment in EXPERIMENTS:
            e = effects[key][flux][experiment].sel(year=YEAR)
            row += f"  {float(e['warm']):5.2f}/{float(e['cold']):5.2f}"
        lines.append(row)

## table: change in alpha's annual-mean coefficients, 1870 to 2080
lines.append(f"\nchange in alpha's annual means, {REF_YEAR} to {YEAR}")
lines.append(f"{'case':28s}{'flux':11s}{'T1':>8s}{'T2':>8s}{'T3':>8s}{'h':>8s}")
for key, (_, case_label) in CASES.items():
    for flux, flux_label in FLUXES.items():
        ## one row: each coefficient's change (blank if the case has no h)
        row = f"{case_label:28s}{flux_label:11s}"
        d = alpha_change[key][flux]
        for param in ["T1", "T2", "T3", "h"]:
            if param in d["param"].values:
                row += f"{float(d.sel(param=param)):8.3f}"
            else:
                row += f"{'':8s}"
        lines.append(row)

## print and save the tables
text = "\n".join(lines)
print(text)
with open(f"{OUT_DIR}/tables_round3_alpha.txt", "w") as f:
    f.write(text + "\n")

## figure: rows warm and cold; columns fluxes; groups of bars by experiment,
## one bar per case
fig, axs = plt.subplots(
    2, len(FLUXES), figsize=(11, 5), sharex=True, sharey=True, layout="constrained"
)
x = np.arange(len(EXPERIMENTS))
width = 0.38
for i, contribution in enumerate(["warm", "cold"]):
    for j, flux in enumerate(FLUXES):
        ax = axs[i, j]

        ## one set of bars per case, side by side
        for k, (key, (_, case_label)) in enumerate(CASES.items()):
            values = []
            for experiment in EXPERIMENTS:
                effect = effects[key][flux][experiment].sel(year=YEAR)
                values.append(float(effect[contribution]))
            ax.bar(x + (k - 0.5) * width, values, width, label=case_label)

        ## zero line, titles and labels
        ax.axhline(0, c="k", lw=0.5)
        if i == 0:
            ax.set_title(FLUXES[flux])
        else:
            ax.set_xticks(x, list(PLOT_LABELS.values()))
        if j == 0:
            ax.set_ylabel(f"effect on {contribution}\ncontribution, {YEAR} (K$^2$)")
        else:
            pass

## one legend, below the panels (it would cover bars)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)

## save PDF and PNG
src.plot.save_fig(fig, "alpha_split", subdir="ro_sensitivity", png=True)

## figure: the same effects over time. Rows: fluxes; columns: experiments
## (alpha_1-alpha_3 and h together, alpha_1 alone, alpha_2 alone); El Nino
## (warm) red, La Nina (cold) blue; XRO fit solid, fit on T dashed
TIME_EXPERIMENTS = dict(
    all="all coefficients", T1=r"$\alpha_1$ alone", T2=r"$\alpha_2$ alone"
)
LINESTYLES = dict(on_T="--", xro="-")
COLORS = dict(warm="r", cold="b")
fig, axs = plt.subplots(
    len(FLUXES),
    len(TIME_EXPERIMENTS),
    figsize=(9, 8),
    sharex=True,
    sharey=True,
    layout="constrained",
)
for i, flux in enumerate(FLUXES):
    for j, experiment in enumerate(TIME_EXPERIMENTS):
        ax = axs[i, j]

        ## each case's effect on warm and cold
        for key, (_, case_label) in CASES.items():
            effect = effects[key][flux][experiment]
            for contribution, color in COLORS.items():
                ax.plot(
                    effect["year"],
                    effect[contribution],
                    c=color,
                    ls=LINESTYLES[key],
                    label=f"{contribution}, {case_label}",
                )

        ## zero line, titles and labels
        ax.axhline(0, c="gray", lw=0.5)
        if i == 0:
            ax.set_title(f"fix {TIME_EXPERIMENTS[experiment]}", fontsize=10)
        else:
            pass
        if j == 0:
            ax.set_ylabel(f"{FLUXES[flux]}\neffect (K$^2$)")
        else:
            pass

## one legend, below the panels
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)

## save PDF and PNG
src.plot.save_fig(fig, "alpha_split_time", subdir="ro_sensitivity", png=True)

## figure: what the effects explain. Left: the control's and CESM2's
## contributions over time; middle and right: the effects of the changes in
## R_o and in the net alpha (all coefficients). One row per case
fig, axs = plt.subplots(
    len(CASES), 3, figsize=(9, 4.5), sharex=True, layout="constrained"
)
for i, (key, (_, case_label)) in enumerate(CASES.items()):
    ## contributions: RO control solid, CESM2 dashed
    ax = axs[i, 0]
    for contribution, color in COLORS.items():
        c_ro = contribs_ctrl[key][contribution]
        c_cesm = contribs_cesm[key][contribution]
        ax.plot(c_ro["year"], c_ro, c=color, label=f"{contribution}, RO")
        ax.plot(
            c_cesm["year"], c_cesm, c=color, ls="--", label=f"{contribution}, CESM2"
        )
    ax.set_ylabel(f"{case_label}\n(K$^2$)", fontsize=9)

    ## effects of R_o's and the net alpha's changes
    panels = [(axs[i, 1], effects_Ro[key]), (axs[i, 2], effects[key]["nhf"]["all"])]
    for ax, effect in panels:
        for contribution, color in COLORS.items():
            ax.plot(effect["year"], effect[contribution], c=color)
        ax.axhline(0, c="gray", lw=0.5)

## titles, shared y-axis for the effects, legend
axs[0, 0].set_title("contributions to DJF variance", fontsize=10)
axs[0, 1].set_title("effect of $R_o$", fontsize=10)
axs[0, 2].set_title(r"effect of net $\alpha$", fontsize=10)
## the same y-limits on every effect panel (the union of their ranges)
effect_axs = list(axs[:, 1:].flat)
lows = []
highs = []
for ax in effect_axs:
    lows.append(ax.get_ylim()[0])
    highs.append(ax.get_ylim()[1])
for ax in effect_axs:
    ax.set_ylim(min(lows), max(highs))
axs[0, 0].legend(fontsize=7)

## save PDF and PNG
src.plot.save_fig(fig, "alpha_split_Ro", subdir="ro_sensitivity", png=True)
