"""
Sensitivity of the heat flux attribution to the mixed-layer depth H that turns
the surface fluxes into warming rates (Q = F / (rho Cp H)) when fitting alpha.
The cases (src.ro_cases.GROUPS["mld"]) have round 3's settings with alpha from XRO's
fit, and differ only in H (src.ro.get_mld):
    - "50 m" (ac1_split): constant
    - "seasonal" (ac1_mld_seas): CESM2's ensemble-mean Niño 3 seasonal cycle in
      1850-1889, repeated every year
    - "seasonal + trend" (ac1_mld_time): that depth in every month of the record,
      so it also shoals under warming
    - the last two with shortwave penetration (ac1_mld_seas_pen,
      ac1_mld_time_pen): only the shortwave absorbed above H warms the layer
      (src.ro.get_sw_absorbed_fraction: about 95% at 50 m, less when shallow)
The varying depths are scaled to a 50 m mean in 1850-1889, so they change the
shape of alpha's seasonal cycle and of its trend, not its overall size.

H enters only alpha: the RO's fit and control simulations are the same in all
three cases, so only the experiments that remove changes in alpha or R_o (=
R + alpha) can differ. A seasonal H reweights alpha by month (a shallow spring
layer makes the spring feedback stronger); a shoaling H makes alpha grow even if
the flux per K doesn't, so "removing the change in alpha" removes more.

Figure (2 x 3):
    - top: H by calendar month (1870 and 2080 windows); the annual mean of the
      net flux's alpha_1 and alpha_2 over time
    - bottom: the net alpha_1 by calendar month in 1870; each experiment's
      effect on the warm and cold contributions to the DJF variance in 2080
      (control minus experiment, mean over the 500 simulated copies that
      diverged in neither, K^2; as in diagnostics.py)

Figures of the effects over time (src.plot.plot_effects_over_time; one column
per experiment, one line per case): on the warm and cold contributions
(mld_effects), and on the total variance and the skewness of DJF T
(mld_effects_var_skew). The control runs are the same in all cases (H enters
only alpha), so only these effects differ.

Reads the caches of simulate_case.py; the effects over time are cached in
CACHE_FP/ro_sensitivity/mld/<tag>.nc (set RECOMPUTE = True after new
simulations). Outputs, in SAVE_FP/ro_sensitivity/: mld.png/.pdf,
mld_effects.png/.pdf, mld_effects_var_skew.png/.pdf and tables_mld.txt

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python ro_sensitivity/mld.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.data
import src.plot
import src.ro
import src.utils


## where the cases' caches are
OUT_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity"

## where this script's effects are cached, and whether to recompute them
CACHE_SUBDIR = "ro_sensitivity/mld"
RECOMPUTE = False

## the cases: (tag, kind of H for src.ro.get_mld, label)
CASES = dict(
    constant=("ac1_split", "constant", "50 m"),
    seasonal=("ac1_mld_seas", "seasonal", "seasonal"),
    time=("ac1_mld_time", "time", "seasonal + trend"),
    seasonal_pen=("ac1_mld_seas_pen", "seasonal", "seasonal, SW pen."),
    time_pen=("ac1_mld_time_pen", "time", "seasonal + trend, SW pen."),
)

## each case's color (penetration: a lighter shade of the same H's color)
COLORS = dict(
    constant="k",
    seasonal="tab:blue",
    time="tab:orange",
    seasonal_pen="tab:cyan",
    time_pen="gold",
)

## the experiments whose effects are shown, with labels
EXPERIMENTS = dict(
    Ro="$R_o$",
    alpha_nhf=r"$\alpha$ net",
    alpha_fsns=r"$\alpha$ SW",
    alpha_lhflx=r"$\alpha$ LH",
    alpha_flns=r"$\alpha$ LW",
)

## the reference window (and that of H's scaling), the window of the effects,
## and the mean depth (m), as in simulate_case.py
REF_YEAR = 1870
YEAR = 2080
H_ML = 50


def get_H_cycle(kind, year):
    """
    Seasonal cycle of the mixed-layer depth used by one case, in one window.

    Args:
        - kind (str): "constant", "seasonal" or "time" (src.ro.get_mld)
        - year (int): the window's year label (src.utils.get_windowed)

    Returns:
        - H_cycle (np.ndarray): depth (m) in each calendar month, shape (12,)
    """

    ## the case's depth: a float, or a series with dims (time,)
    H = src.ro.get_mld(kind, H_mean=H_ML, ref_year=REF_YEAR)

    if kind == "constant":
        ## the same in every month
        H_cycle = np.full(12, float(H))

    else:
        ## the window, cut as the fits' windows are, then its monthly means
        H_windowed = src.utils.get_windowed(
            H, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
        )
        H_cycle = H_windowed.sel(year=year).groupby("time.month").mean().values

    return H_cycle


## each case's alpha, H cycles and experiment effects
alphas = {}
H_cycles = {}
effects = {}
effects_year = {}
for key, (tag, kind, _) in CASES.items():
    ## the case's cache: T scale, alpha, and the control's contributions
    case_dir = f"{OUT_DIR}/{tag}"
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    alphas[key] = xr.open_dataset(f"{case_dir}/alpha.nc")
    ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

    ## H's seasonal cycle at the start and end of the record
    H_cycles[key] = {}
    for year in [REF_YEAR, YEAR]:
        H_cycles[key][year] = get_H_cycle(kind, year)

    ## each experiment's effect over time (cached), and in YEAR
    fp = src.data.get_cache_fp(CACHE_SUBDIR, f"{tag}.nc")
    effects_ds = src.data.load_or_compute(
        fp,
        lambda: src.ro.effects_to_dataset(
            src.ro.get_effects(case_dir, ctrl, T_scale, list(EXPERIMENTS))
        ),
        recompute=RECOMPUTE,
    )
    effects[key] = src.ro.effects_from_dataset(effects_ds)
    effects_year[key] = {}
    for name in EXPERIMENTS:
        effects_year[key][name] = effects[key][name].sel(year=YEAR)

## table: effects (warm / cold), one row per case
lines = [
    f"effect on the warm / cold contributions in {YEAR} (K^2): control minus "
    "experiment, mean over copies; columns: the experiment (fix R_o, or one "
    f"flux's alpha, at its {REF_YEAR} value)"
]
header = f"{'H':28s}"
for label in EXPERIMENTS.values():
    header += f"{label:>14s}"
lines.append(header)
for key, (_, _, case_label) in CASES.items():
    ## one row: each experiment's warm / cold effect
    row = f"{case_label:28s}"
    for name in EXPERIMENTS:
        e = effects_year[key][name]
        row += f"  {float(e['warm']):5.2f}/{float(e['cold']):5.2f}"
    lines.append(row)

## table: annual-mean net alpha_1 and alpha_2 (yr^-1, non-dimensional T) at
## the start and end, by case
lines.append(f"\nnet alpha, annual mean (yr^-1), {REF_YEAR} -> {YEAR}")
for key, (_, _, case_label) in CASES.items():
    ## one row: alpha_1 and alpha_2 in both windows
    a = alphas[key]["nhf"].mean("cycle")
    row = f"{case_label:28s}"
    for param in ["T1", "T2"]:
        a0 = float(a.sel(param=param, year=REF_YEAR))
        a1 = float(a.sel(param=param, year=YEAR))
        row += f"  {param}: {a0:6.2f} -> {a1:6.2f}"
    lines.append(row)

## print and save the tables
text = "\n".join(lines)
print(text)
with open(f"{OUT_DIR}/tables_mld.txt", "w") as f:
    f.write(text + "\n")

## figure: 2 x 3 panels
fig, axs = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
months = np.arange(1, 13)
colors = COLORS

## (top left) H by month: 1870 solid, 2080 dashed (only "time" changes)
ax = axs[0, 0]
for key, (_, _, case_label) in CASES.items():
    ax.plot(months, H_cycles[key][REF_YEAR], c=colors[key], label=case_label)
    ax.plot(months, H_cycles[key][YEAR], c=colors[key], ls="--")
ax.set_xticks(months[::2])
ax.set_xlabel("month")
ax.set_ylabel("H (m)")
ax.set_title(f"mixed-layer depth ({REF_YEAR} solid, {YEAR} dashed)", fontsize=9)
ax.legend(fontsize=8)

## (top middle, right) annual-mean net alpha_1 and alpha_2 over time
for ax, param, label in zip(axs[0, 1:], ["T1", "T2"], [r"$\alpha_1$", r"$\alpha_2$"]):
    for key, (_, _, case_label) in CASES.items():
        a = alphas[key]["nhf"].sel(param=param).mean("cycle")
        ax.plot(a["year"], a, c=colors[key], label=case_label)
    ax.set_xlabel("window center")
    ax.set_title(f"net {label}, annual mean (yr$^{{-1}}$)", fontsize=9)

## (bottom left) net alpha_1 by month in the reference window
ax = axs[1, 0]
for key, (_, _, case_label) in CASES.items():
    a = alphas[key]["nhf"].sel(param="T1", year=REF_YEAR)
    ax.plot(months, a, c=colors[key])
ax.axhline(0, c="k", lw=0.5)
ax.set_xticks(months[::2])
ax.set_xlabel("month")
ax.set_title(rf"net $\alpha_1$ by month, {REF_YEAR} (yr$^{{-1}}$)", fontsize=9)

## (bottom middle, right) effects of the experiments, one bar per case
x = np.arange(len(EXPERIMENTS))
width = 0.8 / len(CASES)
for ax, contribution in zip(axs[1, 1:], ["warm", "cold"]):
    for k, (key, (_, _, case_label)) in enumerate(CASES.items()):
        values = []
        for name in EXPERIMENTS:
            values.append(float(effects_year[key][name][contribution]))
        ## bars side by side, centered on each experiment
        offset = (k - (len(CASES) - 1) / 2) * width
        ax.bar(x + offset, values, width, color=colors[key])
    ax.axhline(0, c="k", lw=0.5)
    ax.set_xticks(x, list(EXPERIMENTS.values()))
    ax.set_title(f"effect on {contribution} contribution, {YEAR} (K$^2$)", fontsize=9)

## the same y-range in both effect panels (sharey after plotting would keep
## only one panel's range and clip the other's bars)
ylims = [axs[1, 1].get_ylim(), axs[1, 2].get_ylim()]
ylim = (min(ylims[0][0], ylims[1][0]), max(ylims[0][1], ylims[1][1]))
axs[1, 1].set_ylim(ylim)
axs[1, 2].set_ylim(ylim)

## save PDF and PNG
src.plot.save_fig(fig, "mld", subdir="ro_sensitivity", png=True)

## the effects over time, one line per case: on warm and cold, then on the
## total variance and the skewness
cases_plot = {}
for key, (tag, _, case_label) in CASES.items():
    cases_plot[key] = (case_label, COLORS[key])
fig = src.plot.plot_effects_over_time(
    effects,
    cases_plot,
    EXPERIMENTS,
    dict(warm="on warm (K$^2$)", cold="on cold (K$^2$)"),
    figsize=(11, 4.5),
)
src.plot.save_fig(fig, "mld_effects", subdir="ro_sensitivity", png=True)
fig = src.plot.plot_effects_over_time(
    effects,
    cases_plot,
    EXPERIMENTS,
    dict(total="on variance (K$^2$)", skew="on skewness"),
    figsize=(11, 4.5),
)
src.plot.save_fig(fig, "mld_effects_var_skew", subdir="ro_sensitivity", png=True)
