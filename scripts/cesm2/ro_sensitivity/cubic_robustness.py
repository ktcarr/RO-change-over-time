"""
Is the cubic change in R and R_o from 1870 to 2010 robust? (#19, for #14)

Before 2010, R_o's linear coefficient falls in Aug-Oct while its cubic damping
weakens (T^3 coefficient about +0.15 in Aug in case ac1), and the two nearly
cancel in their effect on the DJF variance. That pair lies along the fit's
known trade-off: in the ro_tools benchmarks, the error in the T^3 coefficient
correlates -0.7 with that in the linear one and -0.8 with that in T^2
(~/ro_tools/docs/notes.md, "Long records"). This script checks whether the
change holds across fit settings.

Steps (first command-line argument):
    - cases (1a): for the fit cases in CASES, the change from REF_YEAR to
      END_YEAR in the T^1, T^2 and T^3 coefficients of R, R_o = R + α and -α
      (net heat flux, H = 50 m), averaged over Aug-Oct and over the year; and
      R_o's ratio R_3 / R_1 by calendar month in both years (the "caps"
      check: if R_o's nonlinearity were R_1 T (1 - T/D+)(1 + T/D-), then
      R_3 / R_1 = -1 / (D+ D-), so a ratio closer to zero means wider caps).
      Reads each case's fits.nc and alpha.nc; nothing is refitted.
      Outputs: SAVE_FP/ro_sensitivity/cubic_robustness_cases.png/pdf,
      cubic_robustness_ratio.png/pdf and cubic_robustness_cases.txt.
    - fit_group <g> (1b, run as a PBS array job, cubic_robustness.pbs): refit
      case ac1's R and α (net flux) on one group of members: group g in 0-3
      is members g, g+4, g+8, ... (25 members; interleaved, because CESM2-LE
      members 1-50 and 51-100 have different biomass-burning forcing), and
      g = 4 is all 100 members (a check: it should reproduce ac1's saved
      fits). Caveat: T_scale, h_hat and the window means removed from T and
      the fluxes still come from all 100 members (load_ro_data,
      load_ro_flux_data). Output: CACHE_FP/cubic_robustness/group_<g>.nc
    - groups (1b): the coefficient changes of the 4 groups next to ac1's
      (bars, as in "cases"), and each group's and case's Aug-Oct T^1 change
      against its T^3 change (the trade-off would show as points along a
      line of negative slope). Outputs: SAVE_FP/ro_sensitivity/
      cubic_robustness_groups.png/pdf, cubic_robustness_tradeoff.png/pdf and
      cubic_robustness_groups.txt.
    - aso_simulate <case> (run as a PBS array job, cubic_robustness_aso.pbs):
      for one of ASO_CASES, the RO with R's, R_o's or α's change since
      REF_YEAR removed in Aug-Oct only or in all months, and R_o's and α's
      T^1 or T^3 change alone removed in Aug-Oct (src.ro.restrict_part_to_
      months, src.ro.remove_change_in_R, as season_split.py), simulated in
      the windows REF_YEAR to END_YEAR with the control's seed. Asks whether
      R_o's net Aug-Oct effect depends on where the fit sits on the T^1-T^3
      trade-off (ac1 mid-line, ac3 and fwd_ac3 at its low-T^3 end).
      Output: /glade/derecho/scratch/kcarr/ro_sensitivity/cubic_aso_<case>/
    - aso_plot: the effects in END_YEAR (control minus experiment, mean over
      the copies, with standard errors) on the DJF variance and skewness, by
      case. Outputs: SAVE_FP/ro_sensitivity/cubic_robustness_aso.png/pdf and
      cubic_robustness_aso.txt. Check: ac1's agree with season_split.py's
      early experiments (Ro_ASO -0.102 K^2, alpha_ASO +0.262, Ro_all +0.038).

Coefficients are for non-dimensional T (in units of T_scale = 1.23 K, the
same in every case except ac1_t50, 1.33 K), in yr^-1.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python ro_sensitivity/cubic_robustness.py cases
    qsub scripts/cesm2/ro_sensitivity/cubic_robustness.pbs   (from the repo root)
    python ro_sensitivity/cubic_robustness.py groups
    qsub scripts/cesm2/ro_sensitivity/cubic_robustness_aso.pbs   (from the repo root)
    python ro_sensitivity/cubic_robustness.py aso_plot
"""

import calendar
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.data
import src.plot
import src.ro

## the case table (next to this script; Python puts the script's folder on the
## import path)
import cases

## the fit cases compared, with their labels (cases.py documents their
## settings): the published fit, the centered lag-2 fits with 3 and 1
## harmonics, the forward-difference fits, and variants of ac1 (α fitted at
## lag 0; the constant given a seasonal cycle); then 2 harmonics (robustness to
## the seasonal cycle's order) and T = Nino 3 top-50 m temperature (robustness
## to the definition of T; its T_scale is 1.33 K rather than 1.23 K, so its
## non-dimensional T^3 coefficient is (1.33 / 1.23)^2 = 1.17 times the one for
## the same dimensional cubic damping)
CASES = dict(
    published="published",
    ac3="ac3",
    ac2="ac2",
    ac1="ac1",
    fwd_ac3="fwd_ac3",
    fwd_ac1="fwd_ac1",
    ac1_alphaT="ac1_alphaT",
    ac1_cseas="ac1_cseas",
    ac1_t50="ac1_t50",
)

## the windows compared (labeled by their centre year)
REF_YEAR = 1870
END_YEAR = 2010

## the month sets averaged: name -> (calendar months, label)
MONTH_SETS = dict(
    ASO=([8, 9, 10], "Aug–Oct"),
    all=(list(range(1, 13)), "Annual mean"),
)

## the parts of R: name -> column title (R = R_o + (-α))
PARTS = dict(R="R", Ro=r"R$_o$", alpha=r"$-\alpha$ (net flux)")

## the terms: param -> row label
TERMS = dict(T1="Linear (T$^1$)", T2="Quadratic (T$^2$)", T3="Cubic (T$^3$)")

## the case refitted on member groups, and the number of groups (group
## N_GROUPS is all members)
GROUP_CASE = "ac1"
N_GROUPS = 4

## cache folder for the group fits (under CACHE_FP)
CACHE_SUBDIR = "cubic_robustness"

## the mixed-layer depth that turns fluxes into warming rates (m), as ac1
H_ML = 50

## the cases of the Aug-Oct experiments: ac1, the two 3-harmonic cases at the
## low-T^3 end of the trade-off, 2 harmonics, and T = top-50 m temperature
## (the order of the array job in cubic_robustness_aso.pbs)
ASO_CASES = ["ac1", "ac3", "fwd_ac3", "ac2", "ac1_t50"]

## the Aug-Oct experiments: name -> (part, terms or None for all, months)
ASO_MONTHS = [8, 9, 10]
ALL_MONTHS = list(range(1, 13))
ASO_EXPERIMENTS = {
    "R_ASO": ("R", None, ASO_MONTHS),
    "Ro_ASO": ("Ro", None, ASO_MONTHS),
    "alpha_ASO": ("alpha", None, ASO_MONTHS),
    "Ro_T1_ASO": ("Ro", ["T1"], ASO_MONTHS),
    "Ro_T3_ASO": ("Ro", ["T3"], ASO_MONTHS),
    "alpha_T1_ASO": ("alpha", ["T1"], ASO_MONTHS),
    ## alpha's T^3 change alone (1d), the counterpart of Ro_T3_ASO
    "alpha_T3_ASO": ("alpha", ["T3"], ASO_MONTHS),
    "R_all": ("R", None, ALL_MONTHS),
    "Ro_all": ("Ro", None, ALL_MONTHS),
    "alpha_all": ("alpha", None, ALL_MONTHS),
}

## scratch folder of the Aug-Oct experiments' simulations (one per case)
ASO_SIM_DIR = "/glade/derecho/scratch/kcarr/ro_sensitivity"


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


def load_parts(tag):
    """
    One case's coefficients of R, R_o and -α.

    Args:
        - tag (str): the case's tag

    Returns:
        - parts (dict): "R", "Ro", "alpha" -> xr.DataArray, dims (year,
          cycle, param), param T1-T3; "alpha" holds -α (α's part of R)
    """

    ## the fits, and α from the net heat flux (alpha.nc, H = 50 m)
    case_dir = get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"].load()

    ## α on R's terms only (the newer cases also have an h term, the
    ## published case doesn't)
    alpha = alpha.sel(param=src.ro.R_PARAMS)

    ## R, and R_o = R + α (as simulate_case.py)
    R = src.ro.get_R_coefs(fits)
    parts = dict(R=R, Ro=R + alpha, alpha=-alpha)

    return parts


def get_changes(all_parts):
    """
    The change from REF_YEAR to END_YEAR, averaged over each month set, for
    every case, part and term.

    Args:
        - all_parts (dict): case tag -> parts (from load_parts)

    Returns:
        - changes (xr.DataArray): dims (case, part, param, month_set), yr^-1
    """

    ## one array per case, stacked along "case"
    by_case = []
    for tag, parts in all_parts.items():

        ## one array per part, stacked along "part"
        by_part = []
        for name in PARTS:

            ## change between the two windows, dims (cycle, param)
            x = parts[name]
            change = x.sel(year=END_YEAR) - x.sel(year=REF_YEAR)

            ## mean over each month set, stacked along "month_set"
            means = []
            for months, _ in MONTH_SETS.values():
                means.append(src.ro.get_month_mean(change, months))
            means = xr.concat(
                means, dim=xr.DataArray(list(MONTH_SETS), dims="month_set")
            )

            ## keep this part's means
            by_part.append(means)

        by_part = xr.concat(by_part, dim=xr.DataArray(list(PARTS), dims="part"))
        by_case.append(by_part)

    changes = xr.concat(by_case, dim=xr.DataArray(list(all_parts), dims="case"))
    changes = changes.transpose("case", "part", "param", "month_set")

    return changes


def plot_changes(changes):
    """
    Bars of the coefficient changes: rows terms, columns parts; in each
    panel one group of bars per month set and one bar per case.

    Args:
        - changes (xr.DataArray): from get_changes

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## rows: terms; columns: parts; shared y within each row
    fig, axs = plt.subplots(
        len(TERMS), len(PARTS), figsize=(9, 6.5), sharey="row", sharex=True
    )

    ## bar positions: groups at 0, 1, ...; cases spread within a group
    n_cases = changes.sizes["case"]
    width = 0.8 / n_cases
    group_x = np.arange(len(MONTH_SETS))

    ## one color per case
    case_colors = plt.cm.tab10(np.arange(n_cases))

    ## loop over terms (rows) and parts (columns)
    for i, param in enumerate(TERMS):
        for j, name in enumerate(PARTS):
            ax = axs[i, j]

            ## one bar per case in each group, offset from the group centre
            for k, tag in enumerate(changes.case.values):
                offset = (k - (n_cases - 1) / 2) * width
                values = changes.sel(case=tag, part=name, param=param)
                ax.bar(
                    group_x + offset,
                    values,
                    width=width,
                    color=case_colors[k],
                    label=tag,
                )

            ## zero line
            ax.axhline(0, c="k", lw=0.5)

            ## titles on the top row, term labels on the left column
            if i == 0:
                ax.set_title(PARTS[name])
            else:
                pass
            if j == 0:
                ax.set_ylabel(f"{TERMS[param]}\nchange (yr$^{{-1}}$)", fontsize=8)
            else:
                pass

    ## month-set labels on the bottom row
    labels = []
    for _, label in MONTH_SETS.values():
        labels.append(label)
    for ax in axs[-1]:
        ax.set_xticks(group_x)
        ax.set_xticklabels(labels, fontsize=8)

    ## one legend for the cases, and the period in the title
    axs[0, -1].legend(fontsize=7, loc="best")
    fig.suptitle(
        f"Coefficient change {REF_YEAR} → {END_YEAR}, by fit case", fontsize=10
    )

    ## tight layout
    fig.tight_layout()

    return fig


def plot_ratio(all_parts):
    """
    R_o's ratio R_3 / R_1 (cubic over linear coefficient) by calendar month
    in REF_YEAR and END_YEAR, one panel per case.

    Args:
        - all_parts (dict): case tag -> parts (from load_parts)

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## panels in two rows, shared axes
    n_cases = len(all_parts)
    n_cols = int(np.ceil(n_cases / 2))
    fig, axs = plt.subplots(
        2, n_cols, figsize=(2.3 * n_cols, 4.5), sharex=True, sharey=True
    )

    ## calendar months (1-12) on x
    month = np.arange(1, 13)

    ## one panel per case
    for ax, (tag, parts) in zip(axs.flat, all_parts.items()):
        Ro = parts["Ro"]

        ## ratio in each window; months where R_1 <= 0 are masked (there
        ## the cap model's ratio has no meaning, and it blows up near 0)
        for year, color in [(REF_YEAR, "0.6"), (END_YEAR, "tab:blue")]:
            R1 = Ro.sel(year=year, param="T1")
            R3 = Ro.sel(year=year, param="T3")

            ## the ratio, masked where R_1 <= 0.2 yr^-1
            ratio = (R3 / R1).where(R1 > 0.2)

            ## one curve per window
            ax.plot(month, ratio, c=color, marker=".", label=str(year))

        ## zero line, Aug-Oct shaded, title
        ax.axhline(0, c="k", lw=0.5)
        ax.axvspan(7.5, 10.5, color="0.9", zorder=0)
        ax.set_title(tag, fontsize=9)

    ## month initials on x; hide unused panels
    for ax in axs.flat:
        ax.set_xticks(month)
        ax.set_xticklabels([calendar.month_abbr[m][0] for m in month], fontsize=7)
    for ax in axs.flat[n_cases:]:
        ax.set_visible(False)

    ## y label, legend, title
    axs[0, 0].set_ylabel(r"R$_o$: R$_3$ / R$_1$")
    axs[1, 0].set_ylabel(r"R$_o$: R$_3$ / R$_1$")

    ## legend for the windows, and the title
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(
        r"R$_o$'s cubic over linear coefficient (months with R$_1$ > 0.2 yr$^{-1}$)",
        fontsize=10,
    )

    ## tight layout
    fig.tight_layout()

    return fig


def get_group_members(group, members):
    """
    The members of one group: group g < N_GROUPS is every N_GROUPS-th member
    starting at position g; group N_GROUPS is all members.

    Args:
        - group (int): the group index, 0 to N_GROUPS
        - members (np.ndarray): all member labels, in order

    Returns:
        - group_members (np.ndarray): the group's member labels
    """

    ## all members for the check group, else every N_GROUPS-th from g
    if group == N_GROUPS:
        group_members = members
    else:
        group_members = members[group::N_GROUPS]

    return group_members


def fit_group(group):
    """
    Refit GROUP_CASE's R and α (net heat flux) on one group of members, as
    simulate_case.py fits them (without the noise, which R and α don't use),
    and cache R and α.

    Args:
        - group (int): the group index, 0 to N_GROUPS (see get_group_members)

    Returns:
        - fp (pathlib.Path): the cached file, with variables "R" and "alpha"
          (+α, as alpha.nc's "nhf"), dims (year, cycle, param)
    """

    ## the case's data, T scale, model and fit settings
    data, T_scale, model, fit_kwargs = src.ro.load_case(GROUP_CASE)

    ## the net heat flux's warming rate, centered as T (window means removed,
    ## as ac1's remove_median=False), constant mixed-layer depth
    H = src.ro.get_mld("constant", H_mean=H_ML, ref_year=REF_YEAR)
    Q = src.ro.load_ro_flux_data(T_scale, flux_types=["nhf"], H=H, remove_median=False)[
        "nhf"
    ]

    ## this group's members, in T, h and Q alike
    members = get_group_members(group, data.member.values)
    data_g = data.sel(member=members)
    Q_g = Q.sel(member=members)

    ## log the group's size
    print(f"group {group}: {len(members)} members", flush=True)

    ## R from the RO fit in each window (no noise estimate needed)
    fits = src.ro.fit_over_time(data_g, model, fit_kwargs)
    R = src.ro.get_R_coefs(fits)

    ## α from the flux fit with the same predictors, on R's terms
    flux_fits = src.ro.fit_flux_feedback(data_g, Q_g, model, fit_kwargs)
    alpha = src.ro.get_alpha(flux_fits).sel(param=src.ro.R_PARAMS)

    ## cache both
    fp = src.data.get_cache_fp(CACHE_SUBDIR, f"group_{group}.nc")
    xr.Dataset(dict(R=R, alpha=alpha)).to_netcdf(fp)

    return fp


def load_group_parts(group):
    """
    One group's cached coefficients of R, R_o and -α (from fit_group).

    Args:
        - group (int): the group index, 0 to N_GROUPS

    Returns:
        - parts (dict): "R", "Ro", "alpha" -> xr.DataArray, as load_parts
    """

    ## the cached fit
    fp = src.data.get_cache_fp(CACHE_SUBDIR, f"group_{group}.nc")
    ds = xr.open_dataset(fp).load()

    ## R, R_o = R + α, and -α
    parts = dict(R=ds["R"], Ro=ds["R"] + ds["alpha"], alpha=-ds["alpha"])

    return parts


def plot_tradeoff(changes_cases, changes_groups):
    """
    Aug-Oct change in the T^1 coefficient against the change in the T^3
    coefficient, for R and R_o: the fit cases and the member groups.

    Args:
        - changes_cases (xr.DataArray): from get_changes, the fit cases
        - changes_groups (xr.DataArray): from get_changes, the member groups

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## one panel per part of R that carries the cubic change
    names = ["R", "Ro"]
    fig, axs = plt.subplots(1, len(names), figsize=(7, 3.3))

    ## one color per case, as in the bar figure
    case_colors = plt.cm.tab10(np.arange(changes_cases.sizes["case"]))

    ## loop over parts
    for ax, name in zip(axs, names):

        ## the fit cases, one colored dot each
        for k, tag in enumerate(changes_cases.case.values):
            x = changes_cases.sel(case=tag, part=name, month_set="ASO")
            ax.scatter(
                x.sel(param="T1"), x.sel(param="T3"), color=case_colors[k], label=tag
            )

        ## the member groups, black crosses
        x = changes_groups.sel(part=name, month_set="ASO")
        ax.scatter(
            x.sel(param="T1"),
            x.sel(param="T3"),
            color="k",
            marker="x",
            label=f"{GROUP_CASE}, 25-member groups",
        )

        ## zero lines, labels
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(0, c="k", lw=0.5)

        ## title and axis labels
        ax.set_title(PARTS[name])
        ax.set_xlabel(r"Aug–Oct T$^1$ change (yr$^{-1}$)")
        ax.set_ylabel(r"Aug–Oct T$^3$ change (yr$^{-1}$)")

    ## legend outside the panels, and the period in the title
    axs[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"Change {REF_YEAR} → {END_YEAR}", fontsize=10)

    ## tight layout
    fig.tight_layout()

    return fig


def load_experiment_parts(tag):
    """
    One case's fits and the parts of R whose changes the experiments remove,
    as season_split.py's load_parts: -α keeps its h term (α's part of F1)
    where the case has one.

    Args:
        - tag (str): the case's tag

    Returns:
        - fits (xr.Dataset): fitted parameters (fits.nc)
        - parts (dict): "R", "Ro" (param T1-T3) and "alpha" (-α, param T1-T3
          and h) -> xr.DataArray, dims (year, cycle, param)
    """

    ## the fits, and α from the net heat flux (alpha.nc, H = 50 m)
    case_dir = get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"].load()

    ## R, and R_o = R + α on R's terms (as simulate_case.py)
    R = src.ro.get_R_coefs(fits)
    parts = dict(R=R, Ro=R + alpha.sel(param=src.ro.R_PARAMS))

    ## α's part of R (and of F1, through its h term) is -α
    parts["alpha"] = -alpha

    return fits, parts


def simulate_aso(tag):
    """
    Simulate ASO_EXPERIMENTS for one case in the windows REF_YEAR to
    END_YEAR, and save T_3 (experiments already simulated are skipped).

    Args:
        - tag (str): the case's tag (one of ASO_CASES)

    Returns:
        - out_dir (str): the folder of the simulations
    """

    ## the case's settings, data (for the initial condition), fits and parts
    case = cases.CASES[tag]
    data = xr.open_dataset(f"{get_case_dir(tag)}/data.nc").load()
    fits, parts = load_experiment_parts(tag)

    ## only the windows from REF_YEAR to END_YEAR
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

    ## the output folder, on scratch
    out_dir = f"{ASO_SIM_DIR}/cubic_aso_{tag}"
    os.makedirs(out_dir, exist_ok=True)

    ## each experiment not yet simulated
    for name, (part_name, terms, months) in ASO_EXPERIMENTS.items():
        path = f"{out_dir}/sims_{name}.nc"
        if os.path.exists(path):
            print(f"exists: {name}", flush=True)
        else:

            ## the part (all its terms, or some), its change kept in these
            ## months only
            if terms is None:
                part = parts[part_name]
            else:
                part = parts[part_name].sel(param=terms)
            part = src.ro.restrict_part_to_months(part, months, ref_year=REF_YEAR)

            ## that change removed from R
            fits_exp = src.ro.remove_change_in_R(fits, part, ref_year=REF_YEAR)

            ## simulate; T in single precision (as simulate_case.py)
            sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
            sims[["T_3"]].astype(np.float32).to_netcdf(path)
            print(f"simulated: {name}", flush=True)

    return out_dir


def get_aso_effects():
    """
    Effects in END_YEAR of ASO_EXPERIMENTS on the DJF variance and skewness,
    for each of ASO_CASES (control minus experiment, mean over the copies
    kept, src.ro.get_effect_and_se).

    Returns:
        - effects (xr.DataArray): dims (case, experiment, stat, value), stat
          "total" (variance, K^2) and "skew", value "effect" and "se"
    """

    ## one array per case
    by_case = []
    for tag in ASO_CASES:

        ## T's scale, and the control in END_YEAR
        case_dir = get_case_dir(tag)
        T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
        sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[END_YEAR])

        ## each experiment's paired effect and standard error
        by_exp = []
        for name in ASO_EXPERIMENTS:
            path = f"{ASO_SIM_DIR}/cubic_aso_{tag}/sims_{name}.nc"
            sims = xr.open_dataset(path).sel(year=[END_YEAR])
            effect, se = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

            ## the variance and skewness, effect and standard error together
            values = []
            for x in [effect, se]:
                x = x[["total", "skew"]].squeeze("year", drop=True)
                values.append(x.to_array("stat"))
            values = xr.concat(values, dim=xr.DataArray(["effect", "se"], dims="value"))

            ## keep this experiment's values
            by_exp.append(values)

        ## stack the experiments
        by_exp = xr.concat(
            by_exp, dim=xr.DataArray(list(ASO_EXPERIMENTS), dims="experiment")
        )
        by_case.append(by_exp)

    ## stack the cases
    effects = xr.concat(by_case, dim=xr.DataArray(ASO_CASES, dims="case"))
    effects = effects.transpose("case", "experiment", "stat", "value")

    return effects


def plot_aso_effects(effects):
    """
    Bars of the experiments' effects in END_YEAR, one bar per case, with
    standard errors; rows the DJF variance and skewness.

    Args:
        - effects (xr.DataArray): from get_aso_effects

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## rows: statistics
    stats = dict(total="DJF variance (K$^2$)", skew="DJF skewness")
    fig, axs = plt.subplots(len(stats), 1, figsize=(8, 5), sharex=True)

    ## bar positions: one group per experiment, cases spread within it
    names = list(ASO_EXPERIMENTS)
    n_cases = len(ASO_CASES)
    width = 0.8 / n_cases

    ## the groups' centres
    group_x = np.arange(len(names))

    ## the cases' colors, as in the 1a figures (ac1 green, ac3 orange,
    ## fwd_ac3 red: their positions in CASES)
    tab10 = plt.cm.tab10(np.arange(len(CASES)))
    case_positions = list(CASES)

    ## loop over statistics and cases
    for ax, (stat, label) in zip(axs, stats.items()):
        for k, tag in enumerate(ASO_CASES):
            offset = (k - (n_cases - 1) / 2) * width
            x = effects.sel(case=tag, stat=stat)

            ## the bar and its standard error
            ax.bar(
                group_x + offset,
                x.sel(value="effect"),
                yerr=x.sel(value="se"),
                width=width,
                color=tab10[case_positions.index(tag)],
                label=tag,
            )

        ## zero line, the experiments' groups separated, label
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(5.5, c="0.6", lw=0.8, ls="--")
        ax.set_ylabel(f"Effect on {label}", fontsize=8)

    ## experiment names on x, legend, title
    axs[-1].set_xticks(group_x)
    axs[-1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axs[0].legend(fontsize=7)

    ## the title says which experiments are which
    fig.suptitle(
        f"Effect in {END_YEAR} of removing the change since {REF_YEAR} "
        "(left: Aug–Oct only; right: all months)",
        fontsize=10,
    )

    ## tight layout
    fig.tight_layout()

    return fig


def write_aso_table(effects, fp):
    """
    Write the experiments' effects as text: one line per case, experiment
    and statistic.

    Args:
        - effects (xr.DataArray): from get_aso_effects
        - fp (str): output path

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"Effect in {END_YEAR} of removing the change since {REF_YEAR}",
        "(control minus experiment; mean over copies, standard error);",
        "total: DJF variance (K^2), skew: DJF skewness.",
        "",
        f"{'case':<10}{'experiment':<15}{'stat':<7}{'effect':>9}{'se':>8}",
    ]

    ## one line per case, experiment and statistic
    for tag in ASO_CASES:
        for name in ASO_EXPERIMENTS:
            for stat in ["total", "skew"]:
                x = effects.sel(case=tag, experiment=name, stat=stat)

                ## the effect and its standard error
                eff = float(x.sel(value="effect"))
                se = float(x.sel(value="se"))
                lines.append(f"{tag:<10}{name:<15}{stat:<7}{eff:>9.3f}{se:>8.3f}")

    ## write
    with open(fp, "w") as f:
        f.write("\n".join(lines) + "\n")

    return None


def write_table(changes, fp):
    """
    Write the coefficient changes as text: one line per case, part and term.

    Args:
        - changes (xr.DataArray): from get_changes
        - fp (str): output path

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"Change {REF_YEAR} -> {END_YEAR} in the coefficients of R, R_o and -alpha (net flux)",
        "for non-dimensional T (T_scale = 1.23 K; ac1_t50: 1.33 K), yr^-1, averaged over the month set.",
        "",
        f"{'case':<12}{'part':<7}{'term':<6}{'Aug-Oct':>9}{'annual':>9}",
    ]

    ## one line per case, part and term
    for tag in changes.case.values:
        for name in PARTS:
            for param in TERMS:
                x = changes.sel(case=tag, part=name, param=param)

                ## the Aug-Oct and annual means, and the line
                aso = float(x.sel(month_set="ASO"))
                ann = float(x.sel(month_set="all"))
                lines.append(f"{tag:<12}{name:<7}{param:<6}{aso:>9.3f}{ann:>9.3f}")

    ## write
    with open(fp, "w") as f:
        f.write("\n".join(lines) + "\n")

    return None


def main():
    """
    Run the step named by the first command-line argument (see the module
    docstring).

    Returns:
        - None
    """

    ## the step
    step = sys.argv[1]

    ## 1a: coefficient changes across the existing fit cases
    if step == "cases":

        ## each case's parts
        all_parts = {}
        for tag in CASES:
            all_parts[tag] = load_parts(tag)

        ## changes, as bars and as a table
        changes = get_changes(all_parts)
        fig = plot_changes(changes)
        src.plot.save_fig(
            fig, "cubic_robustness_cases", subdir="ro_sensitivity", png=True
        )

        ## the same numbers as text
        write_table(
            changes,
            f"{os.environ['SAVE_FP']}/ro_sensitivity/cubic_robustness_cases.txt",
        )

        ## R_o's cubic-to-linear ratio by month
        fig = plot_ratio(all_parts)
        src.plot.save_fig(
            fig, "cubic_robustness_ratio", subdir="ro_sensitivity", png=True
        )

    ## 1b: refit one member group (a PBS array job's index)
    elif step == "fit_group":
        fp = fit_group(int(sys.argv[2]))
        print(f"saved {fp}", flush=True)

    ## 1b: the groups' coefficient changes, next to the full ensemble's
    elif step == "groups":

        ## the check: the all-member refit against the case's saved fits
        saved = load_parts(GROUP_CASE)
        refit = load_group_parts(N_GROUPS)
        for name in PARTS:
            diff = float(np.abs(refit[name] - saved[name]).max())
            print(f"{name}: max |refit - saved| = {diff:.2e}", flush=True)

        ## the groups' parts, and the full ensemble's for reference
        group_parts = {f"{GROUP_CASE} (100)": saved}
        for group in range(N_GROUPS):
            group_parts[f"group {group}"] = load_group_parts(group)

        ## their changes, as bars and as a table
        changes_groups = get_changes(group_parts)
        fig = plot_changes(changes_groups)
        src.plot.save_fig(
            fig, "cubic_robustness_groups", subdir="ro_sensitivity", png=True
        )

        ## the same numbers as text
        write_table(
            changes_groups,
            f"{os.environ['SAVE_FP']}/ro_sensitivity/cubic_robustness_groups.txt",
        )

        ## the trade-off: groups (without the full ensemble) against the cases
        all_parts = {}
        for tag in CASES:
            all_parts[tag] = load_parts(tag)
        changes_cases = get_changes(all_parts)

        ## the groups only (the first entry is the full ensemble), and plot
        groups_only = changes_groups.isel(case=slice(1, None))
        fig = plot_tradeoff(changes_cases, groups_only)
        src.plot.save_fig(
            fig, "cubic_robustness_tradeoff", subdir="ro_sensitivity", png=True
        )

    ## the Aug-Oct experiments for one case (a PBS array job's case)
    elif step == "aso_simulate":
        out_dir = simulate_aso(sys.argv[2])
        print(f"saved in {out_dir}", flush=True)

    ## their effects, by case
    elif step == "aso_plot":
        effects = get_aso_effects()
        write_aso_table(
            effects, f"{os.environ['SAVE_FP']}/ro_sensitivity/cubic_robustness_aso.txt"
        )

        ## and as bars
        fig = plot_aso_effects(effects)
        src.plot.save_fig(
            fig, "cubic_robustness_aso", subdir="ro_sensitivity", png=True
        )

    else:
        raise ValueError(f"unknown step: {step}")

    return None


if __name__ == "__main__":
    main()
