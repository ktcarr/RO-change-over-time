"""
Do the R, R_o and α experiments change if the T equation's constant is fixed
too? (#14)

The ac1 experiments (simulate_case.py) fix R's T, T^2 and T^3 terms (R), or
remove the changes in the ocean part R_o or in the net heat flux feedback α,
relative to 1870. None of them touches the T equation's constant c_T (the T^0
term, fits.nc's const_Lac), which the simulation adds to dT/dt and which keeps
changing over time. With the monthly means removed from T, c_T roughly balances
the mean of the nonlinear terms (about -R_2 <T^2>), so fixing R_2 while c_T
still changes may leave an offset. These experiments repeat R, R_o and α with
the constant fixed (or its change removed) as well, and fix the constant alone:
    - R_T0: R's T, T^2, T^3 terms and c_T fixed to 1870 (src.ro.fix_terms)
    - Ro_T0: the change of R_o's T^0-T^3 terms removed (remove_change_in_R),
      with R_o's constant = c_T + α's constant
    - alpha_nhf_T0: the change of α's T^0-T^3 and h terms removed (α: net heat
      flux, 50 m), α's constant included
    - T0: c_T alone fixed to 1870
α's constant is minus the constant of the flux's own fit (src.ro.fit_flux_feedback,
with ac1's fit settings, which fit a flat constant); alpha.nc doesn't keep it,
so the flux fit is redone here, and checked against alpha.nc's other terms.

Every window is simulated with the control's seed and initial condition, so
effects are paired differences (control minus experiment, mean and standard
error over the 500 copies kept; src.ro.get_effect_and_se), as for the existing
experiments, which are read from the ac1 folder for comparison.

Steps (first command-line argument):
    - simulate: saves SAVE_FP/ro_sensitivity/ac1_fixT0/sims_<experiment>.nc
      (T_3 only, float32) and alpha_T0.nc (α with its constant)
    - plot: SAVE_FP/ro_sensitivity/fix_constant_effects.png/pdf: effects on
      DJF skewness and on the variance of DJF T (K^2) in the 2010 and 2080
      windows, without (existing) and with the constant fixed; and
      fix_constant_effects.txt, the same numbers

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python ro_sensitivity/fix_constant.py simulate
    python ro_sensitivity/fix_constant.py plot
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.plot
import src.ro

## the case table (cases.py, next to this script; Python puts the script's
## folder on the import path), as simulate_case.py
import cases

## the case whose fits and control are reused, and this test's folder
CASE = "ac1"
TAG = "ac1_fixT0"

## the experiments' reference window and mixed-layer depth (m), as
## simulate_case.py
REF_YEAR = 1870
H_ML = 50

## the T equation's constant in the fits (ranky 1: the T equation)
CONSTANT_TERM = ("const_Lac", dict(ranky=1))

## the windows whose effects are shown
SHOW_YEARS = [2010, 2080]

## the comparisons: label -> (existing experiment, experiment with T0 fixed);
## None where there is no existing one
PAIRS = {
    "R": ("R", "R_T0"),
    r"R$_o$": ("Ro", "Ro_T0"),
    r"$\alpha$ (net flux)": ("alpha_nhf", "alpha_nhf_T0"),
    r"T$^0$ alone": (None, "T0"),
}

## bar colors: without and with the constant fixed
BAR_COLORS = dict(without="0.6", with_T0="tab:purple")

## the effects shown: name in EFFECT_STATS -> axis label
SHOW_STATS = dict(skew="Effect on DJF skewness", total="Effect on DJF variance (K$^2$)")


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


def get_alpha_with_constant(data, T_scale, model, fit_kwargs, case):
    """
    The net heat flux feedback α with its constant, fitted as simulate_case.py
    fits α (fit_flux_feedback, ac1's fit settings).

    Args:
        - data (xr.Dataset): the case's RO data (T_3, h_hat), dims (member,
          year, time)
        - T_scale (float): standard deviation of T_3 (K)
        - model (ro_tools.xro.XRO): the model
        - fit_kwargs (dict): the fit settings
        - case (dict): the case's settings (cases.CASES)

    Returns:
        - alpha (xr.DataArray): dims (year, cycle, param), param =
          src.ro.TENDENCY_PARAMS (T0, T1, T2, T3, h)
    """

    ## the mixed-layer depth and the net flux's warming rate, as simulate_case.py
    H = src.ro.get_mld(case["mld"], H_mean=H_ML, ref_year=REF_YEAR)
    Q = src.ro.load_ro_flux_data(
        T_scale,
        flux_types=["nhf"],
        H=H,
        remove_median=case["remove_median"],
        sw_penetration=case["sw_penetration"],
    )

    ## the flux's fit, and α from it with the constant
    flux_fits = src.ro.fit_flux_feedback(
        data[src.ro.VARNAMES], Q["nhf"], model, fit_kwargs
    )
    alpha = src.ro.get_alpha(flux_fits, params=src.ro.TENDENCY_PARAMS)

    return alpha


def get_R_with_constant(fits):
    """
    R's coefficients with the T equation's constant as "T0".

    Args:
        - fits (xr.Dataset): fitted parameters (fits.nc)

    Returns:
        - R (xr.DataArray): dims (year, cycle, param), param = T0, T1, T2, T3
    """

    ## R's T, T^2, T^3 terms
    R = src.ro.get_R_coefs(fits)

    ## the constant, labelled T0, with R's dims
    name, entries = CONSTANT_TERM
    T0 = fits[name].sel(entries, drop=True).expand_dims(param=["T0"])
    R = xr.concat([T0.transpose(*R.dims), R], dim="param")

    return R


def simulate():
    """
    Build the experiments' parameters, simulate them in every window, and save
    T_3 and α with its constant.

    Returns:
        - None
    """

    ## the case's settings and folder
    case = cases.CASES[CASE]
    case_dir = get_case_dir(CASE)

    ## its data (with T's scale) and fits
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    T_scale = data.attrs["T_scale"]
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()

    ## the model, fit and simulation settings, as in simulate_case.py
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )
    fit_kwargs = src.ro.get_fit_kwargs(
        fit_constant=case["fit_constant"],
        flat_constant=case["flat_constant"],
        flat_nonlinear=case["flat_nonlinear"],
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

    ## α with its constant; its other terms must match alpha.nc
    alpha = get_alpha_with_constant(data, T_scale, model, fit_kwargs, case)

    ## the check against alpha.nc (which has every term but the constant)
    alpha_saved = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"]
    diff = np.abs(alpha.sel(param=src.ro.FLUX_PARAMS) - alpha_saved).max()
    print(f"alpha vs alpha.nc: max difference {float(diff):.2g}", flush=True)

    ## saved, for later use
    alpha.rename("alpha").to_netcdf(f"{out_dir}/alpha_T0.nc")

    ## R_o = R + α, constant included (α's h term isn't part of R)
    R = get_R_with_constant(fits)
    part_Ro = R + alpha.sel(param=R.param)

    ## the experiments' parameters
    fits_fixed = dict(
        R_T0=src.ro.fix_terms(
            fits, src.ro.RO_TERMS["R"] + [CONSTANT_TERM], ref_year=REF_YEAR
        ),
        Ro_T0=src.ro.remove_change_in_R(fits, part_Ro, ref_year=REF_YEAR),
        alpha_nhf_T0=src.ro.remove_change_in_R(fits, -alpha, ref_year=REF_YEAR),
        T0=src.ro.fix_terms(fits, [CONSTANT_TERM], ref_year=REF_YEAR),
    )

    ## simulate each, keeping T in single precision (as simulate_case.py)
    for name, fits_exp in fits_fixed.items():
        sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
        sims[["T_3"]].astype(np.float32).to_netcdf(f"{out_dir}/sims_{name}.nc")
        print(f"simulated: {name}", flush=True)

    return None


def get_effects():
    """
    Effects (control minus experiment) of the existing and the new experiments
    in SHOW_YEARS, with standard errors.

    Returns:
        - effects (dict): experiment name -> (effect, se), each an xr.Dataset of
          src.ro.EFFECT_STATS, dims (year,)
    """

    ## T's scale and the control
    case_dir = get_case_dir(CASE)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=SHOW_YEARS)

    ## each experiment's simulations: existing ones from the case's folder, new
    ## ones from this test's
    effects = dict()
    for old, new in PAIRS.values():
        for name, folder in [(old, CASE), (new, TAG)]:
            if name is None:
                pass
            else:
                path = f"{get_case_dir(folder)}/sims_{name}.nc"
                sims = xr.open_dataset(path).sel(year=SHOW_YEARS)
                effects[name] = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)

    return effects


def plot_effects(effects):
    """
    Bars of the effects in each shown window: rows the effects (SHOW_STATS),
    columns the windows; for each comparison, the existing experiment (gray)
    and the one with the constant fixed (purple), with ±1 standard error.

    Args:
        - effects (dict): from get_effects

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## rows: effects; columns: windows
    n_row = len(SHOW_STATS)
    n_col = len(SHOW_YEARS)
    fig, axs = plt.subplots(
        n_row, n_col, figsize=(4 * n_col, 2.6 * n_row), sharey="row", squeeze=False
    )

    ## bar positions: one group per comparison, two bars per group
    x = np.arange(len(PAIRS))
    width = 0.38

    ## loop over panels
    for i, stat in enumerate(SHOW_STATS):
        for j, year in enumerate(SHOW_YEARS):
            ax = axs[i, j]

            ## the two bars of each comparison (an existing experiment may be
            ## missing)
            for k, (old, new) in enumerate(PAIRS.values()):
                for offset, name, kind in [(-1, old, "without"), (1, new, "with_T0")]:
                    if name is None:
                        pass
                    else:
                        effect, se = effects[name]
                        ax.bar(
                            x[k] + offset * width / 2,
                            float(effect[stat].sel(year=year)),
                            width,
                            yerr=float(se[stat].sel(year=year)),
                            color=BAR_COLORS[kind],
                            capsize=2,
                        )

            ## zero line
            ax.axhline(0, c="k", lw=0.8)

            ## group labels, and the window as the top row's title
            ax.set_xticks(x)
            ax.set_xticklabels(list(PAIRS), fontsize=8)
            if i == 0:
                ax.set_title(f"{year} (relative to {REF_YEAR} terms)")
            else:
                pass

        ## the effect's label on the left
        axs[i, 0].set_ylabel(SHOW_STATS[stat], fontsize=9)

    ## legend once, from proxy patches
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BAR_COLORS["without"]),
        plt.Rectangle((0, 0), 1, 1, color=BAR_COLORS["with_T0"]),
    ]
    axs[0, 0].legend(
        handles, ["existing (T$^0$ changes)", "T$^0$ fixed too"], fontsize=7
    )
    fig.tight_layout()

    return fig


def write_table(effects, path):
    """
    Write the effects in SHOW_YEARS, with standard errors, to a text file.

    Args:
        - effects (dict): from get_effects
        - path (str): output file

    Returns:
        - None
    """

    ## one line per experiment, window and effect
    lines = ["experiment  year  stat   effect     se"]
    for name, (effect, se) in effects.items():
        for year in SHOW_YEARS:
            for stat in SHOW_STATS:
                e = float(effect[stat].sel(year=year))
                s = float(se[stat].sel(year=year))
                lines.append(f"{name:13s} {year} {stat:5s} {e:8.3f} {s:7.3f}")

    ## write, and echo
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## the step to run
    step = sys.argv[1]
    if step == "simulate":
        simulate()

    elif step == "plot":

        ## effects, table and figure
        effects = get_effects()
        out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
        write_table(effects, f"{out_dir}/fix_constant_effects.txt")
        fig = plot_effects(effects)
        src.plot.save_fig(
            fig, "fix_constant_effects", subdir="ro_sensitivity", png=True
        )

    else:
        raise ValueError(f"step must be 'simulate' or 'plot', not {step!r}")
