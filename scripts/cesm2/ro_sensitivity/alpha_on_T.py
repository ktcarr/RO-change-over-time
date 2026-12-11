"""
The heat flux feedback alpha fitted on T alone: which detail of the fit matters
(#1, #12)?

The appendix defines alpha by Q / (rho c_p H) = -alpha(T) T, without h. The two
fits used so far differ in three ways: ac1's alpha (XRO's fit) has an h_hat
term, uses the predictors 2 months earlier as instruments, and has a constant;
ac1_alphaT's has none of these. Here each is changed on its own, always with
ac1's RO (the same R, control and h_hat) and one annual harmonic:

    Q = -(alpha_1 T + alpha_2 T^2 + alpha_3 T^3 [+ gamma h_hat]) [+ constant]

    - "h, lag 2": with h_hat and a constant, predictors 2 months earlier as
      instruments. ac1's fit, redone here to check this script
    - "h, lag 0": the same predictors, by least squares
    - "T, lag 2": no h_hat; T, T^2 and T^3 2 months earlier as instruments
    - "T, lag 2, h inst.": no h_hat, but h_hat 2 months earlier is a further
      instrument (two-stage least squares)
    - "T, lag 0": no h_hat, least squares, with a constant
    - "T, lag 0, no const": ac1_alphaT's fit

The constant has no seasonal cycle, as in ac1. It matters because T and Q have
zero mean while T^2 doesn't: without a constant, alpha_2 is biased.

For each fit: the changes in R_o and in each flux's alpha since 1870 are removed
from the RO (src.ro.remove_change_in_R), and the effects are control minus
experiment, as in the outline's figures.

Outputs, in SAVE_FP/ro_sensitivity/: alpha_on_T.png (effects and coefficients)
and alpha_on_T.txt. The effects are saved in CACHE_FP/alpha_on_T/.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 10
minutes the first time:
    python ro_sensitivity/alpha_on_T.py [--recompute]
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot
import xarray as xr

import src.data
import src.ro
import src.ro_cases

## the RO these fits of alpha go with
TAG = "ac1"

## the fits: name -> predictors, lag (months) of the instruments (0: least
## squares), instruments, and whether a constant is fitted
T_POWERS = ["T1", "T2", "T3"]
FITS = {
    "h, lag 2": dict(x=T_POWERS + ["h"], lag=2, z=T_POWERS + ["h"], const=True),
    "h, lag 0": dict(x=T_POWERS + ["h"], lag=0, z=T_POWERS + ["h"], const=True),
    "T, lag 2": dict(x=T_POWERS, lag=2, z=T_POWERS, const=True),
    "T, lag 2, h inst.": dict(x=T_POWERS, lag=2, z=T_POWERS + ["h"], const=True),
    "T, lag 0": dict(x=T_POWERS, lag=0, z=T_POWERS, const=True),
    "T, lag 0, no const": dict(x=T_POWERS, lag=0, z=T_POWERS, const=False),
}

## the experiments shown: name -> (label, color), colors as in compare-cases.py
PARTS = dict(
    alpha_nhf=(r"$\alpha$", "C3"),
    Ro=("$R_o$", "C0"),
    alpha_fsns=("Shortwave", "C2"),
    other_fluxes=("Other fluxes", "C9"),
)

## the periods: name -> (first window, last window)
PERIODS = dict(early=(1870, 2010), late=(2010, 2080))


def get_design(data, names, const):
    """
    Predictors (or instruments) with one annual harmonic: each variable times 1,
    cos and sin of the annual cycle, and a constant without seasonal cycle.

    Args:
        - data (xr.Dataset): T_3 and h_hat in one window, dims (member, time)
        - names (list of str): variables, among "T1", "T2", "T3" (powers of T)
          and "h"
        - const (bool): add the constant

    Returns:
        - X (np.ndarray): dims (member, time, column); columns in the order of
          names, 3 per variable, the constant last
    """

    ## annual cycle at each month, dims (time, 3)
    basis = src.ro.get_harmonics(data.time.dt.month, ac_order=1)
    basis = basis.transpose("time", "harmonic").values

    ## the variables, dims (member, time)
    T = data["T_3"].transpose("member", "time").values
    h = data["h_hat"].transpose("member", "time").values
    values = dict(T1=T, T2=T**2, T3=T**3, h=h)

    ## each variable times each basis function
    columns = []
    for name in names:
        columns.append(values[name][..., None] * basis[None])

    ## the constant, the same all year
    if const:
        columns.append(np.ones(T.shape + (1,)))
    else:
        pass

    return np.concatenate(columns, axis=-1)


def fit_alpha_iv(data, Q, cycle, x, lag, z, const):
    """
    alpha of one flux in every window, by two-stage least squares: predictors x,
    with z from lag months earlier as instruments (with as many instruments as
    predictors, the usual instrumental-variable fit; with lag 0 and z = x,
    least squares).

    Args:
        - data (xr.Dataset): T_3 and h_hat, dims (member, year, time)
        - Q (xr.DataArray): the flux's warming rate, same dims
        - cycle (xr.DataArray): the fits' seasonal-cycle coordinate (12 values)
        - x (list of str): predictors (get_design)
        - lag (int): months the instruments lead by
        - z (list of str): instruments (get_design)
        - const (bool): fit a constant

    Returns:
        - alpha (xr.DataArray): minus the coefficients of x (positive damps T),
          dims (year, cycle, param)
    """

    ## annual cycle at each calendar month, dims (cycle, 3)
    months = xr.DataArray(np.arange(1, 13), dims="cycle")
    basis = src.ro.get_harmonics(months, ac_order=1).transpose("cycle", "harmonic")

    ## loop over windows
    alpha = []
    for year in data.year.values:

        ## predictors now, and instruments of the same window
        window = data.sel(year=year)
        X = get_design(window, x, const)
        Z = get_design(window, z, const)

        ## the flux in this window, dims (member, time)
        y = Q.sel(year=year).transpose("member", "time").values

        ## pair each month with the instruments lag months before
        n_time = y.shape[1]

        ## all members' months in one sample dim
        X = X[:, lag:].reshape(-1, X.shape[-1])
        Z = Z[:, : n_time - lag].reshape(-1, Z.shape[-1])
        y = y[:, lag:].reshape(-1)

        ## first stage: the part of X that the instruments predict
        X_hat = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)

        ## second stage: the flux's coefficients
        coef = np.linalg.solve(X_hat.T @ X, X_hat.T @ y)

        ## each predictor's seasonal cycle (the constant, last, is left out)
        coef = coef[: 3 * len(x)].reshape(len(x), 3)
        alpha.append(-basis.values @ coef.T)

    ## label like the RO's parameters
    alpha = xr.DataArray(
        np.stack(alpha),
        coords=dict(year=data.year.values, cycle=cycle.values, param=x),
        dims=["year", "cycle", "param"],
    )

    return alpha


def get_fit_effects(alpha, fits, model, sim_kwargs, X0, sims_ctrl, T_scale):
    """
    Effects of removing the changes since 1870 in R_o and in each flux's alpha,
    for one way of fitting alpha.

    Args:
        - alpha (xr.Dataset): one variable per flux (src.ro.FLUX_TYPES)
        - fits (xr.Dataset): the RO's parameters
        - model (ro_tools.xro.XRO): the model
        - sim_kwargs (dict): simulation settings
        - X0 (xr.Dataset): initial condition of the control
        - sims_ctrl (xr.Dataset): the control
        - T_scale (float): standard deviation of T (K)

    Returns:
        - effects (xr.Dataset): src.ro.EFFECT_STATS, dims (experiment, year)
    """

    ## the parts of R (and of F1, if alpha has an h term)
    part_Ro = src.ro.get_R_coefs(fits) + alpha["nhf"].sel(param=src.ro.R_PARAMS)
    parts = dict(Ro=part_Ro)
    for flux_type in src.ro.FLUX_TYPES:
        parts[f"alpha_{flux_type}"] = -alpha[flux_type]

    ## simulate without each part's change
    effects = []
    for name, part in parts.items():
        fixed = src.ro.remove_change_in_R(fits, part, ref_year=src.ro_cases.REF_YEAR)
        sims = src.ro.simulate_over_time(model, fixed, X0, sim_kwargs=sim_kwargs)

        ## control minus experiment, mean over the copies that didn't diverge
        effect, _ = src.ro.get_effect_and_se(sims_ctrl, sims, T_scale)
        effects.append(effect.expand_dims(experiment=[name]))
        print(f"  simulated: {name}", flush=True)

    return xr.concat(effects, dim="experiment")


def compute():
    """
    Fit alpha in every way, and run the experiments.

    Returns:
        - alpha (xr.DataArray): the coefficients (yr^-1, non-dimensional T),
          dims (fit, flux, year, cycle, param); NaN where a fit has no h term
        - effects (xr.Dataset): src.ro.EFFECT_STATS, dims (fit, experiment,
          year)
    """

    ## ac1's data, parameters and control
    case_dir = src.ro_cases.ensure_case(TAG)
    case = src.ro_cases.CASES[TAG]

    ## loaded into memory, since they are used for every fit
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").load()

    ## T's scale (K)
    T_scale = data.attrs["T_scale"]

    ## its model and simulation settings, and the control's initial condition
    model, _, sim_kwargs = src.ro_cases.get_case_model(case)
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## the fluxes' warming rates, centered as T is (50 m mixed layer)
    Q = src.ro.load_ro_flux_data(
        T_scale,
        flux_types=src.ro.FLUX_TYPES,
        H=src.ro_cases.H_ML,
        remove_median=case["remove_median"],
    )

    ## loop over the ways to fit alpha
    alphas = []
    effects = []
    for name, settings in FITS.items():
        print(name, flush=True)

        ## every flux
        alpha = xr.Dataset()
        for flux_type in src.ro.FLUX_TYPES:
            alpha[flux_type] = fit_alpha_iv(
                data, Q[flux_type], fits["cycle"], **settings
            )

        ## the experiments with this alpha
        effect = get_fit_effects(alpha, fits, model, sim_kwargs, X0, sims_ctrl, T_scale)
        alphas.append(alpha.to_dataarray("flux").expand_dims(fit=[name]))
        effects.append(effect.expand_dims(fit=[name]))

    ## stack the fits (those without h get NaN there)
    alpha = xr.concat(alphas, dim="fit", join="outer")
    effects = xr.concat(effects, dim="fit")

    return alpha, effects


def get_changes(effects, stat):
    """
    Each part's effect over each period (last window minus first).

    Args:
        - effects (xr.Dataset): from compute
        - stat (str): one of src.ro.EFFECT_STATS

    Returns:
        - changes (dict of xr.DataArray): (period, part) -> change, dims (fit,)
    """

    ## the parts, with latent heat and longwave together (as in the outline)
    x = effects[stat]
    parts = dict(
        alpha_nhf=x.sel(experiment="alpha_nhf"),
        Ro=x.sel(experiment="Ro"),
        alpha_fsns=x.sel(experiment="alpha_fsns"),
        other_fluxes=x.sel(experiment="alpha_lhflx") + x.sel(experiment="alpha_flns"),
    )

    ## difference between the windows at the ends of each period
    changes = dict()
    for period, (first, last) in PERIODS.items():
        for part, effect in parts.items():
            changes[period, part] = effect.sel(year=last) - effect.sel(year=first)

    return changes


def plot_effects(effects):
    """
    Dots like compare-cases.py: the effects of alpha, R_o, shortwave and the
    other fluxes (x) for each fit of alpha (y), for the three claims.

    Args:
        - effects (xr.Dataset): from compute

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: the claims; columns: alpha vs. R_o, and shortwave vs. the others
    claims = [
        ("Early variance rise (K$^2$)", "total", "early"),
        ("Late variance drop (K$^2$)", "total", "late"),
        ("Late skewness drop", "skew", "late"),
    ]
    pairs = [["alpha_nhf", "Ro"], ["alpha_fsns", "other_fluxes"]]
    fig, axs = plt.subplots(2, 3, figsize=(8, 4), sharey=True, layout="constrained")

    ## room between the panels, so that their tick labels don't touch
    fig.get_layout_engine().set(wspace=0.12)

    ## one panel per claim and pair
    ys = np.arange(len(FITS))
    for j, (title, stat, period) in enumerate(claims):
        changes = get_changes(effects, stat)
        for i, pair in enumerate(pairs):
            ax = axs[i, j]
            ax.axvline(0, c="k", lw=0.8)

            ## a faint line for each fit, which also shows the panel's width
            for y in ys:
                ax.axhline(y, c="0.9", lw=0.6, zorder=0)

            ## one set of dots per part
            for part in pair:
                label, color = PARTS[part]
                xs = changes[period, part].values
                ax.plot(xs, ys, "o", c=color, ms=4.5, label=label)

            ## a legend in the left column only
            if j == 0:
                ax.legend(
                    fontsize=6.5,
                    frameon=False,
                    loc="lower right",
                    bbox_to_anchor=(0, 1),
                )
            else:
                pass

        ## the claim above its column
        axs[0, j].set_title(title, fontsize=8)

    ## the fits' names, first on top
    axs[0, 0].set_yticks(ys, list(FITS), fontsize=7)
    axs[0, 0].set_ylim(len(FITS) - 0.5, -0.5)
    for ax in axs.flat:
        ax.tick_params(labelsize=7)

    return fig


def write_table(alpha, effects, path):
    """
    Write the effects and the annual-mean coefficients, and print them.

    Args:
        - alpha (xr.DataArray): from compute
        - effects (xr.Dataset): from compute
        - path (str): output file

    Returns:
        - None
    """

    ## the effects, one block per statistic and period
    lines = ["Effects (control - experiment) on DJF T, ac1's RO, by fit of alpha."]
    for stat, unit in [("total", "variance, K^2"), ("skew", "skewness")]:
        changes = get_changes(effects, stat)
        for period in PERIODS:
            lines.append("")
            lines.append(
                f"{stat + ' (' + unit + '), ' + period:34s}" + "  ".join(PARTS)
            )

            ## one line per fit
            for name in FITS:
                line = f"{name:30s}"
                for part in PARTS:
                    line += f"{float(changes[period, part].sel(fit=name)):+11.3f}"
                lines.append(line)

    ## the coefficients of the net flux and the shortwave, annual means
    lines.append("")
    lines.append("alpha, annual mean (yr^-1, T in units of its std), 1870 2010 2080")
    for flux in ["nhf", "fsns"]:
        for name in FITS:
            line = f"{flux:5s}{name:20s}"
            for param in src.ro.FLUX_PARAMS:
                x = alpha.sel(flux=flux, fit=name, param=param).mean("cycle")
                values = x.sel(year=[1870, 2010, 2080]).values
                line += f"  {param}:" + "".join(f"{v:+7.2f}" for v in values)
            lines.append(line)

    ## to the file and the screen
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## command line: recompute the saved effects?
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    ## load the saved results, or compute them
    alpha_path = src.data.get_cache_fp("alpha_on_T", "alpha.nc")
    effects_path = src.data.get_cache_fp("alpha_on_T", "effects.nc")
    if os.path.exists(effects_path) and not args.recompute:
        alpha = xr.open_dataarray(alpha_path)
        effects = xr.open_dataset(effects_path)
    else:
        alpha, effects = compute()
        alpha.to_netcdf(alpha_path)
        effects.to_netcdf(effects_path)

    ## check: the first fit is ac1's own alpha
    saved = xr.open_dataset(f"{src.ro_cases.get_case_dir(TAG)}/alpha.nc")
    saved = saved.to_dataarray("flux")
    error = abs(alpha.sel(fit="h, lag 2") - saved).max()
    print(f"largest difference from {TAG}'s alpha: {float(error):.2e} yr^-1")

    ## table and figure
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    write_table(alpha, effects, f"{out_dir}/alpha_on_T.txt")
    ro_tools.plot.set_plot_style()
    fig = plot_effects(effects)
    fig.savefig(f"{out_dir}/alpha_on_T.png", dpi=200)
