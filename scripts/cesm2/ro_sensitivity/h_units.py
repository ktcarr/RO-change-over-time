"""
Does the late rise in F_1's effect come from thermal expansion (#12, #21)?

h is sea level. As the upper ocean warms (thermal expansion) and stratifies, the
same thermocline displacement D gives a larger sea-level anomaly, h = D / s with
s < 1 falling over time. Here h_hat is converted to 1870 units of displacement,
s h_hat, the RO is fitted again, and the experiments are repeated:

    - "sea level": h_hat as it is (ac1)
    - "expansion": s = a(1870) / a(window), a the thermal expansion coefficient
      at the mean temperature of the top 70 m
    - "stratification": s = drho(1870) / drho(window), drho the density
      difference between 305 m and the top 50 m (a full reduced-gravity
      conversion: h ~ D drho / rho_0)

both from the ensemble- and window-mean equatorial temperature section
(120E-80W, where h is averaged), with fixed salinity.

A change of units can't change T. With h' = s h, the RO is the same if
F_1' = F_1 / s, F_2' = s F_2 and the noise of h is multiplied by s; R and eps
stay. Only the split between F_1, F_2 and h's noise depends on the units, not
what they do together ("F1, F2, h noise": all three at their 1870 values).

Outputs, in SAVE_FP/ro_sensitivity/: h_units.png (effects on DJF variance) and
h_units.txt. The results are saved in CACHE_FP/h_units/.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 10
minutes the first time:
    python ro_sensitivity/h_units.py [--recompute]
"""

import argparse
import os

import gsw
import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot
import xarray as xr

import src.data
import src.ro
import src.ro_cases

## the RO case
TAG = "ac1"

## fixed salinity (g/kg), the layer whose temperature sets the expansion
## coefficient, and the upper layer of drho (m), as in explore/eof_by_window.py
SA_REF = 35.0
H_ALPHA = 70
H_TOP = 50

## the units of h_hat: name -> (label, color)
UNITS = dict(
    sea_level=("sea level (as now)", "k"),
    expansion=("corrected: expansion", "C1"),
    stratification=("corrected: stratification", "C0"),
)

## the experiments: name -> panel title
EXPERIMENTS = dict(
    F1="$F_1$",
    F2="$F_2$",
    noise="Noise ($T$ and $h$)",
    F1_F2_noise_h="$F_1$, $F_2$, $h$ noise together",
)


def get_scales(years):
    """
    Factors s that turn sea level into 1870 units of thermocline displacement.

    Args:
        - years (np.ndarray): the windows' middle years

    Returns:
        - scales (xr.Dataset): the keys of UNITS, dims (year,); 1 in 1870
    """

    ## ensemble-mean temperature scores, and their patterns (depth x longitude)
    forced, _ = src.data.load_eofs(["T"])

    ## loop over windows
    expansion = []
    drho = []
    for year in years:

        ## window-mean section (degC), averaged over longitude, dims (z_t,)
        scores = src.data.get_window(forced[["T"]], year, src.ro.WINDOW_SIZE)
        T = xr.dot(scores["T"].mean("time"), forced["T_comp"], dim="mode")
        T = T.sel(longitude=slice(120, 280)).mean("longitude")

        ## expansion coefficient (1/K) of the upper layer, at half its depth
        T_alpha = float(T.sel(z_t=slice(0, H_ALPHA)).mean("z_t"))
        expansion.append(gsw.alpha(SA_REF, T_alpha, H_ALPHA / 2))

        ## density (kg/m^3) at the deepest level (305 m) and of the top layer
        T_top = float(T.sel(z_t=slice(0, H_TOP)).mean("z_t"))
        rho_top = gsw.rho(SA_REF, T_top, H_TOP / 2)

        ## the deepest level is at its own pressure (1 dbar ~ 1 m)
        rho_deep = gsw.rho(SA_REF, float(T.isel(z_t=-1)), float(T["z_t"][-1]))
        drho.append(rho_deep - rho_top)

    ## first window's value over each window's
    scales = xr.Dataset(coords=dict(year=years))
    scales["sea_level"] = ("year", np.ones(len(years)))

    ## as a larger a or drho means more sea level per displacement, s < 1 then
    scales["expansion"] = ("year", expansion[0] / np.array(expansion))
    scales["stratification"] = ("year", drho[0] / np.array(drho))

    return scales


def fix_h_noise(fits, ref_year):
    """
    Copy of the fits with the amplitude of h's noise (by calendar month) at its
    value in a reference window; T's noise and the correlation of the two keep
    changing.

    Args:
        - fits (xr.Dataset): the RO's parameters
        - ref_year (int): the reference window

    Returns:
        - fixed (xr.Dataset): same as fits, with xi_stdac and xi_covac changed
    """

    ## ratio of the reference window's amplitude to each window's, dims (year,
    ## cycle), from the variances that the simulations use
    var_h = fits["xi_covac"].sel(ranky=2, ranky_=2, drop=True)
    ratio = np.sqrt(var_h.sel(year=ref_year, drop=True) / var_h)

    ## the factor of each equation's noise: 1 for T, the ratio for h
    equation = fits["ranky"]
    factor = xr.where(equation == 2, ratio, 1.0)
    factor_ = factor.rename(ranky="ranky_")

    ## amplitudes get the factor once, covariances once per equation
    fixed = fits.copy(deep=True)
    for name, f in [("xi_stdac", factor), ("xi_covac", factor * factor_)]:
        fixed[name] = (fits[name] * f).transpose(*fits[name].dims)

    return fixed


def get_fixed_fits(fits):
    """
    The experiments' parameters: terms at their 1870 values.

    Args:
        - fits (xr.Dataset): the RO's parameters

    Returns:
        - fits_fixed (dict of xr.Dataset): by the names of EXPERIMENTS
    """

    ## one term at a time
    ref_year = src.ro_cases.REF_YEAR
    fits_fixed = dict()
    for name in ["F1", "F2", "noise"]:
        fits_fixed[name] = src.ro.fix_terms(fits, src.ro.RO_TERMS[name], ref_year)

    ## the three terms whose split depends on h's units, together
    both = src.ro.RO_TERMS["F1"] + src.ro.RO_TERMS["F2"]
    fixed = src.ro.fix_terms(fits, both, ref_year)
    fits_fixed["F1_F2_noise_h"] = fix_h_noise(fixed, ref_year)

    return fits_fixed


def compute():
    """
    Fit and simulate the RO with h_hat in each of the units.

    Returns:
        - effects (xr.Dataset): src.ro.EFFECT_STATS, dims (units, experiment,
          year); control minus experiment, and "ctrl", the control's statistics
          themselves
        - params (xr.Dataset): scale s, annual means of "F1" and "F2" (yr^-1),
          and the standard deviation of "h_hat" (non-dimensional), dims (units,
          year)
    """

    ## ac1's data and settings
    case_dir = src.ro_cases.ensure_case(TAG)
    case = src.ro_cases.CASES[TAG]
    data = xr.open_dataset(f"{case_dir}/data.nc").load()

    ## the case's model, fit and simulation settings
    model, fit_kwargs, sim_kwargs = src.ro_cases.get_case_model(case)

    ## T's scale (K), and the factors for h_hat
    T_scale = data.attrs["T_scale"]
    scales = get_scales(data["year"].values)

    ## loop over the units
    effects = []
    params = []
    for units in UNITS:
        print(units, flush=True)

        ## h_hat in these units, and the RO fitted to it
        data_u = data[src.ro.VARNAMES].copy()
        data_u["h_hat"] = data["h_hat"] * scales[units]
        fits = src.ro.fit_over_time(
            data_u, model, fit_kwargs, fit_noise=case["fit_noise"]
        )

        ## the control, from the case's initial condition
        X0 = data_u.isel(year=0, member=0, time=0)
        ctrl = src.ro.simulate_over_time(model, fits, X0, sim_kwargs=sim_kwargs)

        ## its own statistics: the same in all units, as a check
        stats = src.ro.get_contributions(ctrl, T_scale)
        stats["skew"] = src.ro.get_djf_skew(ctrl, T_scale)
        effects_u = [stats.mean("member").expand_dims(experiment=["ctrl"])]

        ## the experiments, control minus experiment
        for name, fixed in get_fixed_fits(fits).items():
            sims = src.ro.simulate_over_time(model, fixed, X0, sim_kwargs=sim_kwargs)

            ## paired effect, mean over the copies that didn't diverge
            effect, _ = src.ro.get_effect_and_se(ctrl, sims, T_scale)
            effects_u.append(effect.expand_dims(experiment=[name]))
            print(f"  simulated: {name}", flush=True)
        effects.append(xr.concat(effects_u, dim="experiment"))

        ## the parameters that the units change
        params_u = xr.Dataset(dict(scale=scales[units]))
        params_u["F1"] = fits["Lac"].sel(ranky=1, rankx=2, drop=True).mean("cycle")
        params_u["F2"] = fits["Lac"].sel(ranky=2, rankx=1, drop=True).mean("cycle")

        ## h_hat's own amplitude
        params_u["h_std"] = data_u["h_hat"].std(["member", "time"])
        params.append(params_u)

    ## stack the units
    units_dim = xr.DataArray(list(UNITS), dims="units", name="units")
    effects = xr.concat(effects, dim=units_dim)
    params = xr.concat(params, dim=units_dim)

    return effects, params


def plot_units(effects):
    """
    Effects on DJF variance since 1870, one panel per experiment, one curve per
    unit of h_hat.

    Args:
        - effects (xr.Dataset): from compute

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one panel per experiment, on the same axis
    fig, axs = plt.subplots(
        1, len(EXPERIMENTS), figsize=(8, 2.2), sharey=True, layout="constrained"
    )
    for ax, (name, title) in zip(axs, EXPERIMENTS.items()):
        ax.axhline(0, c="k", lw=0.6)
        ax.set_title(title, fontsize=8)

        ## one curve per unit
        for units, (label, color) in UNITS.items():
            x = effects["total"].sel(units=units, experiment=name)
            ax.plot(x["year"], x, c=color, label=label)
        ax.tick_params(labelsize=7)

    ## labels and legend once
    axs[0].set_ylabel("Effect on variance (K$^2$)", fontsize=7)
    axs[0].legend(fontsize=6, frameon=False)

    return fig


def write_table(effects, params, path):
    """
    Write the effects and the parameters in 1870, 2010 and 2080, and print them.

    Args:
        - effects (xr.Dataset): from compute
        - params (xr.Dataset): from compute
        - path (str): output file

    Returns:
        - None
    """

    ## columns: the windows, for each unit of h_hat
    years = [1870, 2010, 2080]
    lines = [
        "RO ac1 with h_hat in three units; values in 1870, 2010, 2080.",
        "ctrl: the control's variance (K^2) and skewness of DJF T; other names:",
        "effect since 1870 of these terms (control - experiment).",
        "scale: factor on h_hat; F1, F2: annual means (yr^-1); h_std: std of h_hat.",
        "",
        " " * 22 + "".join(f"{units:>26s}" for units in UNITS),
    ]

    ## the effects on the variance, then on the skewness
    for stat in ["total", "skew"]:
        for name in ["ctrl"] + list(EXPERIMENTS):
            line = f"{stat:6s}{name:16s}"
            for units in UNITS:
                x = effects[stat].sel(units=units, experiment=name, year=years)
                line += "  " + "".join(f"{v:+8.3f}" for v in x.values)
            lines.append(line)

    ## the parameters
    for name in params.data_vars:
        line = f"{name:22s}"
        for units in UNITS:
            x = params[name].sel(units=units, year=years)
            line += "  " + "".join(f"{v:+8.3f}" for v in x.values)
        lines.append(line)

    ## to the file and the screen
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## command line: recompute the saved results?
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    ## load the saved results, or compute them
    effects_path = src.data.get_cache_fp("h_units", "effects.nc")
    params_path = src.data.get_cache_fp("h_units", "params.nc")
    if params_path.exists() and not args.recompute:
        effects = xr.open_dataset(effects_path)
        params = xr.open_dataset(params_path)
    else:
        effects, params = compute()
        effects.to_netcdf(effects_path)
        params.to_netcdf(params_path)

    ## table and figure
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    write_table(effects, params, f"{out_dir}/h_units.txt")
    ro_tools.plot.set_plot_style()
    fig = plot_units(effects)
    fig.savefig(f"{out_dir}/h_units.png", dpi=200)
