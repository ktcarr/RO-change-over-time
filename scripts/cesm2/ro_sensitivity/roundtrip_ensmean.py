"""
Round-trip test of removing the ensemble mean (#12): does subtracting the
100-member mean at each month bias the fitted RO?

Our CESM2 anomalies are each member minus the ensemble mean at each month. With
a finite ensemble, that mean contains a sampling error, common to all members
and correlated with each one (it is 1/N of the mean), and a nonlinear RO
rectifies, so the error could bias the fitted nonlinear terms (Wu et al. 2025,
ERL 20, 104077, for the ENSO statistics). To measure it, this script takes the
RO fitted to CESM2 for one case (cached by simulate_case.py) as the truth,
simulates synthetic ensembles the size of CESM2's (100 members of 40 years, no
forcing, so the true ensemble mean is zero) with several seeds, and refits each
one three ways:
    - "none": as simulated
    - "ensmean": minus the mean over members at each month (as CESM2)
    - "loo": minus the mean over the other members at each month (leave one
      out: the common sampling error without the member's own share)
Each is then centered (each calendar month's mean or median over members and
times, as the case) and fitted with the case's settings, using h as simulated
(the truth's own thermocline variable). The same seeds are used for every
method, so "ensmean" minus "none" is the bias from removing the ensemble mean,
with the fit's sampling error mostly cancelled.

Output: SAVE_FP/ro_sensitivity/<tag>/roundtrip_ensmean.nc, with the true and
refitted parameters (src.ro.get_params), dims (year, seed, method, cycle), and
a summary printed to the log.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set); about 30 minutes, or
seconds if roundtrip_ensmean.nc is saved already (then it only prints the summary):
    python ro_sensitivity/roundtrip_ensmean.py <tag>
"""

import json
import os
import sys

import numpy as np
import xarray as xr

import src.ro


## windows used as the truth, and the number of synthetic ensembles
YEARS = [1870, 2080]
SEEDS = range(5)

## the size of each synthetic ensemble: as many members and years as CESM2
NCOPY = 100
NYEAR = 40

## the ways the synthetic data are centered before the fit
METHODS = ["none", "ensmean", "loo"]

## the parameters summarized in the log
SUMMARY_PARAMS = ["R1", "F1", "F2", "eps", "R2", "R3"]


def center_synthetic(x, method, remove_median):
    """
    Remove the ensemble mean (or not), then center each calendar month as the
    case does.

    Args:
        - x (xr.Dataset): synthetic T_3 and h_hat, dims (time, member)
        - method (str): "none", "ensmean" or "loo" (see the module docstring)
        - remove_median (bool): center each calendar month on its median (True)
          or mean (False), over members and times

    Returns:
        - y (xr.Dataset): the centered data, same dims
    """

    ## the mean over members at each month, and the number of members
    ens_mean = x.mean("member")
    n_member = x.sizes["member"]

    ## remove the ensemble mean, the mean of the other members, or nothing
    if method == "ensmean":
        y = x - ens_mean
    elif method == "loo":
        ## the other members' mean: (N mean - x_i) / (N - 1)
        y = x - (n_member * ens_mean - x) / (n_member - 1)
    else:
        y = x.copy()

    ## center each calendar month, as in load_ro_data
    dims = ["time", "member"]
    if remove_median:
        center = y.groupby("time.month").median(dims)
    else:
        center = y.groupby("time.month").mean(dims)
    y = (y.groupby("time.month") - center).drop_vars("month")

    return y


def summarize(out):
    """
    Print, for each window and parameter, the annual mean of the truth and the
    biases: "none" minus the truth, and each method minus "none" (paired by
    seed), as the mean over seeds (and their spread) of the annual mean, and
    the largest monthly value of the mean over seeds.

    Args:
        - out (xr.Dataset): refitted parameters, dims (year, seed, method,
          cycle), and the true ones ("true_<name>", dims (year, cycle))
    """

    ## one block per window
    for year in out["year"].values:
        print(
            f"\n{year}: annual mean; mean over seeds (std over seeds); "
            "largest monthly |mean over seeds|"
        )
        for name in SUMMARY_PARAMS:
            ## this window's refits and truth
            refit = out[name].sel(year=year)
            truth = out[f"true_{name}"].sel(year=year)

            ## the fit's own bias, then each method's change against "none"
            ## (a dict for .sel: sel(method=...) is xarray's fill-method keyword)
            diffs = dict(fit=refit.sel({"method": "none"}) - truth)
            for method in METHODS[1:]:
                diffs[method] = refit.sel({"method": method}) - refit.sel(
                    {"method": "none"}
                )

            ## the truth's annual mean, then each difference's statistics
            row = f"  {name:4s} true {float(truth.mean('cycle')):+.3f}"
            for label, diff in diffs.items():
                ## annual mean per seed, then its mean and spread over seeds
                annual = diff.mean("cycle")
                monthly_max = float(np.abs(diff.mean("seed")).max("cycle"))
                row += (
                    f" | {label} {float(annual.mean('seed')):+.3f}"
                    f" ({float(annual.std('seed')):.3f}) max {monthly_max:.3f}"
                )
            print(row, flush=True)


def run_refits(case_dir):
    """
    Simulate synthetic ensembles from a case's fitted RO and refit them with
    each centering method.

    Args:
        - case_dir (str): the case's folder (config.json, fits.nc, data.nc)

    Returns:
        - out (xr.Dataset): refitted parameters, dims (year, seed, method,
          cycle), and the true ones ("true_<name>", dims (year, cycle))
    """

    ## the case's settings, and the RO fitted to CESM2 for it
    with open(f"{case_dir}/config.json") as f:
        case = json.load(f)

    ## its fits (the truth) and data (for the initial condition)
    fits = xr.open_dataset(f"{case_dir}/fits.nc")
    data = xr.open_dataset(f"{case_dir}/data.nc")
    print(case, flush=True)

    ## model and fit settings, as in simulate_case.py
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )
    fit_kwargs = src.ro.get_fit_kwargs(
        fit_constant=case["fit_constant"],
        flat_constant=case["flat_constant"],
        flat_nonlinear=case["flat_nonlinear"],
        no_T3=case["no_T3"],
    )

    ## simulation settings: this case's noise, an ensemble the size of CESM2's
    sim_kwargs = dict(
        src.ro.SIM_KWARGS, noise_scale=case["noise_scale"], ncopy=NCOPY, nyear=NYEAR
    )
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## true and refitted parameters for each window
    truth = []
    refit = []
    for year in YEARS:
        ## the truth: the RO fitted to CESM2 in this window
        fit_true = fits.sel(year=year)
        truth.append(src.ro.get_params(fit_true))

        ## refit synthetic ensembles from several seeds
        refit_year = []
        for seed in SEEDS:
            ## one synthetic ensemble, dims (time, member)
            sim_kwargs["seed"] = seed
            x = model.simulate(fit_ds=fit_true, X0_ds=X0, **sim_kwargs)

            ## the same ensemble, centered each way and refitted
            refit_seed = []
            for method in METHODS:
                y = center_synthetic(x[src.ro.VARNAMES], method, case["remove_median"])
                fit = src.ro.fit_window(
                    y, model, fit_kwargs, nonpositive_T3=case["nonpositive_T3"]
                )
                refit_seed.append(src.ro.get_params(fit))

            ## stack the methods
            refit_year.append(
                xr.concat(refit_seed, dim=xr.DataArray(METHODS, dims="method"))
            )
            print(year, seed, flush=True)

        ## stack the seeds
        refit.append(xr.concat(refit_year, dim=xr.DataArray(list(SEEDS), dims="seed")))

    ## stack the windows; true parameters get the prefix "true_"
    years = xr.DataArray(YEARS, dims="year")
    out = xr.concat(refit, dim=years)
    truth = xr.concat(truth, dim=years)

    ## the truth next to the refits
    for name in truth:
        out[f"true_{name}"] = truth[name]

    return out


## this job's case and its output file
tag = sys.argv[1]
case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{tag}"
out_path = f"{case_dir}/roundtrip_ensmean.nc"
print(tag, flush=True)

## refit and save, unless saved already (then only summarize; delete the file
## to refit)
if os.path.exists(out_path):
    out = xr.open_dataset(out_path)
else:
    out = run_refits(case_dir)
    out.to_netcdf(out_path)

## summarize in the log
summarize(out)
print("done", flush=True)
