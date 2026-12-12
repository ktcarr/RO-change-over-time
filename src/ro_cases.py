"""
RO cases: named sets of RO settings (CASES), and the functions that fit and
simulate the RO for a case, or load what was saved for it.

    - ensure_case: the saved results of a case, created first if needed
    - run_case: fit the RO in each 40-year window of CESM2, simulate it
      (control), and run the perturbation experiments of the RO-experiments
      figures: fixing the noise, R, F1, or F2 and eps to their 1870 values
      (fig:RO-experiments), and removing the changes in the ocean part R_o or
      in each heat flux's feedback alpha (fig:RO-experiments_Ro, _alpha)
    - fit_case_alpha: a flux's feedback alpha, fitted as the case's settings say
    - run_season_experiments: the case's experiments that remove a change in
      some calendar months only (R, R_o or alpha; MONTH_SETS)
    - get_cloud_alpha: the feedback alpha* of the shortwave cloud effect, split
      into low, mid and high cloud, fitted as the case's settings say
    - get_case_effects, get_season_effects, get_other_term_effects: what these experiments say about the
      changes in DJF variance and skewness (control minus experiment)

A case's files, in SAVE_FP/ro_sensitivity/<tag>/ (new folders are links to
CACHE_FP/ro_sensitivity/<tag>, on scratch):
    - data.nc: the CESM2 data the RO was fitted to (T_3, h_hat), and T_scale
    - fits.nc: the fitted parameters in each window
    - alpha.nc: the heat flux feedbacks, one variable per flux
    - experiments_R3.nc: the T^3 coefficient of each experiment's parameters
      (to check whether removing a part of R makes it positive)
    - sims_ctrl.nc: control simulations (T_3, h_hat)
    - sims_<experiment>.nc: each experiment's simulations (T_3 only); with
      the case setting alpha_split, also alpha_<flux>_T1, _T2 and (if alpha
      has an h term) _Tall
    - config.json: the case's settings. Written last, so a folder without it
      is an unfinished run

Seasonal experiments, in <tag>_seasonR[_early]/sims_<month set>.nc (R) and
<tag>_seasonsplit[_early]/sims_<part>_<month set>.nc (R_o and alpha); "_early"
is 1870 -> 2010, no suffix 2010 -> 2080 (src.ro.PERIODS). F2 and eps removed
one at a time, in <tag>_singleterms/sims_<term>.nc (get_other_term_effects).

Settings of a case:
    - taus (int): lag of the fit's covariances (src.ro.get_model)
    - remove_median (bool): remove each window's median (True) or mean (False)
      for each calendar month (src.ro.load_ro_data, load_ro_flux_data)
    - h_by_month (bool): regress h on T for each calendar month (True) or once
      for all months (False) to get h_hat (src.ro.load_ro_data)
    - h_by_window (bool): fit the regression of h on T separately in each
      window (True), or once pooling all windows (False); ENSO's spatial
      structure, and with it the h-T coupling, changes over time
    - fit_constant (bool): fit a constant in each equation (fit_matrix)
    - flat_constant (bool): no seasonal cycle on the constant
    - flat_nonlinear (bool): no seasonal cycle on the nonlinear terms
    - fit_noise (bool): memory-corrected noise from ro_tools.fit.set_fit_noise
      (src.ro.fit_over_time)
    - noise_scale (float): factor on the noise in the simulations
    - alpha_harmonic (bool): fit the heat flux feedback alpha with the same
      form as R, i.e. harmonics and, with flat_nonlinear, flat nonlinear terms
      (src.ro.fit_alpha_harmonic), so R_o = R + alpha has R's form; otherwise
      one fit per calendar month (src.ro.fit_alpha)
    - alpha_constant (bool): with alpha_harmonic, also fit a constant without
      a seasonal cycle (dropped from alpha); T^2 has a nonzero mean, so
      without it alpha_2 takes up the mean of the flux and is biased low
    - ac_order (int): number of harmonics of every seasonal coefficient (the
      operator, the nonlinear terms, the noise and alpha) (src.ro.get_model)
    - is_forward (bool): forward time differences (else centered)
    - nonpositive_T3 (bool): bound the T^3 coefficient of the T equation at zero
      in every month, so the cubic term always damps (src.ro.fit_over_time)
    - alpha_xro (bool): fit alpha with XRO itself, the flux's warming rate in
      place of dT/dt with R's predictors, harmonics and lagged covariances
      (src.ro.fit_flux_feedback), so R = R_o - alpha exactly and alpha has an h
      term (the flux's part of F1); overrides alpha_harmonic
    - alpha_split (bool): also run experiments that remove the change in only
      some of each flux's alpha coefficients: alpha_1 alone, alpha_2 alone, and
      (when alpha has an h term) the T coefficients alpha_1-alpha_3 without h
    - mld (str): mixed-layer depth that turns the fluxes into warming rates
      for alpha (src.ro.get_mld): "constant" (50 m), "seasonal" (CESM2's
      ensemble-mean Niño 3 seasonal cycle in 1850-1889) or "time" (that
      depth in every month of the record, so it also shoals under warming);
      both scaled to a 50 m mean in 1850-1889. Only alpha changes: the RO's
      fit and control simulations don't use the flux
    - sw_penetration (bool): only the shortwave absorbed above the mixed
      layer warms it (src.ro.get_sw_absorbed_fraction, with the case's H);
      otherwise all of it does
    - t_source (str): the variable used as T (src.ro.load_ro_data): "sst"
      (Niño 3 SST), "ml50" (Niño 3 temperature over the top 50 m) or "rsst"
      (Niño 3 SST minus the 15S-15N mean SST). The fluxes stay Niño 3's, so
      with "rsst" alpha leaves out the tropical mean's own fluxes, which then
      go into R_o
    - no_T3 (bool): leave the T^3 term out of the T equation (R's, and so
      alpha's, src.ro.get_fit_kwargs); its coefficient is then zero
"""

import calendar
import json
import os

import numpy as np
import xarray as xr

import src.data
import src.ro
import src.stats
import src.utils

## the settings of the paper drafts so far: lag 1, median removed, no constant,
## noise from the fit's residuals scaled up by a hand-tuned factor
PUBLISHED = dict(
    taus=1,
    remove_median=True,
    h_by_month=True,
    fit_constant=False,
    flat_constant=False,
    flat_nonlinear=False,
    fit_noise=False,
    noise_scale=1.45,
    alpha_harmonic=False,
    alpha_constant=False,
    ac_order=3,
    is_forward=False,
    nonpositive_T3=False,
    alpha_xro=False,
    alpha_split=False,
    mld="constant",
    sw_penetration=False,
    h_by_window=False,
    t_source="sst",
    no_T3=False,
)


## settings chosen a priori: lag 2 (no shared noise with centered differences),
## mean removed and a constant fitted (closes the mean balance, so no drift),
## the constant without a seasonal cycle, memory-corrected noise, and alpha
## with the same functional form as R
BASE = dict(
    taus=2,
    remove_median=False,
    fit_constant=True,
    flat_constant=True,
    fit_noise=True,
    noise_scale=1.0,
    alpha_harmonic=True,
    alpha_constant=False,
    ac_order=3,
    is_forward=False,
    nonpositive_T3=False,
    alpha_xro=False,
    alpha_split=False,
    mld="constant",
    sw_penetration=False,
    h_by_window=False,
    t_source="sst",
    no_T3=False,
)


## round 2 (README): seasonal nonlinear terms and one h_hat regression, alpha
## from XRO's own fit, and the same number of harmonics for everything; varied:
## the number of harmonics, the T^3 bound, and centered differences with lag 2
## or forward differences with lag 1 (a stronger instrument after the spring
## barrier)
ROUND2 = dict(BASE, flat_nonlinear=False, h_by_month=False, alpha_xro=True)
FORWARD = dict(ROUND2, taus=1, is_forward=True)

## round 3 (Dec 7, 2026; README): the chosen settings (centered differences,
## lag 2, ac_order 1, no T^3 bound), with alpha fitted two ways, and the alpha
## experiments split by coefficient: does alpha's h term, or the instrument,
## change which coefficient weakens El Nino or La Nina?
ROUND3 = dict(ROUND2, ac_order=1, alpha_split=True)

## mixed-layer depth (Dec 7, 2026): round 3's XRO-fit case with the fluxes
## divided by a seasonal, or seasonal and shoaling, mixed-layer depth instead
## of a constant 50 m: does the attribution to alpha depend on it?
MLD_SEASONAL = dict(ROUND3, mld="seasonal")
MLD_TIME = dict(ROUND3, mld="time")

## the same, with shortwave penetration below the mixed layer (#9): about 5% of
## the shortwave at 50 m, more where and when the layer is shallow
MLD_SEASONAL_PEN = dict(MLD_SEASONAL, sw_penetration=True)
MLD_TIME_PEN = dict(MLD_TIME, sw_penetration=True)


## all cases, by tag; the four "nl*_h*" cases are the 2x2 still to decide:
## seasonal cycle on the nonlinear terms (nlseas) or not (nlflat), and h_hat
## from monthly regressions (hmonth) or one regression (hconst)
CASES = dict(
    published=PUBLISHED,
    ## reference: the a priori settings but without the constant
    mean_noconst=dict(
        BASE,
        fit_constant=False,
        flat_constant=False,
        flat_nonlinear=False,
        h_by_month=True,
    ),
    nlseas_hmonth=dict(BASE, flat_nonlinear=False, h_by_month=True),
    nlseas_hconst=dict(BASE, flat_nonlinear=False, h_by_month=False),
    nlflat_hmonth=dict(BASE, flat_nonlinear=True, h_by_month=True),
    nlflat_hconst=dict(BASE, flat_nonlinear=True, h_by_month=False),
    ## round 2: centered differences, lag 2
    ac3=dict(ROUND2, ac_order=3),
    ac2=dict(ROUND2, ac_order=2),
    ac1=dict(ROUND2, ac_order=1),
    ac3_neg=dict(ROUND2, ac_order=3, nonpositive_T3=True),
    ac2_neg=dict(ROUND2, ac_order=2, nonpositive_T3=True),
    ac1_neg=dict(ROUND2, ac_order=1, nonpositive_T3=True),
    ## round 2: forward differences, lag 1
    fwd_ac3=dict(FORWARD, ac_order=3),
    fwd_ac1=dict(FORWARD, ac_order=1),
    fwd_ac3_neg=dict(FORWARD, ac_order=3, nonpositive_T3=True),
    fwd_ac1_neg=dict(FORWARD, ac_order=1, nonpositive_T3=True),
    ## round 3: alpha from XRO's fit (as ac1), and alpha fitted on T alone at
    ## lag 0 (harmonics, as in round 1)
    ac1_split=ROUND3,
    ac1_alphaT=dict(ROUND3, alpha_xro=False),
    ## mixed-layer depth: seasonal, and seasonal and time-dependent
    ac1_mld_seas=MLD_SEASONAL,
    ac1_mld_time=MLD_TIME,
    ac1_mld_seas_pen=MLD_SEASONAL_PEN,
    ac1_mld_time_pen=MLD_TIME_PEN,
    ## seasonal constant (Dec 7, 2026; #12): as ac1, with the constant given
    ## the same harmonics as the other terms (ac_order 1: 2 more coefficients
    ## per equation). The mean of T^2 and T^3 varies with the season, which a
    ## flat constant can't balance month by month; does a seasonal one fix the
    ## late-century phase of skewness by calendar month?
    ac1_cseas=dict(ROUND2, ac_order=1, flat_constant=False),
    ## h_hat fitted in each window (Dec 7, 2026; #12): as ac1, with the
    ## regression of h on T in each window (one coefficient, or one per
    ## calendar month). Pooled over all windows, its coefficient (0.48) misses
    ## the late rise (0.56 by 2080), and one coefficient for all months leaves
    ## about half of T in autumn h_hat (coefficient 0.8-1.0 in Sep-Nov)
    ac1_hwin=dict(ROUND2, ac_order=1, h_by_window=True),
    ac1_hwin_month=dict(ROUND2, ac_order=1, h_by_window=True, h_by_month=True),
    ## h_hat by calendar month, pooled over windows (Dec 7, 2026; #12): separates
    ## the monthly part of ac1_hwin_month from its per-window part
    ac1_hmonth=dict(ROUND2, ac_order=1, h_by_month=True),
    ## other variables as T (Dec 7, 2026; #12): as ac1, with T the Niño 3
    ## temperature over the top 50 m (the layer the fluxes' 50 m conversion
    ## assumes, as in RO theory), or relative SST (Niño 3 minus the 15S-15N
    ## mean). Does either fit the RO's functional form better? For rsst, read
    ## the statistics, not the R / alpha split (see t_source above)
    ac1_t50=dict(ROUND2, ac_order=1, t_source="ml50"),
    ac1_rsst=dict(ROUND2, ac_order=1, t_source="rsst"),
    ## no T^3 term (Dec 9, 2026; #19): as ac1, without the cubic term in R (and
    ## alpha). Before 2010, R_o's falling T^1 and rising T^3 nearly cancel and
    ## lie along the fit's T^1-T^3 trade-off; does the RO still reproduce the
    ## variance rise and its attribution without T^3? (T^1 then absorbs about
    ## R_1 + 3 sigma^2 R_3, so this asks whether T^3 is needed, not what it is)
    ac1_noT3=dict(ROUND2, ac_order=1, no_T3=True),
    ## one change at a time between published and ac1 (Dec 11, 2026; #12): which
    ## setting makes R_o's effect on the late skewness drop vanish in published?
    ## First published with one of ac1's settings (pub_*). The constant is
    ## flat, as in ac1; the noise settings change together, since the factor
    ## 1.45 was tuned for the uncorrected noise
    pub_lag2=dict(PUBLISHED, taus=2),
    pub_mean=dict(PUBLISHED, remove_median=False),
    pub_const=dict(PUBLISHED, fit_constant=True, flat_constant=True),
    pub_hconst=dict(PUBLISHED, h_by_month=False),
    pub_fitnoise=dict(PUBLISHED, fit_noise=True, noise_scale=1.0),
    pub_alphaxro=dict(PUBLISHED, alpha_xro=True),
    pub_ac1=dict(PUBLISHED, ac_order=1),
    ## no single one does, so two groups: how T is centered (mean removed, and
    ## a constant that balances the mean of T^2), and how R and alpha are fitted
    pub_center=dict(
        PUBLISHED, remove_median=False, fit_constant=True, flat_constant=True
    ),
    pub_fit=dict(PUBLISHED, taus=2, ac_order=1, alpha_xro=True),
    ## then ac1 with one of published's settings (two of them exist already:
    ## ac3, three harmonics, and ac1_hmonth, h_hat by calendar month)
    ac1_lag1=dict(ROUND2, ac_order=1, taus=1),
    ac1_median=dict(ROUND2, ac_order=1, remove_median=True),
    ac1_noconst=dict(ROUND2, ac_order=1, fit_constant=False, flat_constant=False),
    ac1_resnoise=dict(ROUND2, ac_order=1, fit_noise=False, noise_scale=1.45),
    ac1_alphamonth=dict(ROUND2, ac_order=1, alpha_xro=False, alpha_harmonic=False),
    ## alpha on T alone (Dec 11, 2026; #12): as ac1 (same RO and control), with
    ## alpha fitted on T, T^2 and T^3 by least squares (no h_hat, no lagged
    ## instruments), 1 harmonic and a constant without seasonal cycle. With
    ## lag-2 instruments, leaving out h_hat biases alpha, since T two months
    ## earlier is correlated with h_hat (ro_sensitivity/alpha_on_T.py)
    ac1_alphaTc=dict(
        ROUND2, ac_order=1, alpha_xro=False, alpha_harmonic=True, alpha_constant=True
    ),
)


## the comparisons shown together in diagnostics.py, by name
GROUPS = dict(
    round1=[
        "published",
        "mean_noconst",
        "nlseas_hmonth",
        "nlseas_hconst",
        "nlflat_hmonth",
        "nlflat_hconst",
    ],
    round2=["nlseas_hconst", "ac3", "ac2", "ac1", "ac3_neg", "ac2_neg", "ac1_neg"],
    round2_fwd=["ac3", "ac1", "fwd_ac3", "fwd_ac1", "fwd_ac3_neg", "fwd_ac1_neg"],
    round3=["ac1", "ac1_split", "ac1_alphaT"],
    mld=[
        "ac1_split",
        "ac1_mld_seas",
        "ac1_mld_time",
        "ac1_mld_seas_pen",
        "ac1_mld_time_pen",
    ],
    cseas=["ac1", "ac1_cseas"],
    hwin=["ac1", "ac1_hmonth", "ac1_hwin", "ac1_hwin_month"],
    tvar=["ac1", "ac1_t50", "ac1_rsst"],
)


## the experiments' reference window and mixed-layer depth (m; the mean depth
## if the case's mld varies), as in the RO-experiments fig scripts
REF_YEAR = 1870
H_ML = 50


def get_case_dir(tag):
    """
    A case's folder of saved fits and simulations.

    Args:
        - tag (str): the case's tag (a key of CASES), or a folder of further
          experiments on it (e.g. "ac1_seasonR")

    Returns:
        - case_dir (str): SAVE_FP/ro_sensitivity/<tag>
    """

    ## under SAVE_FP, whether a real folder or a link to scratch
    case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{tag}"

    return case_dir


def make_case_dir(tag):
    """
    A case's folder, created if it doesn't exist: on scratch (CACHE_FP), with a
    link in SAVE_FP, because home is too small. An existing folder is kept
    where it is.

    Args:
        - tag (str): the folder's name (as for get_case_dir)

    Returns:
        - case_dir (str): SAVE_FP/ro_sensitivity/<tag>
    """

    ## the folder in SAVE_FP
    case_dir = get_case_dir(tag)
    if os.path.isdir(case_dir):
        pass

    ## a link whose folder was purged from scratch: make that folder again
    elif os.path.islink(case_dir):
        os.makedirs(os.path.realpath(case_dir))

    ## a new folder on scratch, and the link to it
    else:
        scratch_dir = f"{os.environ['CACHE_FP']}/ro_sensitivity/{tag}"
        os.makedirs(scratch_dir, exist_ok=True)

        ## ro_sensitivity/ itself may not exist yet in a new SAVE_FP
        os.makedirs(os.path.dirname(case_dir), exist_ok=True)
        os.symlink(scratch_dir, case_dir)

    return case_dir


def save_sims(sims, path, varnames):
    """
    Save simulations as float32 (half the size; far more precise than needed).

    Args:
        - sims (xr.Dataset): simulated RO variables, dims (year, time, member)
        - path (str): output file
        - varnames (list of str): variables to keep

    Returns:
        - None
    """

    ## write under a temporary name, then rename, so that an interrupted run
    ## doesn't leave a partial file that looks finished
    sims[varnames].astype(np.float32).to_netcdf(f"{path}.tmp")
    os.replace(f"{path}.tmp", path)

    return None


def get_config(case):
    """
    What config.json records for a case: its settings, and the experiments'
    reference window and mixed-layer depth.

    Args:
        - case (dict): the case's settings (a value of CASES)

    Returns:
        - config (dict): the settings, with ref_year and H_ML
    """

    ## the settings shared by all cases, added to the case's own
    config = dict(case, ref_year=REF_YEAR, H_ML=H_ML)

    return config


def get_config_differences(saved, case):
    """
    The settings in which a saved case differs from its current settings.

    Settings added to CASES after the case was saved are missing from its
    config.json; they are taken as PUBLISHED's values, which are what the code
    did before each setting existed.

    Args:
        - saved (dict): the saved config.json
        - case (dict): the case's current settings (a value of CASES)

    Returns:
        - differences (dict): setting -> (saved value, current value); empty if
          the saved results have the current settings
    """

    ## fill in the settings the saved config doesn't have
    saved = dict(PUBLISHED, **saved)
    current = get_config(case)

    ## compare every setting in either one
    differences = dict()
    for name in sorted(set(saved) | set(current)):
        if saved.get(name) == current.get(name):
            pass
        else:
            differences[name] = (saved.get(name), current.get(name))

    return differences


def get_case_model(case):
    """
    The RO model, fit and simulation settings of a case.

    Args:
        - case (dict): the case's settings (a value of CASES)

    Returns:
        - model (ro_tools.xro.XRO): the model
        - fit_kwargs (dict): the fit settings (src.ro.fit_over_time)
        - sim_kwargs (dict): the simulation settings (src.ro.simulate_over_time)
    """

    ## the model: lag, harmonics and time differences
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )

    ## the terms fitted, and which of them have a seasonal cycle
    fit_kwargs = src.ro.get_fit_kwargs(
        fit_constant=case["fit_constant"],
        flat_constant=case["flat_constant"],
        flat_nonlinear=case["flat_nonlinear"],
        no_T3=case["no_T3"],
    )

    ## the simulations, with this case's noise scale
    sim_kwargs = dict(src.ro.SIM_KWARGS, noise_scale=case["noise_scale"])

    return model, fit_kwargs, sim_kwargs


def fit_case_alpha(case, data, Q, cycle):
    """
    The feedback alpha of one flux (or one part of a flux), fitted as the
    case's settings say: with XRO's own fit (R's predictors and instruments),
    with the same form as R (harmonics, flat nonlinear terms if R's are), or
    with one fit per calendar month, as in the paper drafts.

    Args:
        - case (dict): the case's settings (a value of CASES)
        - data (xr.Dataset): the case's RO data (T_3, h_hat; non-dimensional),
          dims (member, year, time)
        - Q (xr.DataArray): the flux's warming rate (yr^-1; divided by T_scale),
          centered like T, dims (member, year, time)
        - cycle (xr.DataArray): the fits' "cycle" coordinate (12 values)

    Returns:
        - alpha (xr.DataArray): the feedback (positive damps T), dims (year,
          cycle, param), param T1, T2, T3 and, with alpha_xro, h
    """

    ## the case's model and fit settings
    model, fit_kwargs, _ = get_case_model(case)

    ## the three ways to fit alpha
    if case["alpha_xro"]:
        flux_fits = src.ro.fit_flux_feedback(
            data[src.ro.VARNAMES], Q, model, fit_kwargs
        )
        alpha = src.ro.get_alpha(flux_fits)
    elif case["alpha_harmonic"]:
        alpha = src.ro.fit_alpha_harmonic(
            data["T_3"],
            Q,
            cycle=cycle,
            ac_order=model.ac_order,
            flat_nonlinear=case["flat_nonlinear"],
            fit_constant=case["alpha_constant"],
        )
    else:
        alpha = src.ro.fit_alpha(data["T_3"], Q, cycle=cycle)

    return alpha


def get_alpha_subsets(case):
    """
    The subsets of alpha's coefficients removed on their own (case setting
    alpha_split): alpha_1 alone, alpha_2 alone, and (if alpha has an h term)
    the T coefficients without h.

    Args:
        - case (dict): the case's settings (a value of CASES)

    Returns:
        - subsets (dict): experiment suffix (str) -> coefficients (list of str);
          empty without alpha_split
    """

    ## the single coefficients
    if case["alpha_split"]:
        subsets = dict(T1=["T1"], T2=["T2"])
    else:
        subsets = dict()

    ## without h: only different from all of alpha if it has an h term, which
    ## only XRO's fit gives it
    if case["alpha_split"] and case["alpha_xro"]:
        subsets["Tall"] = src.ro.R_PARAMS
    else:
        pass

    return subsets


def get_experiment_names(case):
    """
    The names of a case's perturbation experiments (get_experiment_fits), known
    without fitting anything: ensure_case checks that their files exist.

    Args:
        - case (dict): the case's settings (a value of CASES)

    Returns:
        - names (list of str): e.g. "R", "Ro", "alpha_nhf"
    """

    ## terms fixed, the ocean part, and each flux's feedback
    names = ["noise", "R", "F1", "F2_eps", "Ro"]
    for flux_type in src.ro.FLUX_TYPES:
        names.append(f"alpha_{flux_type}")

    ## the subsets of each flux's coefficients, if the case has them
    for flux_type in src.ro.FLUX_TYPES:
        for suffix in get_alpha_subsets(case):
            names.append(f"alpha_{flux_type}_{suffix}")

    return names


def get_experiment_fits(case, fits, alpha, ref_year=REF_YEAR):
    """
    The parameters of a case's perturbation experiments.

    Args:
        - case (dict): the case's settings (a value of CASES)
        - fits (xr.Dataset): fitted parameters in each window
        - alpha (dict or xr.Dataset): flux (src.ro.FLUX_TYPES) -> its feedback,
          from fit_case_alpha (or alpha.nc)
        - ref_year (int): the window whose values the experiments keep
          (REF_YEAR, 1870, for run_case; 2010 for late_baseline.py); fits and
          alpha must include it

    Returns:
        - fits_fixed (dict): experiment name -> xr.Dataset of parameters, in the
          order of get_experiment_names
    """

    ## terms fixed to their ref_year values
    terms = src.ro.RO_TERMS
    fits_fixed = dict(
        noise=src.ro.fix_terms(fits, terms["noise"], ref_year=ref_year),
        R=src.ro.fix_terms(fits, terms["R"], ref_year=ref_year),
        F1=src.ro.fix_terms(fits, terms["F1"], ref_year=ref_year),
        F2_eps=src.ro.fix_terms(fits, terms["F2"] + terms["eps"], ref_year=ref_year),
    )

    ## the ocean part of R, R_o = R + alpha (net flux), without its changes
    part_Ro = src.ro.get_R_coefs(fits) + alpha["nhf"].sel(param=src.ro.R_PARAMS)
    fits_fixed["Ro"] = src.ro.remove_change_in_R(fits, part_Ro, ref_year=ref_year)

    ## each flux's feedback (part -alpha of R, and of F1 if alpha has an h term)
    ## without its changes
    for flux_type in src.ro.FLUX_TYPES:
        fits_fixed[f"alpha_{flux_type}"] = src.ro.remove_change_in_R(
            fits, -alpha[flux_type], ref_year=ref_year
        )

    ## optionally, the same with only some of alpha's coefficients
    for flux_type in src.ro.FLUX_TYPES:
        for suffix, params in get_alpha_subsets(case).items():
            part = -alpha[flux_type].sel(param=params)
            fits_fixed[f"alpha_{flux_type}_{suffix}"] = src.ro.remove_change_in_R(
                fits, part, ref_year=ref_year
            )

    return fits_fixed


def run_case(tag):
    """
    Fit and simulate the RO for one case, and save everything listed at the top
    of this module. Overwrites the case's saved results. Takes ~4 minutes.

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - case_dir (str): the case's folder
    """

    ## the case's settings
    case = CASES[tag]
    print(tag, case, flush=True)

    ## output folder; its config.json is rewritten only at the end, so until
    ## then the case counts as unfinished
    case_dir = make_case_dir(tag)
    config_path = f"{case_dir}/config.json"
    if os.path.exists(config_path):
        os.remove(config_path)
    else:
        pass

    ## CESM2 data, centered and with h_hat as in this case
    data, T_scale = src.ro.load_ro_data(
        t_var="T_3",
        remove_median=case["remove_median"],
        h_by_month=case["h_by_month"],
        h_by_window=case["h_by_window"],
        t_source=case["t_source"],
    )

    ## save the data, with T_scale to convert T back to K
    data_out = data.copy()
    data_out.attrs["T_scale"] = T_scale
    data_out.to_netcdf(f"{case_dir}/data.nc")

    ## model, fit and simulation settings for this case
    model, fit_kwargs, sim_kwargs = get_case_model(case)

    ## fit each window
    fits = src.ro.fit_over_time(
        data[src.ro.VARNAMES],
        model,
        fit_kwargs,
        fit_noise=case["fit_noise"],
        nonpositive_T3=case["nonpositive_T3"],
    )
    fits.to_netcdf(f"{case_dir}/fits.nc")
    print("fitted", flush=True)

    ## mixed-layer depth that turns the fluxes into warming rates (m): constant,
    ## or CESM2's Niño 3 seasonal cycle (and its trend), with mean H_ML in
    ## REF_YEAR
    H = src.ro.get_mld(case["mld"], H_mean=H_ML, ref_year=REF_YEAR)

    ## the fluxes, centered the same way as T (with only the shortwave absorbed
    ## above H, if the case says so)
    Q = src.ro.load_ro_flux_data(
        T_scale,
        flux_types=src.ro.FLUX_TYPES,
        H=H,
        remove_median=case["remove_median"],
        sw_penetration=case["sw_penetration"],
    )

    ## heat flux feedbacks, saved as one variable per flux
    alpha = {}
    for flux_type in src.ro.FLUX_TYPES:
        alpha[flux_type] = fit_case_alpha(case, data, Q[flux_type], cycle=fits["cycle"])
    xr.Dataset(alpha).to_netcdf(f"{case_dir}/alpha.nc")

    ## the experiments' parameters (the names must match the files that
    ## ensure_case looks for)
    fits_fixed = get_experiment_fits(case, fits, alpha)
    assert list(fits_fixed) == get_experiment_names(case)

    ## each experiment's T^3 coefficient (a bound on R doesn't hold for R minus
    ## a part), dims (experiment, year, cycle)
    R3 = []
    for fits_exp in fits_fixed.values():
        R3.append(fits_exp["NROT_Lac"].sel(nro_form="T3", drop=True))

    ## stacked, labelled with the experiments' names
    experiments = xr.DataArray(list(fits_fixed), dims="experiment")
    xr.concat(R3, dim=experiments).to_netcdf(f"{case_dir}/experiments_R3.nc")

    ## initial condition, as in the fig scripts
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## control: each window's fitted parameters
    sims = src.ro.simulate_over_time(model, fits, X0, sim_kwargs=sim_kwargs)
    save_sims(sims, f"{case_dir}/sims_ctrl.nc", src.ro.VARNAMES)
    print("simulated: ctrl", flush=True)

    ## experiments: the perturbed parameters (T only, to save space)
    for name, fits_exp in fits_fixed.items():
        sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)
        save_sims(sims, f"{case_dir}/sims_{name}.nc", ["T_3"])
        print(f"simulated: {name}", flush=True)

    ## the settings last: the case is finished
    with open(config_path, "w") as f:
        json.dump(get_config(case), f, indent=2)
    print("done", flush=True)

    return case_dir


def get_missing_files(tag):
    """
    The files of run_case that a case's folder doesn't have: all of them if it
    was never run, some if the run was interrupted or scratch was purged.
    experiments_R3.nc isn't counted: it is only a diagnostic, and the cases of
    round 1 (README of ro_sensitivity/) were saved before it was added.

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - missing (list of str): file names
    """

    ## what run_case writes: settings, fits, and the control simulations
    names = ["config.json", "data.nc", "fits.nc", "alpha.nc", "sims_ctrl.nc"]

    ## one file per experiment
    for experiment in get_experiment_names(CASES[tag]):
        names.append(f"sims_{experiment}.nc")

    ## those not there
    missing = []
    for name in names:
        if os.path.exists(f"{get_case_dir(tag)}/{name}"):
            pass
        else:
            missing.append(name)

    return missing


def ensure_case(tag, recompute=False):
    """
    Make sure that a case's results exist with its current settings: use the
    saved ones, or create them with run_case if any file is missing.

    Stops with an error if the saved settings differ from CASES[tag]. It can't
    tell whether the code or the CESM2 data changed since; use recompute then.

    Args:
        - tag (str): the case (a key of CASES)
        - recompute (bool): run the case again, replacing its saved results

    Returns:
        - case_dir (str): the case's folder
    """

    ## saved settings that differ: stop, rather than mix or replace results
    case_dir = get_case_dir(tag)
    config_path = f"{case_dir}/config.json"
    if os.path.exists(config_path) and not recompute:
        with open(config_path) as f:
            differences = get_config_differences(json.load(f), CASES[tag])
        if differences:
            raise ValueError(
                f"case {tag}: the results in {case_dir} were made with other "
                f"settings (saved, current): {differences}. Give the new settings "
                "their own tag, or recompute the case."
            )
        else:
            pass
    else:
        pass

    ## use what's there, or run the case
    missing = get_missing_files(tag)
    if recompute:
        run_case(tag)
    elif missing:
        print(f"case {tag}: running it (missing: {', '.join(missing)})", flush=True)
        run_case(tag)
    else:
        print(f"case {tag}: using the results in {case_dir}", flush=True)

    return case_dir


def get_month_sets():
    """
    The experiments' sets of calendar months: the 12 running 3-month windows,
    Jun-Dec, Jan-May, Aug-Jan and all months.

    Returns:
        - month_sets (dict): name (str, e.g. "JFM") -> calendar months (list
          of int, 1-12)
    """

    ## running 3-month windows, named by their months' initials (e.g. NDJ)
    month_sets = dict()
    for start in range(1, 13):

        ## the window's three months, wrapping past December
        months = []
        for k in range(3):
            months.append((start - 1 + k) % 12 + 1)

        ## the name from the initials
        name = ""
        for month in months:
            name = name + calendar.month_abbr[month][0]
        month_sets[name] = months

    ## the longer sets: second half of the year, and its complement
    month_sets["Jun-Dec"] = list(range(6, 13))
    month_sets["Jan-May"] = list(range(1, 6))

    ## ASO and NDJ together, and all months
    month_sets["Aug-Jan"] = [8, 9, 10, 11, 12, 1]
    month_sets["all"] = list(range(1, 13))

    return month_sets


## the month sets, by name
MONTH_SETS = get_month_sets()

## the terms removed alone in ASO, for R_o and alpha
ASO_TERMS = ["T1", "T2"]

## the parts of the seasonal experiments -> suffix of their folder
SEASON_FOLDERS = dict(R="seasonR", Ro="seasonsplit", alpha="seasonsplit")


def load_parts(tag):
    """
    A case's saved fits, and the coefficients of R, R_o and -alpha (net heat
    flux).

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - fits (xr.Dataset): fitted parameters (fits.nc)
        - parts (dict): "R", "Ro", "alpha" -> xr.DataArray, dims (year, cycle,
          param); R and R_o have param T1-T3, -alpha (named "alpha", the part
          of R that alpha's change is removed from) has T1-T3 and, if alpha
          was fitted with one, h
    """

    ## the fits, and alpha from the net heat flux
    case_dir = get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()
    alpha = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"].load()

    ## R, and R_o = R + alpha on R's terms (as get_experiment_fits)
    R = src.ro.get_R_coefs(fits)
    parts = dict(R=R, Ro=R + alpha.sel(param=src.ro.R_PARAMS))

    ## alpha's part of R (and of F1, through its h term) is -alpha
    parts["alpha"] = -alpha

    return fits, parts


def get_season_fits(fits, part, part_name, ref_year):
    """
    The parameters of one part's seasonal experiments: its change since
    ref_year removed in each of MONTH_SETS and, for R_o and alpha, in one term
    in ASO.

    Args:
        - fits (xr.Dataset): fitted parameters, windows from ref_year on
        - part (xr.DataArray): the part's coefficients (load_parts), same
          windows
        - part_name (str): "R", "Ro" or "alpha"
        - ref_year (int): the reference window

    Returns:
        - fits_fixed (dict): experiment name -> xr.Dataset of parameters; named
          <month set> for R, <part>_<month set> and <part>_<term>_ASO otherwise
    """

    ## one experiment per month set
    fits_fixed = dict()
    for set_name, months in MONTH_SETS.items():
        if part_name == "R":

            ## R's terms in these months, fixed to the reference window
            terms = src.ro.restrict_terms_to_months(
                src.ro.RO_TERMS["R"], fits["cycle"], months
            )
            fits_fixed[set_name] = src.ro.fix_terms(fits, terms, ref_year=ref_year)
        else:

            ## the part's change kept in these months only, then removed
            part_months = src.ro.restrict_part_to_months(
                part, months, ref_year=ref_year
            )
            fits_fixed[f"{part_name}_{set_name}"] = src.ro.remove_change_in_R(
                fits, part_months, ref_year=ref_year
            )

    ## one term at a time, in ASO (not for R)
    if part_name == "R":
        pass
    else:
        for param in ASO_TERMS:
            part_months = src.ro.restrict_part_to_months(
                part.sel(param=[param]), MONTH_SETS["ASO"], ref_year=ref_year
            )
            fits_fixed[f"{part_name}_{param}_ASO"] = src.ro.remove_change_in_R(
                fits, part_months, ref_year=ref_year
            )

    return fits_fixed


def simulate_missing(tag, fits_fixed, out_dir, recompute=False):
    """
    Simulate further experiments on a case, except those already saved. Saved
    ones are kept unless the case was run again after them (by the files' times:
    their fits would be outdated). Each uses the control's seed and initial
    condition, so effects are paired differences.

    Args:
        - tag (str): the case (a key of CASES), already run
        - fits_fixed (dict): experiment name -> xr.Dataset of parameters; only
          their windows are simulated
        - out_dir (str): folder of the experiments' files, sims_<name>.nc
        - recompute (bool): simulate all of them again

    Returns:
        - None
    """

    ## the time of the case's fits
    case_dir = get_case_dir(tag)
    fit_time = max(
        os.path.getmtime(f"{case_dir}/fits.nc"),
        os.path.getmtime(f"{case_dir}/alpha.nc"),
    )

    ## the model and simulation settings, and the control's initial condition
    model, _, sim_kwargs = get_case_model(CASES[tag])
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## simulate each experiment not saved yet, or older than the case's fits
    for name, fits_exp in fits_fixed.items():
        path = f"{out_dir}/sims_{name}.nc"
        is_saved = os.path.exists(path) and os.path.getmtime(path) > fit_time
        if is_saved and not recompute:
            print(f"exists: {name}", flush=True)
        else:

            ## T in single precision (as run_case)
            sims = src.ro.simulate_over_time(model, fits_exp, X0, sim_kwargs=sim_kwargs)

            ## save it, and echo progress to the log
            save_sims(sims, path, ["T_3"])
            print(f"simulated: {name}", flush=True)

    return None


def run_season_experiments(
    tag, period="late", part_names=("R", "Ro", "alpha"), recompute=False
):
    """
    Simulate a case's seasonal experiments: the change of R, R_o or alpha since
    the period's reference window removed in some calendar months only. Creates
    the case first if needed (ensure_case).

    Only the windows from the reference to the end of the period are simulated.
    Saved experiments are kept unless the case was run again after them
    (simulate_missing). As for ensure_case, changes in the code need recompute.

    Args:
        - tag (str): the case (a key of CASES)
        - period (str): "late" (2010 -> 2080) or "early" (1870 -> 2010;
          src.ro.PERIODS)
        - part_names (sequence of str): the parts, among "R", "Ro", "alpha"
        - recompute (bool): simulate again the experiments already saved (not
          the case itself)

    Returns:
        - None
    """

    ## the case's fits and parts
    ensure_case(tag)
    fits, parts = load_parts(tag)

    ## only the windows from the reference to the end (the others aren't used)
    ref_year = src.ro.PERIODS[period]["ref_year"]
    years = slice(ref_year, src.ro.PERIODS[period]["end_year"])
    fits = fits.sel(year=years)

    ## loop over parts, each with its output folder
    for part_name in part_names:
        out_dir = make_case_dir(
            f"{tag}_{SEASON_FOLDERS[part_name]}{src.ro.PERIODS[period]['suffix']}"
        )

        ## the experiments' parameters, and the simulations not saved yet
        fits_fixed = get_season_fits(
            fits, parts[part_name].sel(year=years), part_name, ref_year
        )
        simulate_missing(tag, fits_fixed, out_dir, recompute=recompute)

    return None


def get_case_effects(tag):
    """
    What changes a case's ENSO over time: CESM2's and the control's change since
    REF_YEAR, the effect of each part of the RO, and the sums and leftovers
    shown in the outline's RO figure. Creates the case first if needed
    (ensure_case).

    An experiment's effect is control minus experiment, where the experiment
    removes one part's change since REF_YEAR (get_experiment_fits), averaged
    over the simulated copies that diverged in neither. Effects don't have to
    add up, because the parts interact: the leftovers are what is missing.

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - effects (dict of xr.Dataset): name -> src.ro.EFFECT_STATS
          (contributions to the variance of DJF T about each window's median,
          K^2, and its skewness), dims (year,). Names:
            - "cesm2", "ctrl": change since REF_YEAR (CESM2: mean over members,
              in the case's own T variable)
            - the experiments without subsets of alpha's coefficients ("R",
              "Ro", "alpha_nhf", ...)
            - "other_terms": F1 + (F2 and eps) + noise
            - "other_fluxes": alpha's latent + longwave
            - "left_terms": ctrl - R - other_terms
            - "left_R": R - Ro - alpha_nhf. Not only interactions: if alpha has
              an h term, its experiment also removes that part of F1
            - "left_alpha": alpha_nhf - alpha_fsns - other_fluxes; includes the
              sensible heat flux, which has no experiment of its own
    """

    ## the case's CESM2 data, with T's scale
    case_dir = ensure_case(tag)
    data = xr.open_dataset(f"{case_dir}/data.nc")
    T_scale = data.attrs["T_scale"]

    ## its control simulations
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

    ## the experiments, without the subsets of alpha's coefficients
    names = ["noise", "R", "F1", "F2_eps", "Ro"]
    for flux_type in src.ro.FLUX_TYPES:
        names.append(f"alpha_{flux_type}")

    ## control minus experiment for each, and the control's change ("ctrl")
    effects = src.ro.get_effects(case_dir, sims_ctrl, T_scale, names)

    ## the same statistics for CESM2, mean over members
    cesm2 = src.ro.get_contributions(data, T_scale)
    cesm2["skew"] = src.ro.get_djf_skew(data, T_scale)
    cesm2 = cesm2[src.ro.EFFECT_STATS].mean("member")

    ## as a change since the reference window
    effects["cesm2"] = cesm2 - cesm2.sel(year=REF_YEAR)

    ## the parts compared with R, and with the shortwave
    effects["other_terms"] = effects["F1"] + effects["F2_eps"] + effects["noise"]
    effects["other_fluxes"] = effects["alpha_lhflx"] + effects["alpha_flns"]

    ## what each split leaves out
    effects["left_terms"] = effects["ctrl"] - effects["R"] - effects["other_terms"]
    effects["left_R"] = effects["R"] - effects["Ro"] - effects["alpha_nhf"]
    effects["left_alpha"] = (
        effects["alpha_nhf"] - effects["alpha_fsns"] - effects["other_fluxes"]
    )

    return effects


def get_season_effects(tag, period):
    """
    Effects of a case's seasonal experiments at the end of a period: control
    minus the experiment that removes the change of R, R_o or alpha since the
    period's start in some calendar months only. Simulates the experiments
    first if needed (run_season_experiments).

    Args:
        - tag (str): the case (a key of CASES)
        - period (str): "late" (2010 -> 2080) or "early" (1870 -> 2010;
          src.ro.PERIODS)

    Returns:
        - effects (xr.Dataset): src.ro.EFFECT_STATS (K^2, and skewness), mean
          over copies, dims (part, month_set); part "R", "Ro", "alpha"
        - se (xr.Dataset): their standard errors, same dims
    """

    ## the simulations, created if needed
    run_season_experiments(tag, period)
    end_year = src.ro.PERIODS[period]["end_year"]

    ## T's scale, and the control at the end of the period
    case_dir = get_case_dir(tag)
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc").sel(year=[end_year])

    ## loop over parts, each with its folder
    effects = []
    ses = []
    for part_name, folder in SEASON_FOLDERS.items():
        part_dir = get_case_dir(f"{tag}_{folder}{src.ro.PERIODS[period]['suffix']}")

        ## file names start with the part, except R's (get_season_fits)
        if part_name == "R":
            prefix = ""
        else:
            prefix = f"{part_name}_"

        ## each month set's paired effect, without the single window's dim
        part_effects = []
        part_ses = []
        for set_name in MONTH_SETS:
            sims = xr.open_dataset(f"{part_dir}/sims_{prefix}{set_name}.nc")
            effect, se = src.ro.get_effect_and_se(
                sims_ctrl, sims.sel(year=[end_year]), T_scale
            )

            ## collect them
            part_effects.append(effect.squeeze("year", drop=True))
            part_ses.append(se.squeeze("year", drop=True))

        ## stack this part's month sets
        month_set = xr.DataArray(list(MONTH_SETS), dims="month_set")
        effects.append(xr.concat(part_effects, dim=month_set))
        ses.append(xr.concat(part_ses, dim=month_set))

    ## stack the parts
    part = xr.DataArray(list(SEASON_FOLDERS), dims="part")
    effects = xr.concat(effects, dim=part)
    ses = xr.concat(ses, dim=part)

    return effects, ses


## the RO's terms outside R that run_case only removes together (F2_eps): each
## alone, with its name in src.ro.RO_TERMS
SINGLE_TERMS = ["F2", "eps"]


def get_other_term_effects(tag):
    """
    The effects of the RO's terms outside R, one by one: get_case_effects, with
    F2 and eps also separately (run_case only removes their changes together,
    which hides effects that cancel). Simulates those two first if needed, in
    <tag>_singleterms/.

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - effects (dict of xr.Dataset): as get_case_effects, with "F2" and "eps"
          added; src.ro.EFFECT_STATS, dims (year,)
    """

    ## the case's effects (which creates the case if needed)
    effects = get_case_effects(tag)

    ## F2 or eps fixed to its REF_YEAR values, in every window
    case_dir = get_case_dir(tag)
    fits = xr.open_dataset(f"{case_dir}/fits.nc").load()

    ## one set of parameters per term
    fits_fixed = dict()
    for name in SINGLE_TERMS:
        fits_fixed[name] = src.ro.fix_terms(
            fits, src.ro.RO_TERMS[name], ref_year=REF_YEAR
        )

    ## simulate them if they aren't saved
    out_dir = make_case_dir(f"{tag}_singleterms")
    simulate_missing(tag, fits_fixed, out_dir)

    ## T's scale and the control
    T_scale = xr.open_dataset(f"{case_dir}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

    ## control minus experiment, as for the case's own experiments
    single = src.ro.get_effects(out_dir, sims_ctrl, T_scale, SINGLE_TERMS)

    ## added to the others
    for name in SINGLE_TERMS:
        effects[name] = single[name]

    return effects


def get_cloud_sensitivity():
    """
    How much the shortwave cloud effect over Niño 3 changes per % of low, mid
    and high cloud, in each window and calendar month of CESM2, and the cloud
    anomalies themselves. Uses CESM2 only, so it is the same for all cases.

    The fit (src.stats.regress_by_month, pooling members and years) is
        swcre = -(k_low C_low + k_mid C_mid + k_high High*) + residual
    with High* = high cloud minus its regression on mid cloud, so that the deep
    convective cloud that the two bands share counts as mid cloud.

    Returns:
        - clouds (xr.Dataset): anomalies (%) from each window and calendar
          month's mean, variables src.data.CLOUD_VARNAMES (cldhgh is High*),
          dims (member, year, time)
        - k (xr.DataArray): W m^-2 %^-1, positive where more cloud means less
          sunlight, dims (year, month, predictor)
    """

    ## cloud shortwave effect (W m^-2) and cloud fractions (% of area), Niño 3
    ## anomalies from the ensemble mean, dims (member, time)
    obs = xr.Dataset()
    obs["swcre"] = src.data.load_F("swcre", region="3")
    for name in src.data.CLOUD_VARNAMES:
        obs[name] = 100 * src.data.load_region_avg(name, region="3")

    ## cut into the RO's windows, full ones only, dims (member, year, time)
    obs = src.utils.get_windowed(
        obs, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    obs = obs.sel(year=slice(None, src.ro.LAST_YEAR))

    ## remove each window and calendar month's mean: the regressions below have
    ## no intercept
    center = obs.groupby("time.month").mean(["time", "member"])
    obs = (obs.groupby("time.month") - center).load()

    ## High*: high cloud minus its regression on mid cloud
    clouds = obs[src.data.CLOUD_VARNAMES].copy()
    clouds["cldhgh"], _ = src.stats.remove_regression_by_month(
        obs["cldhgh"], obs["cldmed"]
    )

    ## regress -swcre on the three clouds (minus, so that k > 0)
    X = clouds.to_dataarray(dim="predictor")
    X = X.transpose("member", "year", "time", "predictor")
    k, _ = src.stats.regress_by_month(X, -obs["swcre"])

    return clouds.drop_vars("month", errors="ignore"), k


def get_flux_factor(case, T_scale):
    """
    What 1 W m^-2 of surface shortwave gives the RO's T equation in a case: the
    warming rate of its mixed layer, divided by T_scale. Includes the case's
    mixed-layer depth (mld) and shortwave penetration (sw_penetration), as
    src.ro.load_ro_flux_data does.

    Args:
        - case (dict): the case's settings (a value of CASES)
        - T_scale (float): standard deviation of T (K)

    Returns:
        - factor (float or xr.DataArray): yr^-1 (W m^-2)^-1; a float for a
          constant depth, else dims (year, time)
    """

    ## mixed-layer depth (m): a number, or dims (time,)
    H = src.ro.get_mld(case["mld"], H_mean=H_ML, ref_year=REF_YEAR)

    ## warming rate (K yr^-1) of 1 W m^-2, non-dimensional
    factor = src.data.flux_to_tendency(1.0, H=H) / T_scale

    ## only the part absorbed above H, if the case says so
    if case["sw_penetration"]:
        factor = factor * src.ro.get_sw_absorbed_fraction(H)
    else:
        pass

    ## a depth that varies in time: cut into windows like the fluxes
    if isinstance(factor, xr.DataArray):
        factor = src.utils.get_windowed(
            factor, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
        )
        factor = factor.sel(year=slice(None, src.ro.LAST_YEAR))
    else:
        pass

    return factor


def center_like_case(x, case):
    """
    Remove each window and calendar month's median or mean (over members and
    years), whichever the case removes from T and the fluxes.

    Args:
        - x (xr.DataArray): dims (member, year, time)
        - case (dict): the case's settings (a value of CASES)

    Returns:
        - x_centered (xr.DataArray): same dims
    """

    ## as src.ro.load_ro_flux_data
    if case["remove_median"]:
        center = x.groupby("time.month").median(["time", "member"])
    else:
        center = x.groupby("time.month").mean(["time", "member"])

    ## drop the month label that groupby adds
    x_centered = (x.groupby("time.month") - center).drop_vars("month")

    return x_centered


def get_cloud_alpha(tag):
    """
    The feedback alpha* of the shortwave cloud effect (swcre = all-sky minus
    clear-sky shortwave) over Niño 3, and its split into clouds, fitted as the
    case's alpha is (fit_case_alpha). Runs the case first if needed.

    Each part of swcre, -k_i C_i (get_cloud_sensitivity), is fitted like a flux.
    The fit is linear in the flux, so the parts add up to alpha*.

    Low cloud's part changes because k changes (the sunlight blocked per % of
    cloud) or because the clouds' response to T, beta, does. Two more fits
    separate them, each with one of the two kept as in REF_YEAR:
        - "low_k": each window's k on REF_YEAR's clouds and T
        - "low_beta": REF_YEAR's k on each window's clouds and T
    Their changes since REF_YEAR don't add up exactly to low cloud's: the rest
    is both changing together. (With one fit per calendar month they are
    (change in k) beta and k (change in beta); this form works for any fit. If
    the case's mixed-layer depth varies in time, its change goes with k.)

    Args:
        - tag (str): the case (a key of CASES)

    Returns:
        - alpha (xr.Dataset): positive damps T; variables "total" (alpha*),
          "cldlow", "cldmed", "cldhgh" (High*), "resid" (total minus the three),
          "low_k" and "low_beta"; dims (year, cycle, param), param T1 (yr^-1),
          T2 (K^-1 yr^-1), T3 (K^-2 yr^-1). The fit's h term, if any, is left out
    """

    ## the case's RO data (T, h_hat; non-dimensional) and fits
    case = CASES[tag]
    case_dir = ensure_case(tag)
    data = xr.open_dataset(f"{case_dir}/data.nc").load()

    ## T's scale (K), and the fits' seasonal coordinate
    T_scale = data.attrs["T_scale"]
    cycle = xr.open_dataset(f"{case_dir}/fits.nc")["cycle"].load()

    ## clouds (%), k (W m^-2 %^-1), and the conversion to the T equation's units
    clouds, k = get_cloud_sensitivity()
    factor = get_flux_factor(case, T_scale)

    ## each cloud's part of swcre as a warming rate (yr^-1)
    Q = xr.Dataset()
    for name in src.data.CLOUD_VARNAMES:
        k_cloud = k.sel(predictor=name, drop=True)
        part = -(clouds[name].groupby("time.month") * k_cloud).drop_vars("month")
        Q[name] = center_like_case(part * factor, case)

    ## the total, as the case's other fluxes, and what the clouds don't explain
    Q["total"] = src.ro.load_ro_flux_data(
        T_scale,
        flux_types=["swcre"],
        H=src.ro.get_mld(case["mld"], H_mean=H_ML, ref_year=REF_YEAR),
        remove_median=case["remove_median"],
        sw_penetration=case["sw_penetration"],
    )["swcre"].load()
    Q["resid"] = Q["total"] - Q["cldlow"] - Q["cldmed"] - Q["cldhgh"]

    ## REF_YEAR's k and conversion in every window, on each window's low cloud
    k_low = k.sel(predictor="cldlow", drop=True)
    k_ref = k_low.sel(year=REF_YEAR, drop=True)
    part = -(clouds["cldlow"].groupby("time.month") * k_ref).drop_vars("month")

    ## the conversion varies only if the mixed-layer depth does
    if isinstance(factor, xr.DataArray):
        part = part * factor.sel(year=REF_YEAR, drop=True)
    else:
        part = part * factor
    Q["low_beta"] = center_like_case(part, case)

    ## fit all of these on each window's T (and h_hat)
    alpha = xr.Dataset()
    for name in Q.data_vars:
        Q_one = Q[name].transpose("member", "year", "time")
        alpha[name] = fit_case_alpha(case, data, Q_one, cycle=cycle)

    ## REF_YEAR's low cloud repeated in every window, times each window's k
    years = data["year"]
    low_ref = clouds["cldlow"].sel(year=REF_YEAR, drop=True).expand_dims(year=years)

    ## as a warming rate, centered
    part = -(low_ref.groupby("time.month") * k_low).drop_vars("month")
    Q_k = center_like_case(part * factor, case).transpose("member", "year", "time")

    ## fitted on REF_YEAR's T (and h_hat), also repeated
    data_ref = data.sel(year=REF_YEAR, drop=True).expand_dims(year=years)
    data_ref = data_ref.transpose("member", "year", "time")
    alpha["low_k"] = fit_case_alpha(case, data_ref, Q_k, cycle=cycle)

    ## T's terms per kelvin: alpha_n is divided by T_scale^(n-1)
    per_K = xr.DataArray(
        [1.0, T_scale, T_scale**2], coords=dict(param=src.ro.R_PARAMS), dims="param"
    )
    alpha = alpha.sel(param=src.ro.R_PARAMS) / per_K

    return alpha


def get_cloud_alpha_profile(tag, years):
    """
    Equatorial profiles of the shortwave cloud feedback alpha* and of its low
    and mid cloud parts, and of mid cloud's response to T: at each longitude
    of the 5°S-5°N band (src.data.EQ_PROFILE_LONS), the local series fitted on
    the Niño 3 T as the case's alpha is (fit_case_alpha), as get_cloud_alpha
    does over Niño 3.

    The split into clouds is local: at each longitude, in each window and
    calendar month, -swcre is regressed on that longitude's low cloud, mid
    cloud and High* (high cloud minus its regression on mid cloud there), as
    get_cloud_sensitivity does with the Niño 3 averages. The fit is linear, so
    alpha*'s Niño 3 longitudes average to about get_cloud_alpha's "total" (the
    band mean is not cos-latitude weighted); the parts don't, since k is fitted
    at each longitude rather than once for Niño 3.

    Args:
        - tag (str): the case (a key of CASES)
        - years (list of int): the windows (window centers) to fit

    Returns:
        - alpha (xr.Dataset): dims (year, cycle, param, longitude), param T1,
          T2, T3, per kelvin (as get_cloud_alpha):
            - "total" (alpha*), "cldlow", "cldmed", "cldhgh" (High*), "resid"
              (total minus the three): positive damps T; T1 in yr^-1
            - "beta_low", "beta_mid": low and mid cloud's response to T,
              C = beta_1 T + beta_2 T^2 + beta_3 T^3 (T1 in % K^-1, positive:
              more cloud over a warm Niño 3)
    """

    ## the case's settings, and its folder (running the case if needed)
    case = CASES[tag]
    case_dir = ensure_case(tag)

    ## its RO data (T, h_hat; non-dimensional) in the windows wanted, and T's
    ## scale (K)
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    T_scale = data.attrs["T_scale"]
    data = data.sel(year=years)

    ## the fits' seasonal coordinate, and the conversion of W m^-2 to the T
    ## equation's units (a float, or dims (year, time) if the depth varies)
    cycle = xr.open_dataset(f"{case_dir}/fits.nc")["cycle"].load()
    factor = get_flux_factor(case, T_scale)
    if isinstance(factor, xr.DataArray):
        factor = factor.sel(year=years)
    else:
        pass

    ## swcre (W m^-2) and cloud fractions (%) along the equator, anomalies from
    ## the ensemble mean, dims (member, time, longitude)
    obs = xr.Dataset()
    obs["swcre"] = src.data.load_F("swcre", region="eq")
    for name in src.data.CLOUD_VARNAMES:
        obs[name] = 100 * src.data.load_region_avg(name, region="eq")

    ## cut into the RO's windows, the ones wanted, dims (member, year, time,
    ## longitude)
    obs = src.utils.get_windowed(
        obs, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    obs = obs.sel(year=years)

    ## remove each window and calendar month's mean, as get_cloud_sensitivity
    ## (the regressions have no intercept)
    center = obs.groupby("time.month").mean(["time", "member"])
    obs = (obs.groupby("time.month") - center).drop_vars("month").load()

    ## one longitude at a time (the regressions take (member, year, time))
    names = ["total"] + src.data.CLOUD_VARNAMES + ["resid", "beta_low", "beta_mid"]
    profiles = []
    for lon in obs.longitude.values:
        obs_x = obs.sel(longitude=lon, drop=True)

        ## High*: high cloud minus its regression on mid cloud, here
        clouds = obs_x[src.data.CLOUD_VARNAMES].copy()
        clouds["cldhgh"], _ = src.stats.remove_regression_by_month(
            obs_x["cldhgh"], obs_x["cldmed"]
        )

        ## k (W m^-2 %^-1, positive: more cloud, less sunlight), dims (year,
        ## month, predictor)
        X = clouds.to_dataarray(dim="predictor")
        X = X.transpose("member", "year", "time", "predictor")
        k, _ = src.stats.regress_by_month(X, -obs_x["swcre"])

        ## the flux series to fit, as warming rates centered like the case's
        Q = xr.Dataset()
        Q["total"] = center_like_case(obs_x["swcre"] * factor, case)

        ## each cloud's part, -k_i C_i, as a warming rate
        for name in src.data.CLOUD_VARNAMES:
            k_cloud = k.sel(predictor=name, drop=True)
            part = -(clouds[name].groupby("time.month") * k_cloud)
            Q[name] = center_like_case(part.drop_vars("month") * factor, case)

        ## what the three clouds don't explain
        Q["resid"] = Q["total"] - Q["cldlow"] - Q["cldmed"] - Q["cldhgh"]

        ## low and mid cloud themselves (%), whose fits are minus their
        ## responses to T
        Q["beta_low"] = center_like_case(obs_x["cldlow"], case)
        Q["beta_mid"] = center_like_case(obs_x["cldmed"], case)

        ## fit each on T as the case's alpha
        fits_x = xr.Dataset()
        for name in names:
            Q_one = Q[name].transpose("member", "year", "time")
            fits_x[name] = fit_case_alpha(case, data, Q_one, cycle=cycle)
        profiles.append(fits_x.sel(param=src.ro.R_PARAMS))

    ## stacked along longitude
    alpha = xr.concat(profiles, dim=obs.longitude)

    ## the cloud response: minus the fit (fit_case_alpha's alpha damps T)
    alpha["beta_low"] = -alpha["beta_low"]
    alpha["beta_mid"] = -alpha["beta_mid"]

    ## T's terms per kelvin: coefficient n is divided by T_scale^(n-1)
    per_K = xr.DataArray(
        [1.0, T_scale, T_scale**2], coords=dict(param=src.ro.R_PARAMS), dims="param"
    )
    alpha = alpha / per_K
    alpha = alpha.transpose("year", "cycle", "param", "longitude")

    return alpha
