"""
The recharge oscillator (RO) steps shared by the RO figures.

The RO figures (fig:RO-validation, fig:gr-over-time, fig:RO-experiments*) all fit
the same nonlinear RO in 40-year windows of CESM2 output and simulate it with the
fitted parameters. These functions do that once, the same way for every figure.
They follow the "Load data" to "validate" cells of explore/RO-change-over-time_NL.py.
The RO model is ro_tools.xro.XRO from ~/ro_tools (installed editable in envs/);
with these settings it gives the same fits and simulations as the old copy in
src/XRO.py (to roundoff), so the figures match the paper drafts.

The RO's variables are non-dimensional: T is divided by the standard deviation
of the Niño 3 index (all members and times) and h by that of the western
Pacific thermocline index h_w.
"""

import json
import os
import warnings

import numpy as np
import scipy.stats
import xarray as xr

## the RO model (Sen Zhao's XRO, modified), and its noise estimate, from ~/ro_tools
import ro_tools.fit
import ro_tools.validate
import ro_tools.xro

import src.constants
import src.data
import src.stats
import src.utils


## windows: 40 years long, centered every 10 years; the window centered on 2090
## runs past the end of the simulation, so 2080 is the last one kept
WINDOW_SIZE = 480


STRIDE = 120


LAST_YEAR = 2080


## RO variables: Niño 3 SST index and thermocline depth with its linear
## dependence on T removed ("h_hat")
VARNAMES = ["T_3", "h_hat"]


## which nonlinear terms to fit: T^2 and T^3 in the T equation, T^2 in the h
## equation; ac_mask_idx=None lets every term vary with the seasonal cycle
FIT_KWARGS = dict(ac_mask_idx=None, maskNT=["T2", "T3"], maskNH=["T2"])


## entries of ac_mask_idx (fit_matrix): (equation, predictor) pairs whose
## coefficient has no seasonal cycle. Equations: 0 = T, 1 = h. With the
## nonlinear terms of FIT_KWARGS and fit_constant=True, the predictors are
## T, h, T^2, T^3, constant (T equation) and T, h, T^2, constant (h equation).
## The constant in both equations:
AC_MASK_CONSTANT = [(0, 4), (1, 3)]


## the nonlinear terms: T^2 and T^3 in the T equation, T^2 in the h equation
AC_MASK_NONLINEAR = [(0, 2), (0, 3), (1, 2)]


## the same two masks without the T^3 term (no_T3 in get_fit_kwargs): the T
## equation's predictors are then T, h, T^2, constant, so its constant moves
## from position 4 to 3 (fit_matrix puts the constant after the nonlinear terms)
AC_MASK_CONSTANT_NO_T3 = [(0, 3), (1, 3)]
AC_MASK_NONLINEAR_NO_T3 = [(0, 2), (1, 2)]


def get_fit_kwargs(
    fit_constant=False, flat_constant=False, flat_nonlinear=False, no_T3=False
):
    """
    Arguments for fit_matrix: FIT_KWARGS's nonlinear terms, optionally with a
    constant and with some coefficients' seasonal cycle removed. The defaults
    give FIT_KWARGS.

    Args:
        - fit_constant (bool): fit a constant in each equation
        - flat_constant (bool): no seasonal cycle on the constant (needs
          fit_constant)
        - flat_nonlinear (bool): no seasonal cycle on the nonlinear terms
        - no_T3 (bool): leave the T^3 term out of the T equation (its
          coefficient is then zero in the fits)

    Returns:
        - fit_kwargs (dict): passed to model.fit_matrix (via fit_over_time)
    """

    ## the T equation's nonlinear terms, and the masks for their positions
    if no_T3:
        maskNT = ["T2"]
        mask_constant = AC_MASK_CONSTANT_NO_T3
        mask_nonlinear = AC_MASK_NONLINEAR_NO_T3
    else:
        maskNT = FIT_KWARGS["maskNT"]
        mask_constant = AC_MASK_CONSTANT
        mask_nonlinear = AC_MASK_NONLINEAR

    ## the (equation, predictor) pairs whose coefficient has no seasonal cycle
    ac_mask_idx = []
    if flat_constant:
        assert fit_constant, "flat_constant needs fit_constant"
        ac_mask_idx += mask_constant
    else:
        pass
    if flat_nonlinear:
        ac_mask_idx += mask_nonlinear
    else:
        pass

    ## fit_matrix takes None for "every coefficient has a seasonal cycle"
    if len(ac_mask_idx) == 0:
        ac_mask_idx = None
    else:
        pass

    ## FIT_KWARGS with these settings
    fit_kwargs = dict(
        FIT_KWARGS, fit_constant=fit_constant, ac_mask_idx=ac_mask_idx, maskNT=maskNT
    )

    return fit_kwargs


## simulations: 500 copies of 40 years for each window, with white noise whose
## covariance and seasonal amplitude come from the fit residuals. The noise is
## scaled up by 1.45, a value tuned by hand so the simulated variance matches
## CESM2's (the fit's residuals underestimate the noise needed). The seed makes
## the simulations repeatable.
SIM_KWARGS = dict(
    nyear=40,
    ncopy=500,
    seed=1000,
    noise_type="white",
    use_noise_cov=True,
    is_xi_stdac=True,
    noise_scale=1.45,
)


def get_model(taus=1, ac_order=3, is_forward=False):
    """
    The RO model used for all fits: seasonal cycle with 12 steps per year and
    ac_order harmonics (3 by default), fitted with centered time differences (or
    forward ones). The covariances in the fit use lag taus for each harmonic.
    XRO's default for centered differences is 1; with 2, the lagged state no
    longer overlaps the centered difference, so it shares none of its noise. For
    forward differences, lag 1 is enough.

    Args:
        - taus (int): lag (time steps) of the fit's covariances, for every harmonic
        - ac_order (int): number of harmonics of every seasonal coefficient
        - is_forward (bool): forward time differences (else centered)

    Returns:
        - model (ro_tools.xro.XRO): model object (fits and simulates)
    """

    ## monthly steps; the same lag for the mean and each harmonic
    model = ro_tools.xro.XRO(
        ncycle=12,
        ac_order=ac_order,
        is_forward=is_forward,
        taus=[taus] * (ac_order + 1),
    )

    return model


def load_ro_data(
    t_var="T_3",
    remove_median=True,
    h_by_month=True,
    h_by_window=False,
    t_source="sst",
):
    """
    Windowed, non-dimensional T and h_hat for fitting the RO.

    Steps (as in explore/RO-change-over-time_NL.py): load the indices (ensemble mean
    removed); fill the one missing h value (January 1850, one member) with 0;
    divide T by the standard deviation of T_3 and h by that of h_w; cut into
    windows; remove h's linear dependence on T (pooling all windows or
    separately for each window, and separately for each calendar month or not);
    and remove each window's median (or mean) for each calendar month.

    Args:
        - t_var (str): SST index for T, from Th_anom.nc ("T_3", "T_34", ...)
        - remove_median (bool): if True, remove each window's median for each
          calendar month (ENSO is skewed, so the median is a better "neutral"
          state); if False, remove the mean
        - h_by_month (bool): if True, regress h on T separately for each calendar
          month (12 coefficients); if False, use one coefficient for all months
        - h_by_window (bool): if True, regress h on T separately for each window
          (pooling members and times), so the coefficient can follow changes in
          ENSO's structure; if False, pool all windows (one fit for the record)
        - t_source (str): which variable T_3 is (src.data.load_T3_anom): "sst"
          (Niño 3 SST), "ml50" (Niño 3 temperature over the top 50 m) or "rsst"
          (Niño 3 SST minus the 15S-15N mean SST). It keeps the name T_3, so
          the rest of the code is unchanged. Only with t_var="T_3"

    Returns:
        - data (xr.Dataset): t_var and "h_hat", dims (member, year, time),
          non-dimensional
        - T_scale (float): standard deviation of T_3 (K), to convert T back to K
          (of the variable chosen by t_source)
    """

    ## monthly indices (ensemble mean removed), dims (member, time)
    Th = src.utils.load_cesm_indices()[list({t_var, "T_3", "h", "h_w"})]

    ## another variable as T_3: only for the Niño 3 T (the other indices have
    ## no 50 m or relative version here)
    if t_source == "sst":
        pass
    elif t_var == "T_3":
        Th["T_3"] = src.data.load_T3_anom(t_source).sel(time=Th.time)
    else:
        raise ValueError(f"t_source={t_source!r} needs t_var='T_3', not {t_var!r}")

    ## h is missing for one member in January 1850
    Th = Th.fillna(0)

    ## scales for non-dimensionalizing: overall standard deviations
    T_scale = Th["T_3"].std().values.item()
    h_scale = Th["h_w"].std().values.item()

    ## non-dimensional T and h
    data = xr.Dataset()
    data[t_var] = Th[t_var] / T_scale
    data["h"] = Th["h"] / h_scale

    ## cut into windows, dims (member, year, time); keep full windows
    data = src.utils.get_windowed(data, window_size=WINDOW_SIZE, stride=STRIDE)
    data = data.sel(year=slice(None, LAST_YEAR))

    ## dimensions pooled in the regression of h on T: leaving "year" out gives
    ## one coefficient per window (the regression broadcasts over it)
    if h_by_window:
        reg_dims = ["time", "member"]
    else:
        reg_dims = ["time", "member", "year"]

    ## h without its linear dependence on T: one regression per calendar month,
    ## or one for all months
    if h_by_month:
        data["h_hat"] = src.utils.remove_sst_dependence_v2(
            Th=data, h_var="h", T_var=t_var, dims=reg_dims
        )
    else:
        data["h_hat"] = src.utils.remove_sst_dependence_core(
            h=data["h"], T=data[t_var], dims=reg_dims
        )

    ## each window's median or mean for each calendar month (over members, times)
    if remove_median:
        center = data.groupby("time.month").median(["time", "member"])
    else:
        center = data.groupby("time.month").mean(["time", "member"])

    ## remove it
    data = data.groupby("time.month") - center

    return data[[t_var, "h_hat"]], T_scale


def fit_window(data, model, fit_kwargs=FIT_KWARGS, nonpositive_T3=False):
    """
    Fit the RO to one window (or any record), pooling all ensemble members.

    Args:
        - data (xr.Dataset): RO variables, dims (member, time) or (time,)
        - model (ro_tools.xro.XRO): model to fit (from get_model)
        - fit_kwargs (dict): passed to model.fit_matrix
        - nonpositive_T3 (bool): if True, bound the T^3 coefficient of the T
          equation at zero in every month, so the cubic term always damps
          (ro_tools.validate.fit_with_T3_bound)

    Returns:
        - fit (xr.Dataset): fitted parameters and residual statistics
    """

    ## silencing the fit's warnings, as the old script did
    with warnings.catch_warnings(action="ignore"):
        if nonpositive_T3:
            fit = ro_tools.validate.fit_with_T3_bound(model, data, **fit_kwargs)

            ## the months held at the bound, as a variable (attrs don't survive
            ## stacking the windows)
            fit["T3_bound_months"] = xr.DataArray(fit.attrs["T3_bound_months"])
        else:
            fit = model.fit_matrix(data, **fit_kwargs)

    return fit


def fit_over_time(
    data, model, fit_kwargs=FIT_KWARGS, fit_noise=False, nonpositive_T3=False
):
    """
    Fit the RO separately in each window, pooling all ensemble members.

    Args:
        - data (xr.Dataset): RO variables, dims (member, year, time), as from
          load_ro_data
        - model (ro_tools.xro.XRO): model to fit (from get_model)
        - fit_kwargs (dict): passed to model.fit_matrix
        - fit_noise (bool): if True, replace the noise from the fit's residuals
          with ro_tools.fit.set_fit_noise's estimate, which corrects for the
          residuals' memory (so the simulations need no noise_scale)
        - nonpositive_T3 (bool): bound the T^3 coefficient at zero in every
          month (fit_window)

    Returns:
        - fits (xr.Dataset): fitted parameters and residual statistics, with a
          "year" dimension
    """

    ## fit each window
    fits = []
    for year in data.year:
        fit = fit_window(data.sel(year=year), model, fit_kwargs, nonpositive_T3)
        with warnings.catch_warnings(action="ignore"):

            ## memory-corrected noise, on the same harmonics as the operator
            if fit_noise:
                fit = ro_tools.fit.set_fit_noise(
                    fit, ac_order=model.ac_order, use_covariance=True
                )
            else:
                pass
        fits.append(fit)

    ## stack the windows along "year"
    fits = xr.concat(fits, dim=data.year)

    return fits


def get_R_at(fits, data, n_sigma, t_var="T_3"):
    """
    The SST growth rate R for an anomaly of a given size, in each window and
    calendar month.

    The fitted T equation has dT/dt = R_1 T + R_2 T^2 + R_3 T^3 + (h and noise
    terms), so the growth rate of an anomaly of size T is
    R(T) = R_1 + R_2 T + R_3 T^2. T is set to n_sigma standard deviations of T
    for that calendar month (pooling members and times in each window, then
    averaging over windows), as in the "Get coefficients" to "Do the
    reconstruction" cells of explore/RO-change-over-time_NL.py.

    Args:
        - fits (xr.Dataset): fitted parameters, with a "year" dimension (from
          fit_over_time)
        - data (xr.Dataset): the data the RO was fitted to, dims (member, year,
          time) (from load_ro_data)
        - n_sigma (float): anomaly size, in standard deviations (e.g. 1.5 for
          warm, -1.5 for cold, 0 for the linear growth rate)
        - t_var (str): name of the T variable in data

    Returns:
        - R (xr.DataArray): growth rate (yr^-1), dims (year, cycle)
    """

    ## standard deviation of T for each calendar month and window, then the
    ## average over windows (so the anomaly size is the same in every window)
    sigma_T = data[t_var].groupby("time.month").std(["time", "member"]).mean("year")

    ## match the fits' coordinate for the seasonal cycle
    sigma_T = sigma_T.rename({"month": "cycle"}).assign_coords(cycle=fits["cycle"])

    ## anomaly size for each calendar month
    T = n_sigma * sigma_T

    ## linear, quadratic, and cubic coefficients of the T equation
    R_1 = fits["Lac"].isel(ranky=0, rankx=0)
    R_2 = fits["NROT_Lac"].sel(nro_form="T2")
    R_3 = fits["NROT_Lac"].sel(nro_form="T3")

    ## growth rate of an anomaly of size T
    R = R_1 + R_2 * T + R_3 * T**2

    return R


def get_eps(fits):
    """
    The thermocline damping rate epsilon (dh/dt = -epsilon h + ...), in each
    window and calendar month.

    Args:
        - fits (xr.Dataset): fitted parameters (from fit_over_time)

    Returns:
        - eps (xr.DataArray): damping rate (yr^-1), dims (year, cycle)
    """

    ## minus the h coefficient of the h equation
    eps = -fits["Lac"].isel(ranky=1, rankx=1)

    return eps


def get_params(fits):
    """
    The RO's coefficients in one Dataset, with the usual RO signs:
    dT/dt = R_1 T + F_1 h + R_2 T^2 + R_3 T^3 + c_T and
    dh/dt = -F_2 T - eps h + b_h T^2 + c_h (+ noise).

    Args:
        - fits (xr.Dataset): fitted parameters (from fit_over_time or fit_matrix)

    Returns:
        - params (xr.Dataset): "R1", "F1", "F2", "eps", "R2", "R3", "bh", and
          "cT", "ch" if a constant was fitted; dims (cycle,) plus any of the
          fits' other dims (e.g. year)
    """

    ## the linear operator: rows are equations (T, h), columns predictors (T, h)
    L = fits["Lac"]
    terms = dict(
        R1=L.isel(ranky=0, rankx=0),
        F1=L.isel(ranky=0, rankx=1),
        F2=-L.isel(ranky=1, rankx=0),
        eps=-L.isel(ranky=1, rankx=1),
    )

    ## nonlinear terms of the T and h equations
    terms["R2"] = fits["NROT_Lac"].sel(nro_form="T2")
    terms["R3"] = fits["NROT_Lac"].sel(nro_form="T3")
    terms["bh"] = fits["NROH_Lac"].sel(nro_form="T2")

    ## the constant, if fitted
    if "const_Lac" in fits:
        terms["cT"] = fits["const_Lac"].isel(ranky=0)
        terms["ch"] = fits["const_Lac"].isel(ranky=1)
    else:
        pass

    ## drop the rank/form labels, which differ between terms
    params = xr.Dataset()
    for name, x in terms.items():
        params[name] = x.reset_coords(drop=True)

    return params


## the RO's terms, as lists of (fit variable, entries) pairs, for the
## perturbation experiments (fix_terms). The simulation reads the linear
## operator "Lac" (ranky/rankx: 1 = T, 2 = h; ranky is the equation), the
## nonlinear terms of the T and h equations ("NROT_Lac", "NROH_Lac"), and the
## noise's seasonal standard deviation and covariance ("xi_stdac", "xi_covac").
## The T*h and h^2 terms of F1 are zero in these fits (not in FIT_KWARGS) but
## are listed so that F1 stays complete if they're fitted.
RO_TERMS = dict(
    ## SST growth rate: R_1 T + R_2 T^2 + R_3 T^3 in the T equation
    R=[
        ("Lac", dict(ranky=1, rankx=1)),
        ("NROT_Lac", dict(nro_form="T2")),
        ("NROT_Lac", dict(nro_form="T3")),
    ],
    ## thermocline feedback: h-dependent terms of the T equation
    F1=[
        ("Lac", dict(ranky=1, rankx=2)),
        ("NROT_Lac", dict(nro_form="TH")),
        ("NROT_Lac", dict(nro_form="H2")),
    ],
    ## recharge by T (Sverdrup transport): T-dependent terms of the h equation
    F2=[("Lac", dict(ranky=2, rankx=1)), ("NROH_Lac", dict(nro_form="T2"))],
    ## thermocline damping: h term of the h equation
    eps=[("Lac", dict(ranky=2, rankx=2))],
    ## stochastic forcing of both equations
    noise=[("xi_stdac", dict()), ("xi_covac", dict())],
)


def fix_terms(fits, terms, ref_year):
    """
    Copy of the fits with some RO terms fixed to their values in a reference
    window (the other terms still change over time). Simulating with these
    parameters shows what happens without the changes in those terms.

    Args:
        - fits (xr.Dataset): fitted parameters with a "year" dimension (from
          fit_over_time)
        - terms (list of tuple): (fit variable, entries) pairs, e.g. from
          RO_TERMS; entries is a dict of coordinate labels (empty for all)
        - ref_year (int): window whose values the terms are fixed to

    Returns:
        - fixed (xr.Dataset): same as fits, with the terms fixed
    """

    ## copy, so the original fits are unchanged
    fixed = fits.copy(deep=True)

    ## fix each term in turn (so several terms can share a fit variable)
    for name, entries in terms:
        x = fixed[name]

        ## True at the term's entries, False elsewhere
        is_term = xr.zeros_like(x, dtype=bool)
        is_term.loc[entries] = True

        ## the reference window's values (broadcast over windows)
        x_ref = x.sel(year=ref_year, drop=True)

        ## replace the term's entries, keeping the original order of dims
        fixed[name] = xr.where(is_term, x_ref, x).transpose(*x.dims)

    return fixed


def restrict_terms_to_months(terms, cycle, months):
    """
    RO terms (as in RO_TERMS) restricted to some calendar months, for fix_terms:
    each term's entries also select those months on the fits' "cycle"
    coordinate, so the other months keep changing over time.

    Args:
        - terms (list of tuple): (fit variable, entries) pairs, e.g.
          RO_TERMS["R"]
        - cycle (xr.DataArray): the fits' "cycle" coordinate, one value per
          calendar month (January first), e.g. fits["cycle"]
        - months (list of int): calendar months to keep (1-12)

    Returns:
        - terms_months (list of tuple): the same pairs, with "cycle" added to
          each entries dict
    """

    ## the cycle labels of the chosen months (month m is the (m-1)-th label)
    cycle_labels = []
    for month in months:
        cycle_labels.append(cycle.values[month - 1])

    ## copy each term's entries and add the months
    terms_months = []
    for name, entries in terms:
        entries_months = dict(entries, cycle=cycle_labels)
        terms_months.append((name, entries_months))

    return terms_months


def get_effect_by_copy(sims_ctrl, sims, T_scale, t_var="T_3"):
    """
    Effect of an experiment (control minus experiment) on the warm, cold and
    total contributions to the variance of DJF T and on its skewness, copy by
    copy. The two runs share their noise (same seed), so each copy's effect is
    a paired difference. Copies that diverged in either run are NaN (as in
    get_effects, which leaves them out).

    Args:
        - sims_ctrl (xr.Dataset): the control's simulations, dims (year, time,
          member)
        - sims (xr.Dataset): the experiment's simulations, same dims
        - T_scale (float): standard deviation of T (K)
        - t_var (str): name of the T variable

    Returns:
        - diff (xr.Dataset): EFFECT_STATS (K^2, and skewness), dims (member,
          year); NaN for diverged copies
    """

    ## each run's contributions (K^2) and skewness, dims (member, year)
    stats = []
    for x in [sims_ctrl, sims]:
        contrib = get_contributions(x, T_scale, t_var=t_var)
        contrib["skew"] = get_djf_skew(x, T_scale, t_var=t_var)
        stats.append(contrib[EFFECT_STATS])

    ## copy-by-copy difference, without copies diverged in either run
    diverged = get_diverged(sims_ctrl, t_var=t_var) | get_diverged(sims, t_var=t_var)
    diff = (stats[0] - stats[1]).where(~diverged)

    return diff


def get_effect_and_se(sims_ctrl, sims, T_scale, t_var="T_3"):
    """
    Effect of an experiment (control minus experiment), mean over the copies
    that diverged in neither run, with its standard error (get_effect_by_copy).

    Args:
        - sims_ctrl (xr.Dataset): the control's simulations, dims (year, time,
          member)
        - sims (xr.Dataset): the experiment's simulations, same dims
        - T_scale (float): standard deviation of T (K)
        - t_var (str): name of the T variable

    Returns:
        - effect (xr.Dataset): EFFECT_STATS (K^2, and skewness), mean over
          copies, dims (year,)
        - se (xr.Dataset): their standard errors (std over copies / sqrt of
          the number of copies kept), dims (year,)
    """

    ## the paired effect of each copy (NaN where diverged)
    diff = get_effect_by_copy(sims_ctrl, sims, T_scale, t_var=t_var)

    ## mean and standard error over the copies kept
    n_kept = diff["total"].notnull().sum("member")
    effect = diff.mean("member")
    se = diff.std("member") / np.sqrt(n_kept)

    return effect, se


def get_amplitudes(sims, T_scale, t_var="T_3"):
    """
    Amplitude of warm and cold events in each window: the tails of the
    distribution of monthly T in DJF (pooling all simulation copies and times).

    Args:
        - sims (xr.Dataset): simulated RO variables (non-dimensional), dims
          (year, time, member) (from simulate_over_time)
        - T_scale (float): standard deviation of T_3 (K) (from load_ro_data)
        - t_var (str): name of the T variable in sims

    Returns:
        - amp (xr.Dataset): "warm" (95th percentile), "cold" (minus the 5th
          percentile), and "mean" (their average), in K, dims (year,)
    """

    ## monthly T in K, Dec-Jan-Feb only
    T = T_scale * sims[t_var]
    T_djf = T.sel(time=T.time.dt.month.isin([12, 1, 2]))

    ## 5th and 95th percentiles, pooling members and times
    q = T_djf.quantile([0.05, 0.95], dim=["time", "member"])

    ## amplitudes of warm and cold events (both positive)
    amp = xr.Dataset()
    amp["warm"] = q.sel(quantile=0.95, drop=True)
    amp["cold"] = -q.sel(quantile=0.05, drop=True)

    ## average amplitude
    amp["mean"] = 0.5 * (amp["warm"] + amp["cold"])

    return amp


def get_contributions(sims, T_scale, t_var="T_3"):
    """
    Contributions of warm and cold DJF anomalies to the variance of T in each
    window (src.stats.get_variance_contributions), for CESM2 data or RO
    simulations. Unlike get_amplitudes, this doesn't depend on how T was
    centered, since each window's own median is the reference.

    Args:
        - sims (xr.Dataset): RO variables (non-dimensional), dims (year, time,
          member) (from simulate_over_time or load_ro_data)
        - T_scale (float): standard deviation of T_3 (K) (from load_ro_data)
        - t_var (str): name of the T variable in sims

    Returns:
        - contrib (xr.Dataset): "total", "warm" and "cold" (K^2), dims
          (member, year)
    """

    ## DJF means in K (full seasons only)
    T_djf = T_scale * src.data.get_djf(sims[t_var])

    ## warm and cold contributions about each window's median
    contrib = src.stats.get_variance_contributions(T_djf)

    return contrib


## a simulated copy whose non-dimensional T (in units of its standard deviation)
## leaves this range, or isn't finite, has diverged (its T^3 term no longer
## damps); its statistics are dropped before averaging over copies
DIVERGED_T = 10


def get_diverged(sims, t_var="T_3", threshold=DIVERGED_T):
    """
    Which simulated copies diverged in each window: T non-finite, or beyond
    threshold (non-dimensional) at some time. A diverged copy can still give
    finite statistics (e.g. contributions of 5-11 K^2, against at most ~2 for
    the others), so it must be dropped explicitly before averaging.

    Args:
        - sims (xr.Dataset): RO variables (non-dimensional), or CESM2 data,
          dims (year, time, member) in any order
        - t_var (str): name of the T variable
        - threshold (float): largest |T| allowed (in units of T's std)

    Returns:
        - diverged (xr.DataArray): True for diverged copies, dims (member,
          year)
    """

    ## T non-finite, or too large, at any time in the window
    T = sims[t_var]
    diverged = (~np.isfinite(T) | (abs(T) > threshold)).any("time")

    return diverged


def mean_over_copies(x, diverged):
    """
    Mean over members (or simulated copies), leaving out the diverged ones.

    Args:
        - x (xr.DataArray or xr.Dataset): values with a "member" dim
        - diverged (xr.DataArray): True for copies to leave out (from
          get_diverged), dims (member,) or (member, year)

    Returns:
        - x_mean (xr.DataArray or xr.Dataset): mean over the other copies
    """

    ## mask the diverged copies, then average the rest (NaNs are skipped)
    x_mean = x.where(~diverged).mean("member")

    return x_mean


## the statistics of an experiment's effect (get_effects): warm, cold and total
## contributions to the variance of DJF T (K^2), and the skewness of DJF T
EFFECT_STATS = ["warm", "cold", "total", "skew"]


def get_djf_skew(x, T_scale, t_var="T_3"):
    """
    Skewness of DJF T for each member (or simulated copy) in each window, from
    its 39 full DJF seasons. The moment estimator (scipy.stats.skew) is biased
    toward zero at this sample size, by about 15% (docs/reports/ro_robustness.md).

    Args:
        - x (xr.Dataset): CESM2 data or RO simulations with t_var, dims
          (member, year, time) in any order
        - T_scale (float): standard deviation of T (K)
        - t_var (str): name of the T variable

    Returns:
        - skew (xr.DataArray): skewness, dims (member, year)
    """

    ## DJF means in K, dims (member, year, time)
    T_djf = T_scale * src.data.get_djf(x[t_var])

    ## their skewness over time
    skew = xr.apply_ufunc(
        scipy.stats.skew, T_djf, input_core_dims=[["time"]], kwargs={"axis": -1}
    )

    return skew


def get_effects(case_dir, sims_ctrl, T_scale, experiments):
    """
    Effects of a case's experiments (each fixes part of the RO at its first
    window's value, simulate_case.py) on the warm, cold and total contributions
    to the variance of DJF T and on its skewness, over time.

    Args:
        - case_dir (str): the case's folder, with sims_<experiment>.nc
        - sims_ctrl (xr.Dataset): the control's simulations
        - T_scale (float): standard deviation of T_3 (K)
        - experiments (list of str): experiment names

    Returns:
        - effects (dict of xr.Dataset): by experiment, EFFECT_STATS (K^2, and
          skewness), control minus experiment, mean over the copies that
          diverged in neither, dims (year,); and "ctrl": the control's change
          since the first window (mean over the copies that didn't diverge)
    """

    ## the control's contributions, skewness and diverged copies, dims
    ## (member, year)
    contrib_ctrl = get_contributions(sims_ctrl, T_scale)
    contrib_ctrl["skew"] = get_djf_skew(sims_ctrl, T_scale)
    diverged_ctrl = get_diverged(sims_ctrl)

    ## each experiment: control minus experiment, mean over the copies that
    ## diverged in neither
    effects = {}
    for name in experiments:
        ## the experiment's contributions and skewness
        sims = xr.open_dataset(f"{case_dir}/sims_{name}.nc")
        contrib = get_contributions(sims, T_scale)
        contrib["skew"] = get_djf_skew(sims, T_scale)

        ## the difference, averaged without copies diverged in either run
        diverged = diverged_ctrl | get_diverged(sims)
        effect = mean_over_copies(contrib_ctrl - contrib, diverged)
        effects[name] = effect[EFFECT_STATS]

        ## report any diverged copies
        n_diverged = int(diverged.sum())
        if n_diverged > 0:
            print(f"  {name}: left out {n_diverged} diverged (copy, window) pairs")
        else:
            pass

    ## the control's change since the first window, for comparison with the
    ## sum of the effects
    ctrl = mean_over_copies(contrib_ctrl, diverged_ctrl)
    ctrl = ctrl[EFFECT_STATS]
    effects["ctrl"] = ctrl - ctrl.isel(year=0)

    return effects


def effects_to_dataset(effects):
    """
    Stack effects (from get_effects) into one dataset, e.g. to cache them.

    Args:
        - effects (dict of xr.Dataset): by experiment (and "ctrl"), EFFECT_STATS
          with dims (year,)

    Returns:
        - ds (xr.Dataset): "effect_<stat>" for each of EFFECT_STATS, dims
          (experiment, year)
    """

    ## one variable per statistic, the experiments along a new dimension
    names = list(effects)
    ds = xr.Dataset()
    for stat in EFFECT_STATS:
        rows = []
        for name in names:
            rows.append(effects[name][stat])

        ## labeled by experiment name
        stacked = xr.concat(rows, dim="experiment")
        ds[f"effect_{stat}"] = stacked.assign_coords(experiment=names)

    return ds


def effects_from_dataset(ds):
    """
    The inverse of effects_to_dataset.

    Args:
        - ds (xr.Dataset): "effect_<stat>" variables, dims (experiment, year)

    Returns:
        - effects (dict of xr.Dataset): by experiment, EFFECT_STATS, dims
          (year,)
    """

    ## one dataset per experiment
    effects = {}
    for name in ds["experiment"].values:
        effect = xr.Dataset()
        for stat in EFFECT_STATS:
            effect[stat] = ds[f"effect_{stat}"].sel(experiment=name)

        ## without the leftover scalar experiment coordinate
        effects[str(name)] = effect.drop_vars("experiment")

    return effects


def simulate_over_time(model, fits, X0, sim_kwargs=SIM_KWARGS):
    """
    Simulate the RO with each window's fitted parameters.

    Args:
        - model (ro_tools.xro.XRO): model used for the fits
        - fits (xr.Dataset): fitted parameters with a "year" dimension (from
          fit_over_time)
        - X0 (xr.Dataset): initial condition (one value of each RO variable)
        - sim_kwargs (dict): passed to model.simulate

    Returns:
        - sims (xr.Dataset): simulated RO variables, dims (year, time, member),
          where "member" counts the simulation copies
    """

    ## simulate each window (the same seed for each)
    sims = []
    for year in fits.year:
        sims.append(model.simulate(fit_ds=fits.sel(year=year), X0_ds=X0, **sim_kwargs))

    ## stack the windows along "year"
    sims = xr.concat(sims, dim=fits.year)

    return sims


## surface heat fluxes for the feedback alpha: net, shortwave, latent, longwave
FLUX_TYPES = ["nhf", "fsns", "lhflx", "flns"]

## the shortwave fluxes among src.data.load_Q's (net, clear-sky, cloud effect),
## which penetrate below the surface
SW_FLUX_TYPES = ["fsns", "fsnsc", "swcre"]

## powers of T in the SST growth rate R(T) T = R_1 T + R_2 T^2 + R_3 T^3, in the
## same order as RO_TERMS["R"]
R_PARAMS = ["T1", "T2", "T3"]


def get_mld(kind="constant", H_mean=50, ref_year=1870):
    """
    Mixed-layer depth H that converts the surface heat fluxes to warming rates
    (load_ro_flux_data): constant, or following CESM2's ensemble-mean Niño 3
    mixed layer (src.data.load_mld). The varying forms are scaled so their mean
    over the ref_year window is H_mean, so they differ from the constant only
    in their shape, not in their overall depth (CESM2's own mean, ~37 m in
    1850-1889, would scale every alpha up by about a third).

    Args:
        - kind (str): "constant": H_mean everywhere; "seasonal": the ref_year
          window's seasonal cycle, repeated every year; "time": the forced
          series itself, which also shoals under warming
        - H_mean (float): mean depth (m), over the ref_year window
        - ref_year (int): the window (year label of the windows,
          src.utils.get_windowed) whose seasonal cycle and mean are used

    Returns:
        - H (float or xr.DataArray): depth (m); a float for "constant", else
          dims (time,) on the fluxes' time axis
    """

    if kind == "constant":
        ## no data needed
        H = H_mean

    else:
        ## ensemble-mean Niño 3 mixed-layer depth (m), dims (time,)
        H_forced = src.data.load_mld(region="3")

        ## the reference window, cut as the fits' windows are, dims (time,)
        H_windowed = src.utils.get_windowed(
            H_forced, window_size=WINDOW_SIZE, stride=STRIDE
        )
        H_ref = H_windowed.sel(year=ref_year)

        ## its mean seasonal cycle, dims (month,)
        H_clim = H_ref.groupby("time.month").mean()

        ## scale factor so the reference window averages H_mean
        scale = H_mean / float(H_clim.mean())

        if kind == "seasonal":
            ## the reference cycle, repeated every year of the record
            H = H_clim.sel(month=H_forced["time"].dt.month).drop_vars("month")

            ## keep only the time coordinate: the reference window's scalar
            ## "year" would clash when the fluxes are cut into windows
            H = H.drop_vars([c for c in H.coords if c != "time"])
            H = scale * H

        elif kind == "time":
            ## the forced series (seasonal cycle and its trend)
            H = scale * H_forced

        else:
            raise ValueError(f"kind must be constant, seasonal or time, not {kind!r}")

    return H


def get_sw_absorbed_fraction(H):
    """
    Fraction of the surface shortwave flux absorbed above depth H, for clear
    tropical water (two-band profile of Paulson and Simpson 1977, Jerlov type
    I; constants in src.constants). The rest passes below the mixed layer and
    doesn't warm it. About 0.95 at 50 m, 0.87 at 28 m.

    Args:
        - H (float or xr.DataArray): mixed-layer depth (m)

    Returns:
        - f_abs (float or xr.DataArray): fraction absorbed (0-1), same shape
          as H
    """

    ## fraction still present at depth H (both bands)
    f_below = src.constants.SW_PEN_FRAC * np.exp(-H / src.constants.SW_PEN_DEPTH_1) + (
        1 - src.constants.SW_PEN_FRAC
    ) * np.exp(-H / src.constants.SW_PEN_DEPTH_2)

    ## the rest is absorbed in the layer
    f_abs = 1 - f_below

    return f_abs


def load_ro_flux_data(
    T_scale, flux_types=FLUX_TYPES, H=50, remove_median=True, sw_penetration=False
):
    """
    Windowed, non-dimensional surface heat fluxes over Niño 3, prepared the same
    way as T in load_ro_data, for estimating the heat flux feedback alpha.

    Each flux is converted to the warming rate it gives a mixed layer of depth H
    (K/yr; positive into the ocean), divided by T_scale (so it has the units of
    the RO's dT/dt), cut into windows, and has each window's median (or mean)
    removed for each calendar month.

    Args:
        - T_scale (float): standard deviation of T_3 (K) (from load_ro_data)
        - flux_types (list of str): fluxes to load (see src.data.load_Q)
        - H (float or xr.DataArray): mixed-layer depth (m), constant or dims
          (time,) (see get_mld)
        - remove_median (bool): remove each window's median (True) or mean
          (False) for each calendar month, as in load_ro_data
        - sw_penetration (bool): if True, only the fraction of the shortwave
          absorbed above H (get_sw_absorbed_fraction) warms the layer: the
          shortwave fluxes are scaled by it, and the net flux loses the
          shortwave that passes below. If False, all of it is absorbed

    Returns:
        - Q (xr.Dataset): one variable per flux type (yr^-1, non-dimensional),
          dims (member, year, time)
    """

    ## non-dimensional warming rate from each flux, dims (member, time)
    Q = xr.Dataset()
    for flux_type in flux_types:
        Q[flux_type] = src.data.load_Q(H=H, varname=flux_type, region="3") / T_scale

    ## shortwave penetration: the fraction absorbed in the layer depends only on
    ## H (the same in every member), so it scales the anomalies directly
    if sw_penetration:
        f_abs = get_sw_absorbed_fraction(H)

        ## the net shortwave's warming rate, for the net flux's correction
        Q_sw = src.data.load_Q(H=H, varname="fsns", region="3") / T_scale

        for flux_type in flux_types:
            if flux_type in SW_FLUX_TYPES:
                ## shortwave fluxes: only the absorbed fraction
                Q[flux_type] = f_abs * Q[flux_type]
            elif flux_type == "nhf":
                ## net flux: minus the shortwave that passes below the layer
                Q[flux_type] = Q[flux_type] - (1 - f_abs) * Q_sw
            else:
                ## longwave, latent and sensible heat act at the surface
                pass
    else:
        pass

    ## cut into windows, dims (member, year, time); keep full windows
    Q = src.utils.get_windowed(Q, window_size=WINDOW_SIZE, stride=STRIDE)
    Q = Q.sel(year=slice(None, LAST_YEAR))

    ## each window's median or mean for each calendar month (over members, times)
    if remove_median:
        center = Q.groupby("time.month").median(["time", "member"])
    else:
        center = Q.groupby("time.month").mean(["time", "member"])

    ## remove it
    Q = Q.groupby("time.month") - center

    return Q


def get_mode_tendency(scores, year, T_scale, model, kind="sst", H=50):
    """
    One window of a field's EOF scores (or any series along time), prepared as
    the RO's T and fluxes are for the fit, so that fit_tendencies gives each
    mode's T-equation coefficients, and the field's map (reconstruct_field with
    the coefficients in place of the scores) is the fit of the local tendency:
    divided by T_scale; cut to the window; each calendar month's mean over
    members and times removed (as load_ro_data and load_ro_flux_data with
    remove_median=False: the mean, unlike the median, is the same whether taken
    of each mode or of the field); then the time difference for SST (as XRO
    takes it of T), or the warming rate as it is for a flux (get_flux_tendency).
    Every step is linear, so the map at a point is the same as preparing and
    fitting that point's series.

    Args:
        - scores (xr.DataArray): dims (member, time, ...) (e.g. mode), monthly,
          ensemble mean removed; for kind="sst" in K, for kind="flux" in W m^-2
          positive into the ocean (e.g. load_eofs's "nhf")
        - year (int): window center (as get_windowed's "year")
        - T_scale (float): standard deviation of T_3 (K) (from load_ro_data)
        - model (ro_tools.xro.XRO): model (from get_model), for the difference
        - kind (str): "sst" (the tendency is the time difference) or "flux"
          (the warming rate of a mixed layer of depth H)
        - H (float): mixed-layer depth (m), for kind="flux"

    Returns:
        - tendency (xr.DataArray): non-dimensional (yr^-1), dims (member, time,
          ...), time labelled as get_windowed labels it (from January 1850)

    Raises:
        - ValueError: for a window that runs past the end of the record, or an
          unknown kind
    """

    ## non-dimensional: K -> T's units, or W m^-2 -> K/yr -> T's units per year
    if kind == "sst":
        x = scores / T_scale
    elif kind == "flux":
        x = src.data.flux_to_tendency(scores, H=H) / T_scale
    else:
        raise ValueError(f"kind must be 'sst' or 'flux', not {kind!r}")

    ## the window's months, which must all be in the record
    x = src.data.get_window(x, year, window_size=WINDOW_SIZE)
    if x.sizes["time"] != WINDOW_SIZE:
        raise ValueError(f"window {year} runs past the end of the record")
    else:
        pass

    ## relabel time as get_windowed does, so it lines up with load_ro_data
    time = xr.date_range(start="1850-01-01", freq="MS", periods=WINDOW_SIZE)
    x = x.assign_coords(time=time)

    ## each calendar month's mean over members and times, removed
    center = x.groupby("time.month").mean(["time", "member"])
    x = (x.groupby("time.month") - center).drop_vars("month")

    ## SST: XRO's time difference (per year), along time, separately per member
    if kind == "sst":
        difference = ro_tools.xro.gradient(
            x.values,
            axis=x.get_axis_num("time"),
            is_forward=model.is_forward,
            ncycle=model.ncycle,
        )
        tendency = x.copy(data=difference)

    ## a flux: its warming rate, aligned with the fit's time difference
    else:
        tendency = get_flux_tendency(x, model)

    return tendency


def fit_alpha(T, Q, cycle):
    """
    Heat flux feedback alpha in each window and calendar month: minus the
    coefficients of the cubic fit Q = a_1 T + a_2 T^2 + a_3 T^3 (least squares,
    pooling members and times), so that the flux damps T at the rate
    alpha(T) = alpha_1 + alpha_2 T + alpha_3 T^2. As in the "Compute alpha" cells
    of explore/RO-change-over-time_NL.py (regress_pinv).

    Args:
        - T (xr.DataArray): non-dimensional T, dims (member, year, time) (from
          load_ro_data)
        - Q (xr.DataArray): non-dimensional heat flux, same dims (from
          load_ro_flux_data); it may have further dims (e.g. longitude), each
          point of which is fitted separately on the same T
        - cycle (xr.DataArray): the fits' seasonal-cycle coordinate (one value
          per calendar month), to label the result like the RO's parameters

    Returns:
        - alpha (xr.DataArray): coefficients alpha_1, alpha_2, alpha_3, dims
          (year, cycle, param), with param = R_PARAMS, followed by Q's further
          dims, if any
    """

    ## predictors T, T^2, T^3, dims (member, year, time, param)
    powers = []
    for i in range(1, 4):
        powers.append(T**i)
    X = xr.concat(powers, dim=xr.DataArray(R_PARAMS, dims="param"))

    ## one regression per calendar month
    alpha = []
    for month in range(1, 13):
        is_month = T.time.dt.month == month

        ## pool members and times into one sample dim "s", window first
        X_m = X.sel(time=is_month).stack(s=["time", "member"])
        X_m = X_m.transpose("year", "s", "param")

        ## same for the flux (the samples line up with X_m's)
        Q_m = Q.sel(time=is_month).stack(s=["time", "member"])

        ## Q's further dims (e.g. longitude), if any, go last
        extra_dims = []
        for d in Q_m.dims:
            if d not in ["year", "s"]:
                extra_dims.append(d)
        Q_m = Q_m.transpose("year", "s", *extra_dims)

        ## least-squares coefficients in each window, dims (year, param, ...):
        ## the same pseudo-inverse applied to every point of the further dims
        coef = np.einsum("yps,ys...->yp...", np.linalg.pinv(X_m.values), Q_m.values)

        ## label them; the further dims keep Q's coordinates
        coords = dict(year=T.year.values, param=R_PARAMS)
        for d in extra_dims:
            coords[d] = Q_m[d].values
        coef = xr.DataArray(coef, coords=coords, dims=["year", "param", *extra_dims])

        ## alpha is minus the coefficient (positive alpha damps T)
        alpha.append(-coef)

    ## stack the calendar months along the fits' seasonal-cycle coordinate
    alpha = xr.concat(alpha, dim=cycle).transpose("year", "cycle", "param", ...)

    return alpha


def get_alpha_at(alpha, data, n_sigma, t_var="T_3"):
    """
    A cubic feedback (from fit_alpha) for an anomaly of a given size, in each
    window and calendar month: alpha(T) = alpha_1 + alpha_2 T + alpha_3 T^2, with
    T set to n_sigma standard deviations of T for that calendar month, as in
    get_R_at.

    Args:
        - alpha (xr.DataArray): coefficients, dims (year, cycle, param), with
          param = R_PARAMS (from fit_alpha); cycle in calendar-month order
        - data (xr.Dataset): the data alpha was fitted to, dims (member, year,
          time) (from load_ro_data)
        - n_sigma (float): anomaly size, in standard deviations (e.g. 1.5 for
          warm, -1.5 for cold, 0 for the linear feedback alpha_1)
        - t_var (str): name of the T variable in data

    Returns:
        - alpha_T (xr.DataArray): feedback (units of alpha), dims (year, cycle)
    """

    ## standard deviation of T for each calendar month and window, then the
    ## average over windows (so the anomaly size is the same in every window)
    sigma_T = data[t_var].groupby("time.month").std(["time", "member"]).mean("year")

    ## match alpha's coordinate for the seasonal cycle
    sigma_T = sigma_T.rename({"month": "cycle"}).assign_coords(cycle=alpha["cycle"])

    ## anomaly size for each calendar month
    T = n_sigma * sigma_T

    ## feedback on an anomaly of size T
    alpha_T = (
        alpha.sel(param="T1") + alpha.sel(param="T2") * T + alpha.sel(param="T3") * T**2
    )

    return alpha_T.drop_vars("param", errors="ignore")


def fit_alpha_by_member(T, Q, cycle):
    """
    fit_alpha for each ensemble member on its own (40 years per window and
    calendar month, instead of 100 members x 40 years). The spread over members
    shows how much one 40-year record could differ from the ensemble fit.

    Args:
        - T (xr.DataArray): non-dimensional T, dims (member, year, time)
        - Q (xr.DataArray): non-dimensional heat flux (or any response), same dims
        - cycle (xr.DataArray): the fits' seasonal-cycle coordinate (see fit_alpha)

    Returns:
        - alpha (xr.DataArray): coefficients, dims (member, year, cycle, param)
    """

    ## one fit per member; a length-1 member dim keeps fit_alpha's stacking
    alpha = []
    for member in T.member.values:
        T_m = T.sel(member=[member])
        Q_m = Q.sel(member=[member])
        alpha.append(fit_alpha(T_m, Q_m, cycle=cycle))

    ## stack the members
    alpha = xr.concat(alpha, dim=T.member)

    return alpha


def fit_alpha_bootstrap(T, Q, cycle, n_boot=200, seed=0):
    """
    Bootstrap over ensemble members of fit_alpha: draw as many members as there
    are, with replacement (the same draw for T and Q), and refit, n_boot times.
    The spread over samples is the sampling uncertainty of the ensemble fit.
    Members are independent, so they are the units resampled; the months of a
    member stay together. The centering of T and Q (from the whole ensemble) is
    not redone for each sample.

    Args:
        - T (xr.DataArray): non-dimensional T, dims (member, year, time)
        - Q (xr.DataArray): non-dimensional heat flux (or any response), same dims
        - cycle (xr.DataArray): the fits' seasonal-cycle coordinate (see fit_alpha)
        - n_boot (int): number of bootstrap samples
        - seed (int): seed of the random draws, for reproducibility

    Returns:
        - alpha (xr.DataArray): coefficients, dims (sample, year, cycle, param)
    """

    ## random number generator and ensemble size
    rng = np.random.default_rng(seed)
    n_member = T.sizes["member"]

    ## one fit per bootstrap sample
    alpha = []
    for _ in range(n_boot):

        ## positions of the drawn members (repeats allowed)
        idx = rng.integers(0, n_member, size=n_member)

        ## drawn members, relabelled 0..n-1 so repeated members stack cleanly
        T_b = T.isel(member=idx).assign_coords(member=np.arange(n_member))
        Q_b = Q.isel(member=idx).assign_coords(member=np.arange(n_member))

        ## refit
        alpha.append(fit_alpha(T_b, Q_b, cycle=cycle))

    ## stack the samples
    alpha = xr.concat(alpha, dim="sample")

    return alpha


def get_harmonics(month, ac_order=3):
    """
    Seasonal-cycle basis functions like the RO's: 1, cos(k w t), sin(k w t) for
    k = 1..ac_order, with t the middle of the calendar month in years
    ((month - 0.5) / 12, the fits' "cycle" coordinate) and w = 2 pi / yr.

    Args:
        - month (xr.DataArray): calendar month (1-12) of each sample
        - ac_order (int): number of harmonics

    Returns:
        - basis (xr.DataArray): month's dims plus "harmonic" (2 ac_order + 1)
    """

    ## phase of the middle of each month
    phase = 2 * np.pi * (month - 0.5) / 12

    ## the mean, then a cosine and a sine for each harmonic
    basis = [xr.ones_like(phase)]
    for k in range(1, ac_order + 1):
        basis.append(np.cos(k * phase))
        basis.append(np.sin(k * phase))
    basis = xr.concat(basis, dim="harmonic")

    return basis


def fit_alpha_harmonic(
    T, Q, cycle, ac_order=3, flat_nonlinear=False, fit_constant=False
):
    """
    Heat flux feedback alpha with the same functional form as the RO's R: the
    linear coefficient's seasonal cycle has ac_order harmonics, and the
    nonlinear coefficients either have the same seasonal cycle or none
    (flat_nonlinear, matching get_fit_kwargs(flat_nonlinear=True)). One least-
    squares fit per window, pooling members, times and all calendar months:
        Q = -[alpha_1(t) T + alpha_2(t) T^2 + alpha_3(t) T^3] [+ c]
    with fit_constant, c is a constant without a seasonal cycle, fitted with
    the other coefficients and then dropped. It matters because T has zero
    mean but T^2 doesn't: without c, the mean of Q loads onto alpha_2.
    Then alpha(T) = alpha_1 + alpha_2 T + alpha_3 T^2 damps T, as in fit_alpha,
    and R_o = R + alpha has the same form as R.

    Args:
        - T (xr.DataArray): non-dimensional T, dims (member, year, time) (from
          load_ro_data)
        - Q (xr.DataArray): non-dimensional heat flux, same dims (from
          load_ro_flux_data)
        - cycle (xr.DataArray): the fits' seasonal-cycle coordinate (one value
          per calendar month), where alpha is evaluated
        - ac_order (int): number of harmonics (as in get_model)
        - flat_nonlinear (bool): no seasonal cycle on alpha_2 and alpha_3
        - fit_constant (bool): also fit a constant c, the same in every month
          (not returned)

    Returns:
        - alpha (xr.DataArray): coefficients alpha_1, alpha_2, alpha_3, dims
          (year, cycle, param), with param = R_PARAMS
    """

    ## seasonal basis for each sample, and evaluated at each month of the cycle
    basis = get_harmonics(T.time.dt.month, ac_order=ac_order)
    basis_cycle = get_harmonics(xr.DataArray(np.arange(1, 13), dims="cycle"), ac_order)
    basis_cycle = basis_cycle.assign_coords(cycle=cycle.values)

    ## predictors: T^i times each basis function, or (flat) times 1 only
    X = []
    labels = []
    for i, param in enumerate(R_PARAMS, start=1):

        ## how many basis functions this power of T gets
        if flat_nonlinear and (i > 1):
            n_basis = 1
        else:
            n_basis = 2 * ac_order + 1

        ## one predictor per basis function, labeled (param, basis index)
        for j in range(n_basis):
            X.append(T**i * basis.isel(harmonic=j))
            labels.append((param, j))

    ## the constant: a predictor equal to 1 at every sample, labeled "const"
    ## so that the loop over R_PARAMS below leaves it out of alpha
    if fit_constant:
        X.append(xr.ones_like(T))
        labels.append(("const", 0))
    else:
        pass
    X = xr.concat(X, dim="predictor")

    ## pool members and times into one sample dim "s", window first
    X = X.stack(s=["time", "member"]).transpose("year", "s", "predictor")
    Q_s = Q.stack(s=["time", "member"]).transpose("year", "s")

    ## least-squares coefficients in each window, dims (year, predictor)
    coef = np.einsum("yps,ys->yp", np.linalg.pinv(X.values), Q_s.values)

    ## each alpha coefficient's seasonal cycle: its basis coefficients times
    ## the basis at each month (minus, since positive alpha damps T)
    alpha = []
    for param in R_PARAMS:

        ## start from zero in every window and month
        alpha_p = xr.zeros_like(basis_cycle.isel(harmonic=0), dtype=float)
        alpha_p = alpha_p.expand_dims(year=T.year.values).copy()

        ## add this coefficient's basis functions
        for k, (param_k, j) in enumerate(labels):
            if param_k == param:
                c = xr.DataArray(coef[:, k], coords=dict(year=T.year.values))
                alpha_p = alpha_p - c * basis_cycle.isel(harmonic=j, drop=True)
            else:
                pass
        alpha.append(alpha_p)

    ## stack along "param", in the same layout as fit_alpha
    alpha = xr.concat(alpha, dim=xr.DataArray(R_PARAMS, dims="param"))
    alpha = alpha.transpose("year", "cycle", "param")

    return alpha


## the T equation's coefficients a heat flux contributes to: the powers of T in
## R (R_PARAMS) and h (the flux's part of F_1)
FLUX_PARAMS = R_PARAMS + ["h"]


## each coefficient's (fit variable, entries), as in RO_TERMS
PARAM_TERMS = dict(
    T0=("const_Lac", dict(ranky=1)),
    T1=("Lac", dict(ranky=1, rankx=1)),
    T2=("NROT_Lac", dict(nro_form="T2")),
    T3=("NROT_Lac", dict(nro_form="T3")),
    h=("Lac", dict(ranky=1, rankx=2)),
)


def get_flux_tendency(Q, model):
    """
    A flux's warming rate aligned with the fit's time difference: as it is for
    centered differences, and averaged to the half step, (Q_t + Q_t+1) / 2, for
    forward ones (the last month, like XRO's backward difference there, with
    the month before).

    Args:
        - Q (xr.DataArray): warming rate, dims (member, year, time) (from
          load_ro_flux_data)
        - model (ro_tools.xro.XRO): the model (from get_model)

    Returns:
        - Q_fit (xr.DataArray): the same dims
    """

    ## forward differences: the mean of each month and the next
    if model.is_forward:
        Q_next = (Q + Q.shift(time=-1)) / 2

        ## the last month has no next one: the mean with the month before
        Q_before = (Q + Q.shift(time=1)) / 2
        Q_fit = Q_next.combine_first(Q_before)

    ## centered differences: as it is
    else:
        Q_fit = Q

    return Q_fit


def fit_flux_feedback(data, Q, model, fit_kwargs=FIT_KWARGS, t_var="T_3"):
    """
    The part of the RO's T equation due to a heat flux: XRO's fit of the flux's
    warming rate Q in place of dT/dt, with the same predictors, seasonal
    harmonics, masks and lagged covariances as the RO (fit_matrix's tendency).
    The fit is linear in the tendency, so the fits of Q and of dT/dt - Q add up
    to the RO's T equation exactly; R_o = R + alpha is then the rest. (The T^3
    bound isn't applied here: alpha's terms may have either sign.) Only the T
    equation's coefficients are the flux's; the h equation is the RO's own.

    Args:
        - data (xr.Dataset): RO variables, dims (member, year, time), as from
          load_ro_data
        - Q (xr.DataArray): the flux's warming rate, dims (member, year, time)
          (from load_ro_flux_data)
        - model (ro_tools.xro.XRO): model (from get_model)
        - fit_kwargs (dict): the RO's fit settings (passed to model.fit_matrix)
        - t_var (str): name of T in data

    Returns:
        - flux_fits (xr.Dataset): the coefficients ("Lac", "NROT_Lac", and
          "const_Lac" if fitted), with a "year" dimension
    """

    ## the tendencies: Q for T (aligned with the time difference); h's own time
    ## difference for h (a zero tendency would leave XRO's solve empty), so the
    ## h equation is the RO's and isn't used
    tendency = xr.Dataset()
    for name in data.data_vars:
        if name == t_var:
            tendency[name] = get_flux_tendency(Q, model).transpose(*data[name].dims)
        else:
            difference = ro_tools.xro.gradient(
                data[name].values,
                axis=data[name].get_axis_num("time"),
                is_forward=model.is_forward,
                ncycle=model.ncycle,
            )
            tendency[name] = data[name].copy(data=difference)

    ## the coefficients the fit returns
    names = ["Lac", "NROT_Lac"]
    if fit_kwargs.get("fit_constant", False):
        names.append("const_Lac")
    else:
        pass

    ## fit each window
    flux_fits = []
    for year in data.year:
        with warnings.catch_warnings(action="ignore"):
            fit = model.fit_matrix(
                data.sel(year=year), tendency=tendency.sel(year=year), **fit_kwargs
            )
        flux_fits.append(fit[names])

    ## stack the windows along "year"
    flux_fits = xr.concat(flux_fits, dim=data.year)

    return flux_fits


def get_alpha(flux_fits, params=FLUX_PARAMS):
    """
    The heat flux feedback alpha from a flux's fit (fit_flux_feedback): minus
    its coefficients, so that a positive alpha damps T (as in fit_alpha).

    Args:
        - flux_fits (xr.Dataset): from fit_flux_feedback
        - params (list of str): coefficients, keys of PARAM_TERMS

    Returns:
        - alpha (xr.DataArray): dims (year, cycle, param)
    """

    ## each coefficient's entry, with the sign of a damping
    coefs = []
    for param in params:
        name, entries = PARAM_TERMS[param]
        coefs.append(-flux_fits[name].sel(entries, drop=True))

    ## stack along "param"
    alpha = xr.concat(coefs, dim=xr.DataArray(params, dims="param"))
    alpha = alpha.transpose("year", "cycle", "param")

    return alpha


## the coefficients fit_tendencies returns: the constant (T^0 term) first,
## then FLUX_PARAMS
TENDENCY_PARAMS = ["T0"] + FLUX_PARAMS


## the RO's nonlinear forms, in fit_matrix's order (its NRO_forms)
NRO_FORMS = ["T2", "TH", "T3", "T2H", "H2"]


def fit_tendencies(data, tendencies, model, fit_kwargs=FIT_KWARGS, t_var="T_3"):
    """
    The T equation's coefficients for many tendency series at once: for each
    series, what fit_flux_feedback gives (XRO's fit with the series in place of
    dT/dt), but with one solve per window. XRO's fit (L C = G, with lagged
    covariances) handles many response rows: C depends only on the predictors,
    so every series shares it. The predictors are the T equation's, assembled as
    fit_matrix does: T and h, the nonlinear forms kept by maskNT, and the
    constant (if fitted), in that order, so that ac_mask_idx's indices mean the
    same here. Used for maps (one series per EOF mode or grid point).

    Args:
        - data (xr.Dataset): RO variables t_var and "h_hat", dims (member, year,
          time), as from load_ro_data; no NaNs
        - tendencies (xr.DataArray): the series, dims ("series", member, year,
          time) in any order, on data's coordinates; no NaNs
        - model (ro_tools.xro.XRO): model (from get_model)
        - fit_kwargs (dict): the RO's fit settings (as for model.fit_matrix);
          only maskNT, ac_mask_idx and fit_constant are supported here
        - t_var (str): name of T in data

    Returns:
        - coefs (xr.DataArray): each series' coefficients, as fitted (a flux's
          alpha is minus these, as in get_alpha), dims (series, year, cycle,
          param), param = TENDENCY_PARAMS (T0, the constant; T1, T2, T3, h); a
          nonlinear term not in maskNT, or the constant if not fitted, is 0

    Raises:
        - ValueError: if data or tendencies have NaNs (XRO drops samples by the
          first rows only, which would misalign the other series)
        - NotImplementedError: for settings this doesn't reproduce (maskb,
          maskc, bound_idx)
    """

    ## settings fit_matrix has but this doesn't reproduce
    for key in ["maskb", "maskc", "bound_idx"]:
        if fit_kwargs.get(key) is None:
            pass
        else:
            raise NotImplementedError(f"fit_tendencies doesn't support {key}")

    ## XRO removes NaN samples using the first rows only: require none
    if bool(data[[t_var, "h_hat"]].to_dataarray().isnull().any()):
        raise ValueError("data has NaNs")
    elif bool(tendencies.isnull().any()):
        raise ValueError("tendencies have NaNs")
    else:
        pass

    ## the nonlinear forms in the T equation (maskNT), in fit_matrix's order
    mask_NT = fit_kwargs.get("maskNT")
    if mask_NT is None:
        mask_NT = []
    else:
        pass

    ## keep the kept forms in NRO_FORMS's order (fit_matrix's column order)
    forms = []
    for form in NRO_FORMS:
        if form in mask_NT:
            forms.append(form)
        else:
            pass

    ## the predictor columns (ac_mask_idx) whose T-equation coefficient is flat
    ac_mask_idx = fit_kwargs.get("ac_mask_idx")
    flat_cols = []
    if ac_mask_idx is None:
        pass
    else:
        ## row 0 is the T equation; the other rows are h's
        for row, col in ac_mask_idx:
            if row == 0:
                flat_cols.append(col)
            else:
                pass

    ## XRO's fit takes None for "every coefficient has a seasonal cycle"
    if len(flat_cols) == 0:
        flat_cols = None
    else:
        flat_cols = np.array(flat_cols)

    ## the series in order, to label the result
    series = tendencies["series"]

    ## one solve per window
    coefs = []
    for year in data.year.values:

        ## T and h with member last, then flattened as fit_matrix does (members
        ## one after another in time, Fortran order), dims (2, sample)
        X = data.sel(year=year)[[t_var, "h_hat"]].to_dataarray("var")
        X = X.transpose("var", "time", "member").values
        XN = X.reshape(X.shape[0], -1, order="F")

        ## the series, flattened the same way, dims (series, sample)
        Y = tendencies.sel(year=year).transpose("series", "time", "member").values
        YN = Y.reshape(Y.shape[0], -1, order="F")

        ## the nonlinear forms, as in fit_matrix (T^2, T h, T^3, T^2 h, h^2)
        T = XN[0]
        h = XN[1]
        form_values = dict(T2=T**2, TH=T * h, T3=T**3, T2H=T**2 * h, H2=h**2)

        ## predictors: T, h, the kept forms, then the constant (if fitted)
        rows = [XN[0], XN[1]]
        for form in forms:
            rows.append(form_values[form])

        ## the constant: a row of ones, last
        if fit_kwargs.get("fit_constant", False):
            rows.append(np.ones_like(T))
        else:
            pass

        ## dims (predictor, sample)
        predictors = np.stack(rows, axis=0)

        ## XRO's fit, every series a response row, dims of Lac (ranky, rankx,
        ## cycle); positions on rankx: 0 = T, 1 = h, 2... = the forms
        with warnings.catch_warnings(action="ignore"):
            fit = model.fit(predictors, YN, ac_mask_idx=flat_cols)
        Lac = fit["Lac"].transpose("ranky", "rankx", "cycle")

        ## each coefficient (a form not fitted is 0), dims (series, cycle)
        coef_year = dict(T1=Lac.isel(rankx=0), h=Lac.isel(rankx=1))
        for param in ["T2", "T3"]:
            if param in forms:
                coef_year[param] = Lac.isel(rankx=2 + forms.index(param))
            else:
                coef_year[param] = 0 * Lac.isel(rankx=0)

        ## the constant (T^0 term): the last predictor, after the forms
        if fit_kwargs.get("fit_constant", False):
            coef_year["T0"] = Lac.isel(rankx=2 + len(forms))
        else:
            coef_year["T0"] = 0 * Lac.isel(rankx=0)

        ## stack along "param" in TENDENCY_PARAMS's order
        stacked = []
        for param in TENDENCY_PARAMS:
            stacked.append(coef_year[param].drop_vars("rankx", errors="ignore"))

        ## the window's coefficients, labelled by param
        param_dim = xr.DataArray(TENDENCY_PARAMS, dims="param")
        coefs.append(xr.concat(stacked, dim=param_dim))

    ## stack the windows, and label the series
    coefs = xr.concat(coefs, dim=data.year)
    coefs = coefs.rename(ranky="series").assign_coords(series=series.values)
    coefs = coefs.transpose("series", "year", "cycle", "param")

    return coefs


def load_case(case):
    """
    A saved RO case's data, T scale, model and fit settings, as simulate_case.py
    made them (from SAVE_FP/ro_sensitivity/<case>).

    Args:
        - case (str): the case's name (e.g. "ac1")

    Returns:
        - data (xr.Dataset): VARNAMES, dims (member, year, time)
        - T_scale (float): standard deviation of T_3 (K)
        - model (ro_tools.xro.XRO): the model
        - fit_kwargs (dict): the fit settings
    """

    ## the case's folder and settings
    case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{case}"
    with open(f"{case_dir}/config.json") as f:
        config = json.load(f)

    ## its RO data, with T's scale as an attribute
    data = xr.open_dataset(f"{case_dir}/data.nc")[VARNAMES].load()
    T_scale = data.attrs["T_scale"]

    ## the model and fit settings, as in simulate_case.py
    model = get_model(
        taus=config["taus"],
        ac_order=config["ac_order"],
        is_forward=config["is_forward"],
    )
    fit_kwargs = get_fit_kwargs(
        fit_constant=config["fit_constant"],
        flat_constant=config["flat_constant"],
        flat_nonlinear=config["flat_nonlinear"],
        no_T3=config.get("no_T3", False),
    )

    return data, T_scale, model, fit_kwargs


def get_month_mean(x, months):
    """
    Mean over some calendar months of a fitted seasonal cycle.

    Args:
        - x (xr.Dataset or xr.DataArray): dims include "cycle" (12 values,
          January first)
        - months (list of int): calendar months (1-12)

    Returns:
        - mean (xr.Dataset or xr.DataArray): the same without "cycle"
    """

    ## positions on "cycle" (January is position 0)
    positions = []
    for month in months:
        positions.append(month - 1)

    ## mean over those months
    mean = x.isel(cycle=positions).mean("cycle")

    return mean


def get_R_coefs(fits):
    """
    Coefficients of the SST growth rate, R_1, R_2, R_3 (R(T) = R_1 + R_2 T +
    R_3 T^2), in one array.

    Args:
        - fits (xr.Dataset): fitted parameters (from fit_over_time)

    Returns:
        - R (xr.DataArray): dims (year, cycle, param), with param = R_PARAMS
    """

    ## each coefficient's entry in the fits
    coefs = []
    for name, entries in RO_TERMS["R"]:
        coefs.append(fits[name].sel(entries, drop=True))

    ## stack along "param"
    R = xr.concat(coefs, dim=xr.DataArray(R_PARAMS, dims="param"))
    R = R.transpose("year", "cycle", "param")

    return R


def remove_change_in_R(fits, part, ref_year):
    """
    Copy of the fits in which one part of the SST growth rate R stays at its
    value in a reference window, while the rest of R (and all other terms)
    still change over time: R is replaced by R - (part - part(ref_year)).

    For example, with R = R_o - alpha, part = -alpha fixes the heat flux
    feedback and part = R_o fixes the ocean part.

    Args:
        - fits (xr.Dataset): fitted parameters with a "year" dimension (from
          fit_over_time)
        - part (xr.DataArray): the part's contribution to R_1, R_2, R_3 (and
          optionally F_1, param "h"), dims (year, cycle, param) (like
          get_R_coefs, get_alpha)
        - ref_year (int): window whose value the part is fixed to

    Returns:
        - fixed (xr.Dataset): same as fits, with R changed
    """

    ## change in the part since the reference window
    change = part - part.sel(year=ref_year)

    ## copy, so the original fits are unchanged
    fixed = fits.copy(deep=True)

    ## subtract the change from each coefficient in the part
    for param in part.param.values:
        name, entries = PARAM_TERMS[param]
        x = fixed[name]

        ## True at the coefficient's entry, False elsewhere
        is_term = xr.zeros_like(x, dtype=bool)
        is_term.loc[entries] = True

        ## subtract the change there, keeping the original order of dims
        x_new = x - change.sel(param=param, drop=True)
        fixed[name] = xr.where(is_term, x_new, x).transpose(*x.dims)

    return fixed


def restrict_part_to_months(part, months, ref_year):
    """
    A part of R (as for remove_change_in_R) whose change since a reference
    window is kept in some calendar months only: outside them, every window
    gets the reference window's values. Passed to remove_change_in_R, it
    removes the part's change in those months and leaves the other months as
    fitted.

    Args:
        - part (xr.DataArray): the part's coefficients, dims (year, cycle,
          param), with one cycle value per calendar month (January first)
        - months (list of int): calendar months whose change is kept (1-12)
        - ref_year (int): the reference window

    Returns:
        - part_months (xr.DataArray): same dims as part
    """

    ## True in the chosen months (cycle position m - 1 is calendar month m)
    month = xr.DataArray(np.arange(1, part.sizes["cycle"] + 1), dims="cycle")
    in_months = month.isin(months)

    ## the part where in the months, its reference values elsewhere
    part_ref = part.sel(year=ref_year, drop=True)
    part_months = xr.where(in_months, part, part_ref).transpose(*part.dims)

    return part_months


## the periods of the split experiments (#14, #18): name -> reference window
## (whose parameters the experiments keep), end window (where effects are
## read), and the suffix of the experiments' folders and output files
PERIODS = dict(
    late=dict(ref_year=2010, end_year=2080, suffix=""),
    early=dict(ref_year=1870, end_year=2010, suffix="_early"),
)


def get_period(argv):
    """
    The period of a split-experiment script, from its optional second
    command-line argument ("late", the default, or "early").

    Args:
        - argv (list of str): the command line (sys.argv)

    Returns:
        - period (dict): ref_year (int), end_year (int), suffix (str), and
          name (str), from PERIODS
    """

    ## the second argument if given, else the default
    if len(argv) > 2:
        name = argv[2]
    else:
        name = "late"

    ## its settings, with its name
    period = dict(PERIODS[name], name=name)

    return period


## the case the split-experiment scripts use unless one is named
DEFAULT_SPLIT_CASE = "ac1"


def get_split_case(argv):
    """
    The fit case of a split-experiment script, from its optional third
    command-line argument (after the step and the period), and the suffix its
    outputs get: none for the default case (ac1), so its names are unchanged,
    else "_<case>".

    Args:
        - argv (list of str): the command line (sys.argv)

    Returns:
        - case (str): the case's tag (a key of src.ro_cases.CASES)
        - case_suffix (str): "" for the default case, else "_<case>"
    """

    ## the third argument if given, else the default
    if len(argv) > 3:
        case = argv[3]
    else:
        case = DEFAULT_SPLIT_CASE

    ## no suffix for the default case
    if case == DEFAULT_SPLIT_CASE:
        case_suffix = ""
    else:
        case_suffix = f"_{case}"

    return case, case_suffix
