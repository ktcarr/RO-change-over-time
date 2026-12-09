"""
The RO settings compared in the sensitivity tests (see README.md). Each case is
a dict of the settings that differ between cases; simulate_case.py turns them
into arguments of the src/ro.py functions. Only settings live here, no code.

Settings:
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
