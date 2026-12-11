"""
Known-answer tests for src/ro.py (shared steps of the RO figures).
"""

import numpy as np
import xarray as xr

## the RO model class that get_model should return
import ro_tools.xro

import src.ro


def make_fits_and_data():
    """
    Synthetic fits and data for testing get_R_at and get_eps.

    T is +a(month) in member 0 and -a(month) in member 1, so its standard
    deviation for each calendar month (pooling members and times) is a(month).
    The fitted coefficients are constants: R_1 = -0.5, R_2 = 0.2, R_3 = -0.1, and
    the h-equation's h coefficient is -0.3.

    Returns:
        - fits (xr.Dataset): "Lac" and "NROT_Lac", dims (year, cycle, ...)
        - data (xr.Dataset): "T_3", dims (member, year, time)
        - a (np.ndarray): standard deviation of T for each calendar month
    """

    ## standard deviation for each calendar month: 1, 1.1, ..., 2.1
    a = 1 + 0.1 * np.arange(12)

    ## two years of monthly times, two windows, two members
    time = xr.date_range("1850-01-01", periods=24, freq="MS")

    ## T = +a in member 0 and -a in member 1, the same in both windows
    sign = xr.DataArray([1.0, -1.0], dims="member")
    T = sign * xr.DataArray(np.tile(a, 2), coords=dict(time=time))
    data = xr.Dataset(dict(T_3=T.expand_dims(year=[1870, 1880])))

    ## coordinates of the fits: windows, seasonal cycle, and matrix indices
    coords = dict(year=[1870, 1880], cycle=np.arange(12) / 12)
    ones = xr.DataArray(np.ones((2, 12)), coords=coords)

    ## linear operator: R_1 = -0.5 (T on T), -0.3 (h on h)
    Lac = xr.concat(
        [
            xr.concat([-0.5 * ones, 0 * ones], dim="rankx"),
            xr.concat([0 * ones, -0.3 * ones], dim="rankx"),
        ],
        dim="ranky",
    )

    ## nonlinear T terms: R_2 = 0.2 (T^2), R_3 = -0.1 (T^3)
    NROT_Lac = xr.concat([0.2 * ones, -0.1 * ones], dim="nro_form")
    NROT_Lac = NROT_Lac.assign_coords(nro_form=["T2", "T3"])

    ## gather
    fits = xr.Dataset(dict(Lac=Lac, NROT_Lac=NROT_Lac))

    return fits, data, a


def test_get_R_at():
    """
    R(T) = R_1 + R_2 T + R_3 T^2 at T = n_sigma * a(month).
    """

    ## synthetic fits and data
    fits, data, a = make_fits_and_data()

    ## growth rate of a 1.5-sigma anomaly
    R = src.ro.get_R_at(fits, data, n_sigma=1.5)

    ## expected: the same in both windows
    T = 1.5 * a
    expected = -0.5 + 0.2 * T - 0.1 * T**2

    ## check dims and values in each window
    assert set(R.dims) == {"year", "cycle"}
    np.testing.assert_allclose(R.sel(year=1870).values, expected)
    np.testing.assert_allclose(R.sel(year=1880).values, expected)

    ## at T = 0, R is the linear coefficient
    np.testing.assert_allclose(src.ro.get_R_at(fits, data, n_sigma=0).values, -0.5)


def test_get_eps():
    """
    epsilon is minus the h-equation's h coefficient.
    """

    ## synthetic fits
    fits, _, _ = make_fits_and_data()

    ## h coefficient is -0.3
    np.testing.assert_allclose(src.ro.get_eps(fits).values, 0.3)


def make_labeled_fits():
    """
    Synthetic fits whose values change over time, with the coordinate labels of
    real fits (ranky/rankx = 1, 2; nro_form = "T2", "TH", ...).

    Returns:
        - fits (xr.Dataset): "Lac", "NROT_Lac", "xi_stdac", dims (year, ...)
    """

    ## three windows; each value grows by 1 per window
    year = xr.DataArray([1870, 1880, 1890], dims="year")
    trend = xr.DataArray([0.0, 1.0, 2.0], coords=dict(year=year))

    ## linear operator: distinct starting value for each entry
    ranks = dict(ranky=[1, 2], rankx=[1, 2], cycle=np.arange(3))
    Lac0 = xr.DataArray(np.arange(12.0).reshape(2, 2, 3), coords=ranks)

    ## nonlinear terms and noise
    forms = dict(nro_form=["T2", "TH", "T3"], cycle=np.arange(3))
    NROT0 = xr.DataArray(np.ones((3, 3)), coords=forms)
    xi0 = xr.DataArray(np.ones((2, 3)), coords=dict(ranky=[1, 2], cycle=np.arange(3)))

    ## gather, with "year" first as in real fits
    fits = xr.Dataset(
        dict(
            Lac=(Lac0 + trend).transpose("year", ...),
            NROT_Lac=(NROT0 + trend).transpose("year", ...),
            xi_stdac=(xi0 + trend).transpose("year", ...),
        )
    )

    return fits


def test_fix_terms():
    """
    Fixed terms keep their 1870 values; all other entries are unchanged.
    """

    ## synthetic fits; fix R (Lac T-on-T entry, T^2 and T^3 terms)
    fits = make_labeled_fits()
    fixed = src.ro.fix_terms(fits, src.ro.RO_TERMS["R"], ref_year=1870)

    ## fixed entries: equal to their 1870 values in every window
    R_1 = fixed["Lac"].sel(ranky=1, rankx=1)
    np.testing.assert_allclose(R_1.values, R_1.sel(year=1870).values * np.ones((3, 1)))

    ## T^2 and T^3 terms start at 1
    NRO = fixed["NROT_Lac"].sel(nro_form=["T2", "T3"])
    np.testing.assert_allclose(NRO.values, 1.0)

    ## other entries unchanged: the T*h term and the other Lac entries
    xr.testing.assert_equal(
        fixed["NROT_Lac"].sel(nro_form="TH"), fits["NROT_Lac"].sel(nro_form="TH")
    )
    xr.testing.assert_equal(fixed["Lac"].sel(ranky=2), fits["Lac"].sel(ranky=2))
    xr.testing.assert_equal(fixed["xi_stdac"], fits["xi_stdac"])

    ## dims keep their order, and the input isn't modified
    assert fixed["Lac"].dims == fits["Lac"].dims
    assert fits["Lac"].sel(ranky=1, rankx=1, year=1890).values[0] == 2.0


def test_fix_terms_all_entries():
    """
    An empty selection (e.g. the noise) fixes every entry of the variable.
    """

    ## synthetic fits; fix the noise
    fits = make_labeled_fits()
    fixed = src.ro.fix_terms(fits, [("xi_stdac", dict())], ref_year=1880)

    ## every window has the 1880 values
    np.testing.assert_allclose(fixed["xi_stdac"].values, 2.0)


def test_get_amplitudes():
    """
    DJF tails of a known distribution: T uniform on -1..1 in DJF (other months
    far outside, so including them would change the answer).
    """

    ## two years of monthly times, one window
    time = xr.date_range("1850-01-01", periods=24, freq="MS")
    is_djf = time.month.isin([12, 1, 2])

    ## 6 DJF months x 101 members: values -1, -0.98, ..., 1 in each month
    T = np.where(is_djf[:, None], np.linspace(-1, 1, 101)[None, :], 10.0)
    sims = xr.Dataset(dict(T_3=(("time", "member"), T)), coords=dict(time=time))
    sims = sims.expand_dims(year=[1870])

    ## amplitudes in K, with T_scale = 2
    amp = src.ro.get_amplitudes(sims, T_scale=2.0)

    ## 95th percentile of uniform(-1, 1) is 0.9; times T_scale
    np.testing.assert_allclose(amp["warm"].values, 1.8)
    np.testing.assert_allclose(amp["cold"].values, 1.8)
    np.testing.assert_allclose(amp["mean"].values, 1.8)


def test_fit_alpha():
    """
    Recovers known cubic coefficients, which differ by calendar month and
    window, from noise-free fluxes.
    """

    ## random T in two windows: 10 members x 4 years of monthly times
    rng = np.random.default_rng(0)
    time = xr.date_range("1850-01-01", periods=48, freq="MS")

    ## dims (member, year, time)
    coords = dict(member=np.arange(10), year=[1870, 1880], time=time)
    T = xr.DataArray(rng.normal(size=(10, 2, 48)), coords=coords)

    ## true coefficients: alpha_1 = month / 12, alpha_2 = 0.1, alpha_3 = -0.05,
    ## plus 1 in the second window
    month = T.time.dt.month
    shift = xr.DataArray([0.0, 1.0], coords=dict(year=[1870, 1880]))
    a1 = month / 12 + shift

    ## constant quadratic and cubic coefficients
    a2 = 0.1
    a3 = -0.05

    ## flux that damps T at rate alpha(T): Q = -(alpha_1 T + alpha_2 T^2 + alpha_3 T^3)
    Q = -(a1 * T + a2 * T**2 + a3 * T**3)

    ## fit; label the months with a seasonal-cycle coordinate
    cycle = xr.DataArray(np.arange(12) / 12, dims="cycle")
    alpha = src.ro.fit_alpha(T, Q, cycle)

    ## check dims and coefficients
    assert alpha.dims == ("year", "cycle", "param")

    ## alpha_1 = month / 12 (+1 in the second window); alpha_2, alpha_3 constant
    expected_a1 = np.arange(1, 13) / 12 + np.array([[0.0], [1.0]])
    np.testing.assert_allclose(alpha.sel(param="T1").values, expected_a1)

    ## quadratic and cubic coefficients
    np.testing.assert_allclose(alpha.sel(param="T2").values, 0.1)
    np.testing.assert_allclose(alpha.sel(param="T3").values, -0.05, atol=1e-12)


def test_get_R_coefs():
    """
    R_1, R_2, R_3 come from the T-on-T entry of Lac and the T^2, T^3 terms.
    """

    ## synthetic fits
    fits = make_labeled_fits()
    R = src.ro.get_R_coefs(fits)

    ## check dims and values
    assert R.dims == ("year", "cycle", "param")
    xr.testing.assert_equal(
        R.sel(param="T1", drop=True), fits["Lac"].sel(ranky=1, rankx=1, drop=True)
    )
    xr.testing.assert_equal(
        R.sel(param="T3", drop=True),
        fits["NROT_Lac"].sel(nro_form="T3", drop=True),
    )


def test_remove_change_in_R():
    """
    Fixing all of R matches fix_terms; fixing a part that doesn't change
    leaves the fits unchanged.
    """

    ## synthetic fits and their R coefficients
    fits = make_labeled_fits()
    R = src.ro.get_R_coefs(fits)

    ## part = all of R: the same as fixing R's terms
    fixed = src.ro.remove_change_in_R(fits, R, ref_year=1870)
    expected = src.ro.fix_terms(fits, src.ro.RO_TERMS["R"], ref_year=1870)
    for name in ["Lac", "NROT_Lac", "xi_stdac"]:
        xr.testing.assert_allclose(fixed[name], expected[name])

    ## part that is the same in every window: nothing changes
    fixed = src.ro.remove_change_in_R(fits, xr.ones_like(R), ref_year=1870)
    xr.testing.assert_identical(fixed, fits)


def test_get_model_settings():
    """
    get_model returns ro_tools' XRO with the paper's settings: 12 steps per year,
    3 harmonics, centered differences and lag 1 for each harmonic's covariance.
    """

    ## build the model used by all RO figures
    model = src.ro.get_model()

    ## it's the ro_tools model, not the old src/XRO.py copy
    assert isinstance(model, ro_tools.xro.XRO)

    ## settings: monthly cycle, 3 harmonics, centered differences
    assert model.ncycle == 12
    assert model.ac_order == 3
    assert not model.is_forward

    ## XRO's default lag for centered differences: 1 for each of the 4 terms
    assert list(model.taus) == [1, 1, 1, 1]


def test_fit_alpha_harmonic():
    """
    Recovers known coefficients from noise-free fluxes: a linear coefficient
    with an annual and a semi-annual cycle (exactly representable by the
    harmonics), and either flat or seasonal nonlinear coefficients.
    """

    ## random T in two windows: 10 members x 4 years of monthly times
    rng = np.random.default_rng(0)
    time = xr.date_range("1850-01-01", periods=48, freq="MS")

    ## dims (member, year, time)
    coords = dict(member=np.arange(10), year=[1870, 1880], time=time)
    T = xr.DataArray(rng.normal(size=(10, 2, 48)), coords=coords)

    ## the fits' seasonal-cycle coordinate, the middle of each month
    cycle = xr.DataArray((np.arange(12) + 0.5) / 12, dims="cycle")

    ## annual and semi-annual cycles at each sample and at each month of the cycle
    phase = 2 * np.pi * (T.time.dt.month - 0.5) / 12
    phase_cycle = 2 * np.pi * cycle.values

    ## true linear coefficient, +1 in the second window
    shift = xr.DataArray([0.0, 1.0], coords=dict(year=[1870, 1880]))
    a1 = 1 + 0.5 * np.cos(phase) + 0.2 * np.sin(2 * phase) + shift

    ## its value at each month of the cycle, in each window
    expected_a1 = 1 + 0.5 * np.cos(phase_cycle) + 0.2 * np.sin(2 * phase_cycle)
    expected_a1 = expected_a1 + np.array([[0.0], [1.0]])

    ## flat nonlinear coefficients: recovered by both forms
    Q = -(a1 * T + 0.1 * T**2 - 0.05 * T**3)
    for flat_nonlinear in [True, False]:
        alpha = src.ro.fit_alpha_harmonic(T, Q, cycle, flat_nonlinear=flat_nonlinear)

        ## dims, then each coefficient
        assert alpha.dims == ("year", "cycle", "param")
        np.testing.assert_allclose(alpha.sel(param="T1").values, expected_a1)

        ## the nonlinear coefficients are the same in every month
        np.testing.assert_allclose(alpha.sel(param="T2").values, 0.1, atol=1e-12)
        np.testing.assert_allclose(alpha.sel(param="T3").values, -0.05, atol=1e-12)

    ## seasonal quadratic coefficient: recovered by the seasonal form
    a2 = 0.1 + 0.05 * np.sin(phase)
    Q = -(a1 * T + a2 * T**2)
    alpha = src.ro.fit_alpha_harmonic(T, Q, cycle, flat_nonlinear=False)

    ## its value at each month of the cycle (the same in both windows)
    expected_a2 = 0.1 + 0.05 * np.sin(phase_cycle)
    np.testing.assert_allclose(
        alpha.sel(param="T2").values, np.tile(expected_a2, (2, 1)), atol=1e-12
    )


def test_fit_alpha_harmonic_constant():
    """
    With fit_constant, recovers known coefficients from noise-free fluxes that
    have a constant offset; without it, the offset biases alpha_2 (T^2 has a
    nonzero mean, so it absorbs the mean of the flux).
    """

    ## random T in one window: 10 members x 4 years of monthly times
    rng = np.random.default_rng(1)
    time = xr.date_range("1850-01-01", periods=48, freq="MS")

    ## dims (member, year, time)
    coords = dict(member=np.arange(10), year=[1870], time=time)
    T = xr.DataArray(rng.normal(size=(10, 1, 48)), coords=coords)

    ## the fits' seasonal-cycle coordinate, the middle of each month
    cycle = xr.DataArray((np.arange(12) + 0.5) / 12, dims="cycle")

    ## flat coefficients and a constant offset of 0.3 in the flux
    Q = -(1.0 * T + 0.1 * T**2 - 0.05 * T**3) + 0.3

    ## with the constant: every coefficient recovered, in every month
    alpha = src.ro.fit_alpha_harmonic(T, Q, cycle, ac_order=1, fit_constant=True)

    ## each coefficient, the same in every month and window
    np.testing.assert_allclose(alpha.sel(param="T1").values, 1.0, atol=1e-12)
    np.testing.assert_allclose(alpha.sel(param="T2").values, 0.1, atol=1e-12)
    np.testing.assert_allclose(alpha.sel(param="T3").values, -0.05, atol=1e-12)

    ## the constant is not returned as a coefficient
    assert list(alpha.param.values) == list(src.ro.R_PARAMS)

    ## without it, T^2 takes up the offset: for normal T its regression on T^2
    ## is 0.3 E[T^2] / E[T^4] = 0.1, so alpha_2 (minus the coefficient on T^2)
    ## falls by about 0.1 (-0.13 with this sample)
    alpha = src.ro.fit_alpha_harmonic(T, Q, cycle, ac_order=1, fit_constant=False)
    bias = alpha.sel(param="T2").mean() - 0.1
    assert float(bias) < -0.05


def make_windowed_record(n_members=3, n_years=20, seed=0):
    """
    Synthetic windowed RO data: a damped, nonlinear T and h with noise, in two
    windows of several members, dims (member, year, time) as from load_ro_data.

    Args:
        - n_members (int): number of members
        - n_years (int): length of each window (years)
        - seed (int): seed of the random numbers

    Returns:
        - data (xr.Dataset): "T_3" and "h_hat"
    """

    ## generator
    rng = np.random.default_rng(seed)
    n_months = 12 * n_years

    ## the series of each member and window
    T = np.zeros((n_members, 2, n_months))
    h = np.zeros((n_members, 2, n_months))

    ## monthly forward steps of a damped oscillator with T^2 and T^3 terms
    dt = 1 / 12
    for i in range(n_months - 1):
        tendency_T = -1.5 * T[..., i] + h[..., i] + 0.3 * T[..., i] ** 2
        tendency_T = tendency_T - 0.5 * T[..., i] ** 3
        T[..., i + 1] = (
            T[..., i] + dt * tendency_T + 0.3 * rng.normal(size=(n_members, 2))
        )

        ## h, recharged by T
        tendency_h = -1.0 * T[..., i] - 0.5 * h[..., i]
        h[..., i + 1] = (
            h[..., i] + dt * tendency_h + 0.2 * rng.normal(size=(n_members, 2))
        )

    ## with coordinates
    time = xr.date_range("0001-01", periods=n_months, freq="MS", use_cftime=True)
    coords = dict(year=[1870, 1880], time=time)

    ## as a Dataset
    dims = ["member", "year", "time"]
    data = xr.Dataset(dict(T_3=(dims, T), h_hat=(dims, h)), coords=coords)

    return data


def test_fit_flux_feedback_adds_up():
    """
    A "flux" whose warming rate is dT/dt itself is the whole T equation: alpha
    is minus R_1, R_2, R_3 and F_1 of the RO's fit, in every window and month.
    """

    ## synthetic data and the RO's settings
    data = make_windowed_record()
    model = src.ro.get_model(taus=2, ac_order=2)
    fit_kwargs = src.ro.get_fit_kwargs(fit_constant=True, flat_constant=True)

    ## the RO fit
    fits = src.ro.fit_over_time(data, model, fit_kwargs)

    ## dT/dt as XRO computes it (centered differences, per year)
    dTdt = data["T_3"].copy(
        data=ro_tools.xro.gradient(data["T_3"].values, axis=-1, is_forward=False)
    )

    ## the flux part of the T equation, and alpha from it
    flux_fits = src.ro.fit_flux_feedback(data, dTdt, model, fit_kwargs)
    alpha = src.ro.get_alpha(flux_fits)

    ## minus the RO's coefficients
    R = src.ro.get_R_coefs(fits)
    np.testing.assert_allclose(alpha.sel(param=src.ro.R_PARAMS).values, -R.values)

    ## the flux's part of F_1
    F1 = src.ro.get_params(fits)["F1"].transpose("year", "cycle")
    np.testing.assert_allclose(alpha.sel(param="h").values, -F1.values)


def test_fit_tendencies_matches_fit_flux_feedback():
    """
    fit_tendencies (one solve per window for all series) gives each series'
    coefficients as a loop of fit_flux_feedback calls does, to roundoff, with
    the ac1 settings (centered differences, lag 2, 1 harmonic, constant with no
    seasonal cycle) and with flat nonlinear terms (other ac_mask_idx columns),
    for every coefficient including the constant (T0).
    Synthetic data (make_windowed_record): series are dT/dt, noise, and a mix.
    """

    ## synthetic data, and the model as in the ac1 case
    data = make_windowed_record()
    model = src.ro.get_model(taus=2, ac_order=1)

    ## three series: dT/dt (per year), noise, and a mix of T, T^2 and noise
    dTdt = data["T_3"].copy(
        data=ro_tools.xro.gradient(data["T_3"].values, axis=-1, is_forward=False)
    )

    ## white noise (seeded), and a mix that has known T and T^2 parts
    rng = np.random.default_rng(1)
    noise = data["T_3"].copy(data=rng.normal(size=data["T_3"].shape))
    mix = 0.5 * data["T_3"] - 0.2 * data["T_3"] ** 2 + noise

    ## the series along a new "series" dim (first)
    tendencies = xr.concat([dTdt, noise, mix], dim="series")

    ## ac1's settings, and the same with flat nonlinear terms
    settings = [
        src.ro.get_fit_kwargs(fit_constant=True, flat_constant=True),
        src.ro.get_fit_kwargs(
            fit_constant=True, flat_constant=True, flat_nonlinear=True
        ),
    ]
    for fit_kwargs in settings:

        ## all series at once
        coefs = src.ro.fit_tendencies(data, tendencies, model, fit_kwargs)

        ## each series on its own (minus get_alpha gives the coefficients),
        ## the constant (T0) included
        for i in range(tendencies.sizes["series"]):
            flux_fits = src.ro.fit_flux_feedback(
                data, tendencies.isel(series=i), model, fit_kwargs
            )
            expected = -src.ro.get_alpha(flux_fits, params=src.ro.TENDENCY_PARAMS)
            np.testing.assert_allclose(
                coefs.isel(series=i).values, expected.values, rtol=1e-10, atol=1e-12
            )


def test_mode_maps_match_gridpoint_fits():
    """
    A map built from EOF modes (get_mode_tendency and fit_tendencies for each
    mode, then reconstruct_field with the coefficients in place of the scores)
    equals preparing and fitting each grid point's own series directly, for SST
    (time difference) and a flux (warming rate), with the ac1 settings. This
    checks that every step is linear in the series, including the monthly mean
    removal and the patterns' coslat weighting. Synthetic: random scores (3
    modes, 3 members, 50 years from 1850) on a 2 x 3 grid, and the RO data of
    make_windowed_record relabelled to the 40-year windows 1870 and 1880.
    """

    ## the RO data on 40-year windows, timed as get_windowed labels them
    data = make_windowed_record(n_years=40)
    window_time = xr.date_range("1850-01-01", freq="MS", periods=480)
    data = data.assign_coords(time=window_time)

    ## the model and fit settings of the ac1 case
    model = src.ro.get_model(taus=2, ac_order=1)
    fit_kwargs = src.ro.get_fit_kwargs(fit_constant=True, flat_constant=True)

    ## random scores, dims (member, time, mode), monthly from January 1850
    rng = np.random.default_rng(2)
    time = xr.date_range("1850-01-01", freq="MS", periods=600)
    scores = xr.DataArray(
        rng.normal(size=(3, 600, 3)),
        coords=dict(time=time),
        dims=["member", "time", "mode"],
    )

    ## random patterns on a small grid, dims (mode, latitude, longitude)
    coords = dict(latitude=[-2.5, 2.5], longitude=[200.0, 210.0, 220.0])
    comp = xr.DataArray(
        rng.normal(size=(3, 2, 3)),
        coords=coords,
        dims=["mode", "latitude", "longitude"],
    )

    ## each grid point's own series (the field), dims (member, time, lat, lon),
    ## with the grid points along one dim "point"
    field = src.data.reconstruct_field(xr.Dataset(dict(x=scores, x_comp=comp)))["x"]
    points = field.stack(point=["latitude", "longitude"])

    ## SST-like (time difference) and flux-like (warming rate) series
    for kind in ["sst", "flux"]:

        ## each window's prepared series, of the modes and of the points
        tend_modes = []
        tend_points = []
        for year in data.year.values:
            tend_modes.append(
                src.ro.get_mode_tendency(scores, year, 1.3, model, kind=kind)
            )
            tend_points.append(
                src.ro.get_mode_tendency(points, year, 1.3, model, kind=kind)
            )

        ## stacked along "year", the modes or points as the "series"
        tend_modes = xr.concat(tend_modes, dim=data.year).rename(mode="series")
        tend_points = xr.concat(tend_points, dim=data.year)
        tend_points = tend_points.reset_index("point").rename(point="series")

        ## the modes' coefficients, made into a map (coefficients x patterns)
        coefs = src.ro.fit_tendencies(data, tend_modes, model, fit_kwargs)
        coefs = coefs.rename(series="mode")

        ## the coefficients in place of the scores: summed over modes x patterns
        maps = xr.Dataset(dict(x=coefs, x_comp=comp))
        maps = src.data.reconstruct_field(maps)["x"]

        ## each point's coefficients, back on the grid
        direct = src.ro.fit_tendencies(data, tend_points, model, fit_kwargs)
        direct = direct.values.reshape((2, 3) + direct.shape[1:])

        ## the same (map dims (year, cycle, param, latitude, longitude))
        expected = np.moveaxis(direct, [0, 1], [3, 4])
        maps = maps.transpose("year", "cycle", "param", "latitude", "longitude")
        np.testing.assert_allclose(maps.values, expected, rtol=1e-9, atol=1e-12)


def test_get_flux_tendency():
    """
    For forward differences, the warming rate is averaged to the half step:
    a ramp t becomes t + 1/2 (and t - 1/2 in the last month); for centered
    ones it's unchanged.
    """

    ## a ramp in time, in one member and window
    time = xr.date_range("0001-01", periods=6, freq="MS", use_cftime=True)
    Q = xr.DataArray(np.arange(6.0), coords=dict(time=time))

    ## forward: the half step
    Q_fwd = src.ro.get_flux_tendency(Q, src.ro.get_model(taus=1, is_forward=True))
    np.testing.assert_allclose(Q_fwd.values, [0.5, 1.5, 2.5, 3.5, 4.5, 4.5])

    ## centered: unchanged
    Q_ctr = src.ro.get_flux_tendency(Q, src.ro.get_model(taus=2))
    np.testing.assert_allclose(Q_ctr.values, Q.values)


def test_fit_window_bound():
    """
    With the T^3 bound, the fitted T^3 coefficient is at most zero in every month,
    and the number of months at the bound is saved with the fit.
    """

    ## synthetic data and the settings, with seasonal nonlinear terms
    data = make_windowed_record(seed=1)
    model = src.ro.get_model(taus=2, ac_order=1)
    fit_kwargs = src.ro.get_fit_kwargs(fit_constant=True, flat_constant=True)

    ## the bounded fit
    fits = src.ro.fit_over_time(data, model, fit_kwargs, nonpositive_T3=True)

    ## within the bound, and the months counted
    R3 = fits["NROT_Lac"].sel(nro_form="T3")
    assert float(R3.max()) <= 1e-8
    assert "T3_bound_months" in fits


def test_fit_no_T3():
    """
    With no_T3 (case ac1_noT3, #19), the fit leaves T^3 out of the T equation:
    its coefficient is exactly zero in every window and month (so the code that
    reads nro_form "T3" still works), and the constant, now the T equation's
    fourth predictor, still has no seasonal cycle. Synthetic record only:
    this doesn't check how well the fit without T^3 matches CESM2.
    """

    ## synthetic data and the settings of ac1 (flat constant), without T^3
    data = make_windowed_record(seed=1)
    model = src.ro.get_model(taus=2, ac_order=1)
    fit_kwargs = src.ro.get_fit_kwargs(
        fit_constant=True, flat_constant=True, no_T3=True
    )

    ## the masks moved with the constant
    assert fit_kwargs["maskNT"] == ["T2"]
    assert fit_kwargs["ac_mask_idx"] == [(0, 3), (1, 3)]

    ## fit each window
    fits = src.ro.fit_over_time(data, model, fit_kwargs)

    ## T^3 coefficient exactly zero, T^2 coefficient fitted (not zero)
    R3 = fits["NROT_Lac"].sel(nro_form="T3")
    R2 = fits["NROT_Lac"].sel(nro_form="T2")

    ## exact zero for T^3 (zero-filled, not fitted); a fitted T^2
    assert float(np.abs(R3).max()) == 0.0
    assert float(np.abs(R2).max()) > 0.0

    ## the constant has no seasonal cycle: the same in every month
    const = fits["const_Lac"]
    np.testing.assert_allclose(const.std("cycle").values, 0.0, atol=1e-10)


def test_get_alpha_at():
    """
    alpha(T) = alpha_1 + alpha_2 T + alpha_3 T^2 at T = n_sigma * a(month), with
    the synthetic T of make_fits_and_data (standard deviation a(month)).
    """

    ## synthetic data; the fits are not needed
    _, data, a = make_fits_and_data()

    ## constant coefficients 0.4, -0.2, 0.1 in both windows, dims (year, cycle, param)
    coords = dict(year=[1870, 1880], cycle=np.arange(12) / 12, param=src.ro.R_PARAMS)
    values = np.broadcast_to([0.4, -0.2, 0.1], (2, 12, 3))
    alpha = xr.DataArray(values, coords=coords)

    ## feedback on a cold (-1.5 sigma) anomaly
    alpha_T = src.ro.get_alpha_at(alpha, data, n_sigma=-1.5)

    ## expected: the same in both windows
    T = -1.5 * a
    expected = 0.4 - 0.2 * T + 0.1 * T**2

    ## check dims and values in each window
    assert set(alpha_T.dims) == {"year", "cycle"}
    np.testing.assert_allclose(alpha_T.sel(year=1870).values, expected)
    np.testing.assert_allclose(alpha_T.sel(year=1880).values, expected)

    ## at T = 0, the feedback is the linear coefficient
    alpha_0 = src.ro.get_alpha_at(alpha, data, n_sigma=0)
    np.testing.assert_allclose(alpha_0.values, 0.4)


def make_cubic_data(noise=0.0, seed=0):
    """
    Synthetic T and Q for testing the member and bootstrap fits of alpha: 5
    members, 2 windows of 10 years, T random, and Q = -(0.4 T - 0.2 T^2 + 0.1 T^3)
    plus optional noise, so with no noise every fit gives alpha = (0.4, -0.2, 0.1).

    Args:
        - noise (float): standard deviation of the noise added to Q
        - seed (int): seed of the random draws

    Returns:
        - T (xr.DataArray): dims (member, year, time)
        - Q (xr.DataArray): same dims
        - cycle (xr.DataArray): calendar months 1-12, dims (cycle,)
    """

    ## random number generator
    rng = np.random.default_rng(seed)

    ## 10 years of monthly times (the fits group by calendar month)
    time = xr.date_range("1850-01-01", periods=120, freq="MS")
    coords = dict(member=np.arange(5), year=[1870, 1880], time=time)

    ## random T, dims (member, year, time)
    T = xr.DataArray(rng.standard_normal((5, 2, 120)), coords=coords)

    ## cubic response with known coefficients, plus noise
    Q = -(0.4 * T - 0.2 * T**2 + 0.1 * T**3)
    Q = Q + noise * rng.standard_normal(Q.shape)

    ## seasonal-cycle coordinate of the fits
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    return T, Q, cycle


def test_fit_alpha_extra_dims():
    """A Q with a further dim is fitted point by point, as if each were alone."""

    ## synthetic data with some noise
    T, Q, cycle = make_cubic_data(noise=0.1)

    ## two "longitudes": Q itself and twice Q
    Q2 = xr.concat([Q, 2 * Q], dim=xr.DataArray([200.0, 210.0], dims="longitude"))

    ## fit both at once, and the first alone
    alpha2 = src.ro.fit_alpha(T, Q2, cycle=cycle)
    alpha = src.ro.fit_alpha(T, Q, cycle=cycle)

    ## dims: the usual ones, then longitude
    assert alpha2.dims == ("year", "cycle", "param", "longitude")
    np.testing.assert_allclose(alpha2["longitude"], [200.0, 210.0])

    ## first longitude matches the fit alone; the second is twice it (linear in Q)
    np.testing.assert_allclose(alpha2.sel(longitude=200.0), alpha, atol=1e-12)
    np.testing.assert_allclose(alpha2.sel(longitude=210.0), 2 * alpha, atol=1e-12)


def test_fit_alpha_by_member_and_bootstrap_recover_exact_cubic():
    """With no noise, every member's fit and every bootstrap fit is exact."""

    ## synthetic data with no noise
    T, Q, cycle = make_cubic_data(noise=0.0)

    ## per-member and bootstrap fits
    alpha_m = src.ro.fit_alpha_by_member(T, Q, cycle=cycle)
    alpha_b = src.ro.fit_alpha_bootstrap(T, Q, cycle=cycle, n_boot=4)

    ## dims: one fit per member or sample
    assert alpha_m.dims == ("member", "year", "cycle", "param")
    assert alpha_b.dims == ("sample", "year", "cycle", "param")
    assert alpha_b.sizes["sample"] == 4

    ## every fit recovers the coefficients
    expected = np.array([0.4, -0.2, 0.1])
    np.testing.assert_allclose(alpha_m.values, np.broadcast_to(expected, alpha_m.shape))
    np.testing.assert_allclose(alpha_b.values, np.broadcast_to(expected, alpha_b.shape))


def test_fit_alpha_by_member_matches_single_member_fit():
    """With noise, each member's fit equals fit_alpha on that member alone."""

    ## synthetic data with noise
    T, Q, cycle = make_cubic_data(noise=0.5)

    ## per-member fits
    alpha_m = src.ro.fit_alpha_by_member(T, Q, cycle=cycle)

    ## member 3 fitted alone
    expected = src.ro.fit_alpha(T.sel(member=[3]), Q.sel(member=[3]), cycle=cycle)
    np.testing.assert_allclose(alpha_m.sel(member=3).values, expected.values)


def test_fit_alpha_bootstrap_is_reproducible_and_varies():
    """
    With noise, the same seed gives the same samples, the samples differ from
    each other, and they scatter around the ensemble fit.
    """

    ## synthetic data with noise
    T, Q, cycle = make_cubic_data(noise=0.5)

    ## two runs with the same seed
    alpha_1 = src.ro.fit_alpha_bootstrap(T, Q, cycle=cycle, n_boot=50, seed=1)
    alpha_2 = src.ro.fit_alpha_bootstrap(T, Q, cycle=cycle, n_boot=50, seed=1)
    np.testing.assert_array_equal(alpha_1.values, alpha_2.values)

    ## the samples are not all the same
    assert (alpha_1.std("sample") > 0).all()

    ## the ensemble fit lies within the samples' range
    alpha = src.ro.fit_alpha(T, Q, cycle=cycle)
    assert (alpha >= alpha_1.min("sample")).all()
    assert (alpha <= alpha_1.max("sample")).all()


def test_restrict_terms_to_months():
    """
    R fixed to 1870 in one calendar month only: that month's R_1, R_2 and R_3
    keep their 1870 values in every window; the other months and the other
    terms still change.
    """

    ## synthetic fits with a 3-point cycle (months 1-3); fix R in month 2 only
    fits = make_labeled_fits()
    terms = src.ro.restrict_terms_to_months(src.ro.RO_TERMS["R"], fits["cycle"], [2])
    fixed = src.ro.fix_terms(fits, terms, ref_year=1870)

    ## month 2 (cycle index 1): R_1, R_2, R_3 equal their 1870 values
    R_1 = fixed["Lac"].sel(ranky=1, rankx=1).isel(cycle=1)
    np.testing.assert_allclose(R_1.values, R_1.sel(year=1870).values)

    ## and its T^2 and T^3 terms keep their 1870 value of 1
    NRO = fixed["NROT_Lac"].sel(nro_form=["T2", "T3"]).isel(cycle=1)
    np.testing.assert_allclose(NRO.values, 1.0)

    ## months 1 and 3: unchanged, so still changing over time
    for i in [0, 2]:
        xr.testing.assert_equal(fixed["Lac"].isel(cycle=i), fits["Lac"].isel(cycle=i))
        xr.testing.assert_equal(
            fixed["NROT_Lac"].isel(cycle=i), fits["NROT_Lac"].isel(cycle=i)
        )

    ## other terms unchanged in month 2 too (T*h term, h equation)
    xr.testing.assert_equal(
        fixed["NROT_Lac"].sel(nro_form="TH"), fits["NROT_Lac"].sel(nro_form="TH")
    )
    xr.testing.assert_equal(fixed["Lac"].sel(ranky=2), fits["Lac"].sel(ranky=2))

    ## the input terms aren't modified (no "cycle" added to RO_TERMS)
    for _, entries in src.ro.RO_TERMS["R"]:
        assert "cycle" not in entries


def test_restrict_part_to_months():
    """
    Removing R's change in one calendar month only (restrict_part_to_months,
    then remove_change_in_R) matches fixing R's terms in that month
    (restrict_terms_to_months, then fix_terms); with all months it matches
    removing the change everywhere.
    """

    ## synthetic fits with a 3-point cycle (months 1-3), and R
    fits = make_labeled_fits()
    R = src.ro.get_R_coefs(fits)

    ## month 2 only, removing the part's change
    part = src.ro.restrict_part_to_months(R, [2], ref_year=1870)
    fixed = src.ro.remove_change_in_R(fits, part, ref_year=1870)

    ## and fixing R's terms in that month
    terms = src.ro.restrict_terms_to_months(src.ro.RO_TERMS["R"], fits["cycle"], [2])
    expected = src.ro.fix_terms(fits, terms, ref_year=1870)

    ## the same parameters
    for name in ["Lac", "NROT_Lac"]:
        xr.testing.assert_allclose(fixed[name], expected[name])

    ## every month (the synthetic cycle has 3): the part's values are unchanged
    part_all = src.ro.restrict_part_to_months(R, [1, 2, 3], ref_year=1870)
    xr.testing.assert_equal(part_all, R)


def test_get_effect_and_se():
    """
    Paired effects: an experiment equal to the control has zero effect and zero
    standard error; one whose T is halved removes 3/4 of each contribution and
    leaves the skewness unchanged; a diverged copy is left out.
    """

    ## 4 years of monthly times, one window, 50 copies of random T
    rng = np.random.default_rng(0)
    time = xr.date_range("1850-01-01", periods=48, freq="MS")
    T = rng.standard_normal((48, 50))

    ## as a control run with one window
    ctrl = xr.Dataset(dict(T_3=(("time", "member"), T)), coords=dict(time=time))
    ctrl = ctrl.expand_dims(year=[1870])

    ## identical experiment: zero effect, zero standard error
    effect, se = src.ro.get_effect_and_se(ctrl, ctrl, T_scale=1.0)

    ## check each statistic
    for name in src.ro.EFFECT_STATS:
        np.testing.assert_allclose(effect[name].values, 0.0, atol=1e-12)
        np.testing.assert_allclose(se[name].values, 0.0, atol=1e-12)

    ## experiment with half the T: contributions fall to 1/4, skewness unchanged
    half = ctrl.copy(deep=True)
    half["T_3"] = 0.5 * ctrl["T_3"]
    effect, se = src.ro.get_effect_and_se(ctrl, half, T_scale=1.0)

    ## the control's mean contributions, of which 3/4 are removed
    contrib = src.ro.get_contributions(ctrl, 1.0).mean("member")
    for name in ["warm", "cold", "total"]:
        np.testing.assert_allclose(effect[name].values, 0.75 * contrib[name].values)
    np.testing.assert_allclose(effect["skew"].values, 0.0, atol=1e-12)

    ## a copy that diverges in the experiment
    blown = ctrl.copy(deep=True)
    blown["T_3"][dict(member=0)] = 100.0
    effect, se = src.ro.get_effect_and_se(ctrl, blown, T_scale=1.0)

    ## the expected effect: the mean over the other copies (the contributions
    ## are about the median over all copies, so theirs move a little too)
    diff = src.ro.get_contributions(ctrl, 1.0) - src.ro.get_contributions(blown, 1.0)
    expected = diff["total"].isel(member=slice(1, None)).mean("member")
    np.testing.assert_allclose(effect["total"].values, expected.values)

    ## copy by copy: the diverged copy is NaN, the others match diff
    by_copy = src.ro.get_effect_by_copy(ctrl, blown, T_scale=1.0)
    assert np.isnan(by_copy["total"].isel(member=0)).all()
    np.testing.assert_allclose(
        by_copy["total"].isel(member=slice(1, None)).values,
        diff["total"].isel(member=slice(1, None)).values,
    )


def test_get_period():
    """
    The split scripts' period: "late" (2010 -> 2080, no suffix) by default,
    "early" (1870 -> 2010, suffix _early) when named.
    """

    ## no period argument: the default
    period = src.ro.get_period(["script.py", "plot"])
    assert (period["ref_year"], period["end_year"], period["suffix"]) == (
        2010,
        2080,
        "",
    )

    ## the early period, named
    period = src.ro.get_period(["script.py", "plot", "early"])
    assert (period["ref_year"], period["end_year"]) == (1870, 2010)
    assert period["suffix"] == "_early" and period["name"] == "early"


def test_get_split_case():
    """
    The split scripts' case: ac1 with no suffix by default (and when named),
    another case with the suffix _<case>.
    """

    ## no case argument: ac1, no suffix
    assert src.ro.get_split_case(["script.py", "plot", "early"]) == ("ac1", "")

    ## ac1 named: still no suffix
    assert src.ro.get_split_case(["script.py", "plot", "early", "ac1"]) == ("ac1", "")

    ## another case: its suffix
    case = src.ro.get_split_case(["script.py", "plot", "early", "ac2"])
    assert case == ("ac2", "_ac2")
