"""
Known-answer tests for src/stats.py.
"""

import warnings

import numpy as np
import pytest
import scipy.stats
import xarray as xr

import src.stats


def test_frac_change():
    """Fractional change relative to the first year, or to a given baseline."""

    ## series that doubles from the first to the last year
    x = xr.DataArray([2.0, 3.0, 4.0], coords=dict(year=[1870, 1875, 1880]))

    ## default baseline is the first year
    np.testing.assert_allclose(src.stats.frac_change(x), [0, 0.5, 1])

    ## explicit baseline
    np.testing.assert_allclose(src.stats.frac_change(x, x0=4.0), [-0.5, -0.25, 0])


def test_get_composite_hov():
    """
    A field equal to 2 * T34 composites to 2 * (the T34 composite); El Niño
    composites peak above zero and La Niña composites below.
    """

    ## random monthly T34 for 3 members, 1850-1909
    rng = np.random.default_rng(0)
    time = xr.date_range("1850-01-01", periods=720, freq="MS", use_cftime=True)
    T34 = xr.DataArray(
        rng.standard_normal((3, 720)), coords=dict(member=[0, 1, 2], time=time)
    )

    ## one EOF mode whose pattern is 1 everywhere once the coslat weights that
    ## reconstruct_fn divides by are applied
    lat = np.arange(-10, 11, 2.0)
    lon = np.arange(140, 281, 10.0)

    ## pattern = the coslat weights, constant in longitude
    coslat = np.sqrt(np.cos(np.deg2rad(lat)))
    comp = xr.DataArray(
        np.tile(coslat[:, None], (1, len(lon)))[None],
        coords=dict(mode=[0], latitude=lat, longitude=lon),
    )

    ## scores of the field "x": 2 * T34
    anom = xr.Dataset({"x": (2 * T34).expand_dims(mode=[0], axis=-1), "x_comp": comp})

    ## composites in two 20-year windows
    kwargs = dict(
        anom=anom, T34=T34, varnames=["x"], years=[1870, 1890], window_size=240
    )
    warm = src.stats.get_composite_hov(is_warm=True, **kwargs)
    cold = src.stats.get_composite_hov(is_warm=False, **kwargs)

    ## dims, and the field is twice the index at every longitude
    assert warm["x"].dims == ("year", "lag", "longitude")
    xr.testing.assert_allclose(warm["x"], 2 * warm["T_34"].broadcast_like(warm["x"]))

    ## at the peak, El Niño composites are positive and La Niña ones negative
    assert (warm["T_34"].sel(lag=0) > 1).all()
    assert (cold["T_34"].sel(lag=0) < -1).all()

    ## an extra series composited as is: -T34 composites to -(the T34 composite)
    warm_idx = src.stats.get_composite_hov(
        is_warm=True, indices=xr.Dataset({"y": -T34}), **kwargs
    )
    xr.testing.assert_allclose(warm_idx["y"], -warm_idx["T_34"].rename("y"))

    ## the reconstructed field doesn't change when extra series are added
    xr.testing.assert_allclose(warm_idx["x"], warm["x"])


def test_clim_at_lags():
    """With lag 0 in December, lag -1 is November and lag 1 is January."""

    ## climatology equal to the month number
    clim = xr.DataArray(np.arange(1, 13.0), coords=dict(month=np.arange(1, 13)))

    ## lags -13 to 13 months
    lags = xr.DataArray(np.arange(-13, 14), dims="lag")
    lags = lags.assign_coords(lag=lags)
    clim_lag = src.stats.clim_at_lags(clim, lags, peak_month=12)

    ## lag -13 is November (two years before Jan(+1)), lag 0 December, lag 13 January
    assert clim_lag.dims == ("lag",)
    np.testing.assert_allclose(
        clim_lag.sel(lag=[-13, -1, 0, 1, 13]), [11, 11, 12, 1, 1]
    )


def make_windowed(values):
    """
    Wrap an array as windowed data (dims member, year, time) with monthly times.

    Args:
        - values (np.ndarray): data, shape (member, year, time)

    Returns:
        - x (xr.DataArray): data with monthly times starting in January 1850
    """

    ## coordinates like those from src.utils.get_windowed
    n_member, n_year, n_time = values.shape
    time = xr.date_range("1850-01-01", periods=n_time, freq="MS")
    coords = dict(member=np.arange(n_member), year=1870 + np.arange(n_year), time=time)

    return xr.DataArray(values, coords=coords, dims=["member", "year", "time"])


def test_regress_by_sign():
    """For y = 2x when x > 0 and y = x/2 when x < 0, the slopes are 2, 1/2."""

    ## random predictor
    rng = np.random.default_rng(0)
    x = make_windowed(rng.standard_normal((2, 3, 480)))

    ## piecewise-linear target
    y = xr.where(x > 0, 2 * x, 0.5 * x)

    ## slopes for each subset
    slopes = src.stats.regress_by_sign(x, y)
    np.testing.assert_allclose(slopes["pos"], 2)
    np.testing.assert_allclose(slopes["neg"], 0.5)

    ## all x together: between the two
    assert ((slopes["all"] > 0.5) & (slopes["all"] < 2)).all()

    ## fitting by month gives the same slopes, for each month
    slopes_month = src.stats.regress_by_sign(x, y, by_month=True)
    assert slopes_month.sizes["month"] == 12
    np.testing.assert_allclose(slopes_month["pos"], 2)


def test_get_lag_growth_rate():
    """An AR(1) process x(t+1) = a x(t) + noise grows at 12 log(a) per year."""

    ## AR(1) with a = 0.9, long enough for a precise estimate
    rng = np.random.default_rng(1)
    a = 0.9
    n_time = 48000

    ## white-noise forcing, and the series (starting from zero)
    noise = rng.standard_normal((1, 1, n_time))
    values = np.zeros((1, 1, n_time))

    ## step forward in time
    for t in range(1, n_time):
        values[..., t] = a * values[..., t - 1] + noise[..., t]

    ## monthly growth rate, all months together
    R = src.stats.get_lag_growth_rate(make_windowed(values), lag=1)
    np.testing.assert_allclose(R["all"], 12 * np.log(a), atol=0.05)

    ## over 3 months the slope is a^3, so the rate is the same
    R3 = src.stats.get_lag_growth_rate(make_windowed(values), lag=3, month=11)
    np.testing.assert_allclose(R3["all"], 12 * np.log(a), atol=0.1)


def test_get_extremes():
    """The n largest or smallest values of the index pick the samples."""

    ## index and data along "time"; data = 10 * index
    index = xr.DataArray([3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0], dims="time")
    data = 10 * index

    ## two largest and two smallest samples
    warm = src.stats.get_extremes(data, index, n=2, largest=True)
    cold = src.stats.get_extremes(data, index, n=2, largest=False)

    ## largest: 6 and 9; smallest: 1 and 1.5 (in increasing order of the index)
    np.testing.assert_allclose(warm, [60, 90])
    np.testing.assert_allclose(cold, [10, 15])


def test_get_extremes_rejects_nan():
    """NaN in the index raises (argsort would rank it as the largest value)."""

    ## index with a missing value
    index = xr.DataArray([3.0, np.nan, 4.0], dims="time")

    ## asking for extremes fails
    with pytest.raises(ValueError):
        src.stats.get_extremes(index, index, n=1)


def make_eof_field(scores):
    """
    One-mode EOF field equal to (score * longitude / 100) at every grid point.

    Args:
        - scores (xr.DataArray): the mode's scores, dims (member, time)

    Returns:
        - comp (xr.DataArray): pattern (mode, latitude, longitude), including the
          coslat weights that reconstruction divides by
        - scores (xr.DataArray): scores with a mode dim, dims (member, time, mode)
    """

    ## grid covering the equatorial Pacific
    lat = np.arange(-10, 11, 2.0)
    lon = np.arange(140, 281, 10.0)

    ## pattern = coslat weights times longitude / 100
    coslat = np.sqrt(np.cos(np.deg2rad(lat)))
    values = coslat[:, None] * lon[None, :] / 100
    comp = xr.DataArray(
        values[None], coords=dict(mode=[0], latitude=lat, longitude=lon)
    )

    return comp, scores.expand_dims(mode=[0], axis=-1)


def test_get_eq_sigma_and_skew():
    """
    For a one-mode field, each season's standard deviation is the scores' standard
    deviation times the pattern, and its skewness is the scores' skewness.
    """

    ## skewed (exponential) monthly scores for 3 members, 1850-1859
    rng = np.random.default_rng(1)
    time = xr.date_range("1850-01-01", periods=120, freq="MS", use_cftime=True)
    raw = xr.DataArray(
        rng.exponential(size=(3, 120)), coords=dict(member=[0, 1, 2], time=time)
    )

    ## the one-mode field built from them
    comp, scores = make_eof_field(raw)

    ## statistics by season over all longitudes of the grid
    sigma = src.stats.get_eq_sigma(comp, scores, "season", lons=(130, 290))
    skew = src.stats.get_eq_skew(comp, scores, "season", lons=(130, 290))

    ## known answers for DJF, pooling members and times
    djf = raw.where(raw.time.dt.season == "DJF", drop=True).values.ravel()
    sigma_djf = djf.std() * sigma.longitude / 100
    np.testing.assert_allclose(sigma.sel(season="DJF"), sigma_djf)

    ## skewness doesn't depend on the (positive) pattern
    np.testing.assert_allclose(skew.sel(season="DJF"), scipy.stats.skew(djf))


def test_get_quantile_composites():
    """With idx = 0, ..., 9 and q = 0.75, warm averages 8 and 9; cold 0 and 1."""

    ## index 0..9 over ten months; data is twice the index
    time = xr.date_range("2000-01-01", periods=10, freq="MS")
    idx = xr.DataArray(np.arange(10.0), coords=dict(time=time))
    comps = src.stats.get_quantile_composites(2 * idx, idx, q=0.75)

    ## upper quantile 6.75 -> 7, 8, 9; lower quantile 2.25 -> 0, 1, 2
    np.testing.assert_allclose(comps["warm"], 2 * 8)
    np.testing.assert_allclose(comps["cold"], 2 * 1)


def test_get_variance_contributions():
    """
    Warm and cold contributions don't change when T is shifted by a constant; they
    add up to less than the total; and for a symmetric distribution they're equal.
    """

    ## random T with dims (member, year, time); a symmetric copy (T and -T)
    rng = np.random.default_rng(0)
    T = xr.DataArray(rng.normal(size=(4, 2, 50)), dims=["member", "year", "time"])
    T_sym = xr.concat([T, -T], dim="member")

    ## contributions of T and of T shifted by 0.3
    contrib = src.stats.get_variance_contributions(T)
    contrib_shift = src.stats.get_variance_contributions(T + 0.3)

    ## the shift doesn't matter (each window's median is removed first)
    for name in ["total", "warm", "cold"]:
        np.testing.assert_allclose(contrib[name], contrib_shift[name])

    ## warm and cold together are part of the total
    assert ((contrib["warm"] + contrib["cold"]) < contrib["total"]).all()

    ## symmetric distribution: equal warm and cold parts (summed over members)
    contrib_sym = src.stats.get_variance_contributions(T_sym).sum("member")
    np.testing.assert_allclose(contrib_sym["warm"], contrib_sym["cold"])


def make_predictor_data(rho=0.0, noise=0.0, seed=0):
    """
    Synthetic windowed predictors and response for the regression helpers: 4
    members, 2 windows of 10 years, three predictors with x2 = rho x1 +
    sqrt(1 - rho^2) e (e independent) and x3 independent, and y = 2 x1 - x2 +
    0.5 x3 plus optional noise.

    Args:
        - rho (float): correlation between x1 and x2
        - noise (float): standard deviation of the noise added to y
        - seed (int): seed of the random draws

    Returns:
        - X (xr.DataArray): dims (member, year, time, predictor)
        - y (xr.DataArray): dims (member, year, time)
    """

    ## random number generator
    rng = np.random.default_rng(seed)

    ## 10 years of monthly times (the helpers group by calendar month)
    time = xr.date_range("1850-01-01", periods=120, freq="MS")
    coords = dict(member=np.arange(4), year=[1870, 1880], time=time)
    shape = (4, 2, 120)

    ## predictors with the chosen correlation between the first two
    x1 = rng.standard_normal(shape)
    x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.standard_normal(shape)
    x3 = rng.standard_normal(shape)

    ## stacked along a predictor dim, dims (member, year, time, predictor)
    X = xr.DataArray(
        np.stack([x1, x2, x3], axis=-1),
        coords=dict(**coords, predictor=["a", "b", "c"]),
    )

    ## response with known coefficients, plus noise
    y = xr.DataArray(2 * x1 - x2 + 0.5 * x3, coords=coords)
    y = y + noise * rng.standard_normal(shape)

    return X, y


def test_regress_by_month_exact():
    """With no noise, the coefficients are recovered and R^2 is 1."""

    ## correlated predictors, no noise
    X, y = make_predictor_data(rho=0.8, noise=0.0)
    coef, r2 = src.stats.regress_by_month(X, y)

    ## dims and the known coefficients in every window and month
    assert coef.dims == ("year", "month", "predictor")
    for name, k in zip(["a", "b", "c"], [2.0, -1.0, 0.5]):
        np.testing.assert_allclose(coef.sel(predictor=name), k, atol=1e-10)
    np.testing.assert_allclose(r2, 1.0, atol=1e-12)


def test_regress_by_month_matches_lstsq():
    """With noise, each window and month matches numpy's least squares."""

    ## noisy data
    X, y = make_predictor_data(rho=0.3, noise=1.0)
    coef, r2 = src.stats.regress_by_month(X, y)

    ## one window and month by hand: pool members and the month's times
    is_month = X.time.dt.month == 3
    X_m = X.sel(year=1880, time=is_month).values.reshape(-1, 3)
    y_m = y.sel(year=1880, time=is_month).values.ravel()

    ## numpy's least squares on those samples
    k, *_ = np.linalg.lstsq(X_m, y_m, rcond=None)

    ## coefficients agree
    np.testing.assert_allclose(coef.sel(year=1880, month=3), k)

    ## R^2 agrees
    r2_hand = 1 - ((y_m - X_m @ k) ** 2).sum() / (y_m**2).sum()
    np.testing.assert_allclose(r2.sel(year=1880, month=3), r2_hand)

    ## the noise lowers R^2 below 1
    assert (r2 < 1).all()


def test_remove_regression_by_month():
    """
    With y = 0.4 x + e (e independent of x), the slope b is close to 0.4 in every
    window and month, matches regress_by_month exactly, and the remaining part is
    uncorrelated with x (zero sum of products) in each window and month.
    """

    ## x and y from the predictor data: x = "a", y = 0.4 x + independent "c"
    X, _ = make_predictor_data(rho=0.0)
    x = X.sel(predictor="a", drop=True)
    y = 0.4 * x + X.sel(predictor="c", drop=True)

    ## remove the part of y that follows x
    y_perp, b = src.stats.remove_regression_by_month(y, x)

    ## dims, and b near 0.4 (40 samples per window and month)
    assert b.dims == ("year", "month")
    assert y_perp.dims == y.dims
    np.testing.assert_allclose(b, 0.4, atol=0.5)

    ## b equals the one-predictor regression of y on x
    coef, _ = src.stats.regress_by_month(x.expand_dims(predictor=["x"], axis=-1), y)
    np.testing.assert_allclose(b, coef.sel(predictor="x"))

    ## y_perp is orthogonal to x within each window and month
    for month in [1, 7]:
        is_month = x.time.dt.month == month
        prod = (y_perp * x).sel(time=is_month).sum(["member", "time"])
        np.testing.assert_allclose(prod, 0, atol=1e-10)


def test_mid_first_and_high_first_same_fit():
    """
    Removing high cloud's shared part from mid cloud (Mid* = M - b H) or mid
    cloud's from high cloud (High* = H - b' M) changes only the credit between
    the two: with predictors (L, Mid*, H) or (L, M, High*), low cloud's k, R^2 and
    the fitted values are the same, and the mid + high parts add up the same.
    """

    ## L, M, H with M and H correlated, and a noisy response
    X, y = make_predictor_data(rho=0.8, noise=1.0)

    ## low cloud independent of the others; mid and high correlated (rho = 0.8)
    L = X.sel(predictor="c", drop=True)
    M = X.sel(predictor="a", drop=True)
    H = X.sel(predictor="b", drop=True)

    ## the two attributions
    mid_star, _ = src.stats.remove_regression_by_month(M, H)
    high_star, _ = src.stats.remove_regression_by_month(H, M)

    ## predictors for each, dims (member, year, time, predictor)
    names = ["low", "mid", "high"]

    ## high first (L, Mid*, H) and mid first (L, M, High*)
    X_hf = xr.concat([L, mid_star, H], dim=xr.DataArray(names, dims="predictor"))
    X_mf = xr.concat([L, M, high_star], dim=xr.DataArray(names, dims="predictor"))

    ## predictor dim last, as regress_by_month expects
    X_hf = X_hf.transpose("member", "year", "time", "predictor")
    X_mf = X_mf.transpose("member", "year", "time", "predictor")

    ## the two fits
    coef_hf, r2_hf = src.stats.regress_by_month(X_hf, y)
    coef_mf, r2_mf = src.stats.regress_by_month(X_mf, y)

    ## same R^2 and the same low-cloud coefficient
    np.testing.assert_allclose(r2_hf, r2_mf, atol=1e-12)
    np.testing.assert_allclose(
        coef_hf.sel(predictor="low"), coef_mf.sel(predictor="low"), atol=1e-12
    )

    ## the mid + high parts, k_mid C_mid + k_high C_high, are the same
    for month in [1, 7]:
        ## this month's samples, and its coefficients, dims (year, predictor)
        is_month = y.time.dt.month == month
        k_hf = coef_hf.sel(month=month)
        k_mf = coef_mf.sel(month=month)

        ## mid + high parts of the two fits, dims (member, year, time)
        part_hf = k_hf.sel(predictor="mid") * mid_star + k_hf.sel(predictor="high") * H
        part_mf = k_mf.sel(predictor="mid") * M + k_mf.sel(predictor="high") * high_star

        ## equal on this month's samples
        np.testing.assert_allclose(
            part_hf.sel(time=is_month), part_mf.sel(time=is_month), atol=1e-10
        )

    ## the fractions as they are, (L, M, H)
    X_raw = xr.concat([L, M, H], dim=xr.DataArray(names, dims="predictor"))
    X_raw = X_raw.transpose("member", "year", "time", "predictor")
    coef_raw, _ = src.stats.regress_by_month(X_raw, y)

    ## the credit moves: the level kept as is keeps its raw k only when the other
    ## level is the one adjusted (high first: k_mid* = k_mid; mid first: k_high* =
    ## k_high), while the level that takes the shared part picks up the other's k
    for level, coef in [("mid", coef_hf), ("high", coef_mf)]:
        np.testing.assert_allclose(
            coef.sel(predictor=level), coef_raw.sel(predictor=level), atol=1e-10
        )


def test_get_vif_by_month():
    """VIF is ~1 for independent predictors and 1 / (1 - R^2) in general."""

    ## independent predictors: VIF close to 1 (40 samples per window and month)
    X, _ = make_predictor_data(rho=0.0)
    vif = src.stats.get_vif_by_month(X)

    ## labelled dims, and all VIFs near 1
    assert vif.dims == ("year", "month", "predictor")
    assert (vif < 1.5).all()

    ## correlated predictors: VIF of "a" equals 1 / (1 - R^2) of "a" on the others
    X, _ = make_predictor_data(rho=0.95)
    vif = src.stats.get_vif_by_month(X)

    ## one window and month by hand
    is_month = X.time.dt.month == 5
    X_m = X.sel(year=1870, time=is_month).values.reshape(-1, 3)

    ## regress centered "a" on centered "b" and "c" (VIF uses correlations,
    ## which remove the sample mean)
    X_c = X_m - X_m.mean(axis=0)
    k, *_ = np.linalg.lstsq(X_c[:, 1:], X_c[:, 0], rcond=None)

    ## its R^2 gives the VIF
    r2 = 1 - ((X_c[:, 0] - X_c[:, 1:] @ k) ** 2).sum() / (X_c[:, 0] ** 2).sum()
    np.testing.assert_allclose(vif.sel(year=1870, month=5, predictor="a"), 1 / (1 - r2))

    ## and it is large
    assert vif.sel(year=1870, month=5, predictor="a") > 5


def make_point_data(noise=1.0, seed=0):
    """
    Synthetic predictors and response with samples and two grid dims: three
    correlated predictors and y = k_a a + k_b b + k_c c + noise, with k_a varying
    with longitude.

    Args:
        - noise (float): standard deviation of the noise added to y
        - seed (int): random seed

    Returns:
        - X (xr.DataArray): dims (s, latitude, longitude, predictor)
        - y (xr.DataArray): dims (s, latitude, longitude)
        - k_a (xr.DataArray): the true coefficient of "a", dims (longitude,)
    """

    ## 200 samples on a 2 x 3 grid, three predictors
    rng = np.random.default_rng(seed)
    shape = (200, 2, 3)

    ## sample index and grid coordinates
    coords = dict(s=np.arange(200), latitude=[-1.0, 1.0], longitude=[200.0, 210.0, 220])

    ## "b" shares part of "a"; "c" independent
    a = rng.standard_normal(shape)
    b = 0.7 * a + rng.standard_normal(shape)
    c = rng.standard_normal(shape)

    ## stacked along a predictor dim
    X = xr.DataArray(
        np.stack([a, b, c], axis=-1),
        coords=dict(**coords, predictor=["a", "b", "c"]),
        dims=["s", "latitude", "longitude", "predictor"],
    )

    ## k_a changes with longitude; k_b, k_c fixed
    k_a = xr.DataArray([1.0, 2.0, 3.0], coords=dict(longitude=coords["longitude"]))
    y = (
        k_a * X.sel(predictor="a", drop=True)
        - 1.0 * X.sel(predictor="b", drop=True)
        + 0.5 * X.sel(predictor="c", drop=True)
    )

    ## dims in the order of the noise array (k_a's longitude came first), then
    ## the noise
    y = y.transpose("s", "latitude", "longitude")
    y = y + noise * rng.standard_normal(shape)

    return X, y, k_a


def test_regress_samples_exact():
    """With no noise, each point's coefficients are recovered and R^2 is 1."""

    ## no-noise data, predictors last in X
    X, y, k_a = make_point_data(noise=0.0)
    coef, r2 = src.stats.regress_samples(X, y)

    ## dims
    assert coef.dims == ("latitude", "longitude", "predictor")
    np.testing.assert_allclose(
        coef.sel(predictor="a"), k_a.broadcast_like(coef.sel(predictor="a"))
    )
    np.testing.assert_allclose(coef.sel(predictor="b"), -1.0, atol=1e-10)

    ## R^2 = 1
    np.testing.assert_allclose(r2, 1.0, atol=1e-12)


def test_regress_samples_matches_lstsq():
    """With noise, one grid point matches numpy's least squares, whatever X's dim order."""

    ## noisy data, X's dims in another order
    X, y, _ = make_point_data(noise=1.0)
    coef, r2 = src.stats.regress_samples(
        X.transpose("predictor", "longitude", "s", ...), y
    )

    ## one point by hand
    X_p = X.sel(latitude=1.0, longitude=210.0).values
    y_p = y.sel(latitude=1.0, longitude=210.0).values
    k, *_ = np.linalg.lstsq(X_p, y_p, rcond=None)

    ## coefficients agree
    np.testing.assert_allclose(coef.sel(latitude=1.0, longitude=210.0), k)

    ## R^2 agrees, and the noise lowers it below 1
    r2_hand = 1 - ((y_p - X_p @ k) ** 2).sum() / (y_p**2).sum()
    np.testing.assert_allclose(r2.sel(latitude=1.0, longitude=210.0), r2_hand)
    assert (r2 < 1).all()


def test_regress_samples_rejects_misaligned():
    """Samples labelled differently in X and y raise instead of pairing by position."""

    ## y's samples relabelled
    X, y, _ = make_point_data()
    y = y.assign_coords(s=y.s + 1)

    ## refused
    with pytest.raises(ValueError):
        src.stats.regress_samples(X, y)


def test_get_vif_samples():
    """Each point's VIF equals 1 / (1 - R^2) of the predictor on the others."""

    ## correlated "a" and "b"
    X, _, _ = make_point_data()
    vif = src.stats.get_vif_samples(X)
    assert vif.dims == ("latitude", "longitude", "predictor")

    ## one point by hand: centered "b" on centered "a" and "c"
    X_p = X.sel(latitude=-1.0, longitude=220.0).values
    X_c = X_p - X_p.mean(axis=0)
    others = X_c[:, [0, 2]]

    ## its R^2 on the others gives the VIF
    k, *_ = np.linalg.lstsq(others, X_c[:, 1], rcond=None)
    r2 = 1 - ((X_c[:, 1] - others @ k) ** 2).sum() / (X_c[:, 1] ** 2).sum()
    np.testing.assert_allclose(
        vif.sel(latitude=-1.0, longitude=220.0, predictor="b"), 1 / (1 - r2)
    )

    ## the independent "c" stays near 1
    assert (vif.sel(predictor="c") < 1.2).all()


def test_get_vif_samples_constant_predictor():
    """A predictor constant at one point gives NaN VIFs there, without a warning."""

    ## "c" set to zero at one point
    X, _, _ = make_point_data()
    X = X.copy()
    X.loc[dict(latitude=1.0, longitude=200.0, predictor="c")] = 0.0

    ## no RuntimeWarning (pytest turns it into an error here)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vif = src.stats.get_vif_samples(X)

    ## NaN at that point only
    assert vif.sel(latitude=1.0, longitude=200.0).isnull().all()
    assert vif.drop_sel(longitude=200.0).notnull().all()


def make_common_mode_data(seed=0):
    """
    Synthetic mid and high cloud at two points: a shared signal z plus independent
    noise of the same variance, scaled differently at each point.

    Args:
        - seed (int): random seed

    Returns:
        - M (xr.DataArray): first field, dims (s, x)
        - H (xr.DataArray): second field, dims (s, x)
    """

    ## random numbers: shared signal and two independent noises, dims (s, x)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((2000, 2))

    ## noises of the same variance as the signal, so r = 1/2
    e_m = rng.standard_normal((2000, 2))
    e_h = rng.standard_normal((2000, 2))

    ## different scales at the two points, so the weights must differ per point
    scale_M = np.array([2.0, 5.0])
    scale_H = np.array([0.5, 1.0])

    ## as labelled arrays
    dims = ["s", "x"]
    M = xr.DataArray(scale_M * (z + e_m), dims=dims, coords=dict(x=[0, 1]))
    H = xr.DataArray(scale_H * (z + e_h), dims=dims, coords=dict(x=[0, 1]))

    return M, H


def test_get_common_mode():
    """
    get_common_mode: C and D are the scaled sum and difference, uncorrelated, each
    of unit variance; frac_C is (1 + r)/2; weights are computed at each point.
    """

    ## synthetic data and the split
    M, H = make_common_mode_data()
    C, D, stats = src.stats.get_common_mode(M, H, dims=["s"])

    ## standard deviations at each point, as numpy computes them
    np.testing.assert_allclose(stats["sigma_M"], M.values.std(axis=0))
    np.testing.assert_allclose(stats["sigma_H"], H.values.std(axis=0))

    ## C is the scaled sum
    C_expected = (M / M.std("s") + H / H.std("s")) / np.sqrt(2)
    np.testing.assert_allclose(C, C_expected)

    ## C and D are uncorrelated at each point (exact for the scaled sum and
    ## difference of two unit-variance series)
    for x in [0, 1]:
        r_CD = np.corrcoef(C.sel(x=x), D.sel(x=x))[0, 1]
        np.testing.assert_allclose(r_CD, 0, atol=1e-12)

    ## the correlation, and C's share of the scaled variance
    for x in [0, 1]:
        r = np.corrcoef(M.sel(x=x), H.sel(x=x))[0, 1]
        np.testing.assert_allclose(stats["corr"].sel(x=x), r)

        ## variance of each mode, and C's share of the total
        var_C = float(C.sel(x=x).var())
        var_D = float(D.sel(x=x).var())
        np.testing.assert_allclose(var_C / (var_C + var_D), (1 + r) / 2)

    ## shared signal and noise of equal variance: r is about 1/2
    np.testing.assert_allclose(stats["corr"], 0.5, atol=0.05)


def test_center_samples():
    """The centered field has zero mean over the samples at every point."""

    ## synthetic response with a nonzero mean
    _, y, _ = make_point_data(noise=1.0)
    y = y + 5.0

    ## centered: zero mean at each point, the same anomalies
    y_c = src.stats.center_samples(y)
    np.testing.assert_allclose(y_c.mean("s"), 0.0, atol=1e-12)
    np.testing.assert_allclose(y_c - y, -y.mean("s").broadcast_like(y))


def test_get_cubic_pinv_recovers_cubic():
    """
    The pseudo-inverse recovers the coefficients of an exact cubic without
    intercept, and matches numpy's least squares on a noisy one.
    """

    ## T on 500 samples
    rng = np.random.default_rng(1)
    T = xr.DataArray(rng.standard_normal(500), dims="s", coords=dict(s=np.arange(500)))

    ## pseudo-inverse and an exact cubic
    P = src.stats.get_cubic_pinv(T)
    y = 2.0 * T - 0.5 * T**2 + 0.1 * T**3

    ## its coefficients are recovered
    coef = xr.dot(P, y, dim="s")
    np.testing.assert_allclose(coef.sel(param=["T1", "T2", "T3"]), [2.0, -0.5, 0.1])

    ## noisy cubic, and numpy's least squares on the same predictors
    y_noisy = y + rng.standard_normal(500)
    X = np.stack([T.values, T.values**2, T.values**3], axis=-1)

    ## same coefficients
    expected = np.linalg.lstsq(X, y_noisy.values, rcond=None)[0]
    np.testing.assert_allclose(xr.dot(P, y_noisy, dim="s"), expected)


def test_split_parts_adds_up_and_recovers_k():
    """
    split_parts: the parts add up to y; with no noise, each point's k equals
    minus the true coefficient (it regresses -y), the residual is zero, and a
    part made of two predictors is the sum of their terms; labels the model
    lacks are NaN. The pooled variant: one k for all points (here exact only for
    the coefficients that don't vary with longitude).
    """

    ## exact data: y = k_a a - b + 0.5 c, k_a varying with longitude
    X, y, k_a = make_point_data(noise=0.0)

    ## predictors: "a" alone in part "one", "b" and "c" together in part "two"
    predictors = dict(
        a=(X.sel(predictor="a", drop=True), "one"),
        b=(X.sel(predictor="b", drop=True), "two"),
        c=(X.sel(predictor="c", drop=True), "two"),
    )
    parts, k, r2 = src.stats.split_parts(
        predictors, y, ["one", "two", "three"], ["a", "b", "c", "d"]
    )

    ## the parts add up to y (NaN part skipped), residual zero, R^2 one
    np.testing.assert_allclose(parts.sum("part", skipna=True), y, atol=1e-10)
    np.testing.assert_allclose(parts.sel(part="resid"), 0.0, atol=1e-10)
    np.testing.assert_allclose(r2, 1.0, atol=1e-12)

    ## k of -y: minus the true coefficients
    np.testing.assert_allclose(
        k.sel(predictor="a"), -k_a.broadcast_like(k.sel(predictor="a"))
    )
    np.testing.assert_allclose(k.sel(predictor="b"), 1.0, atol=1e-10)

    ## labels the model lacks are NaN
    assert bool(k.sel(predictor="d").isnull().all())
    assert bool(parts.sel(part="three").isnull().all())

    ## part "two" is the sum of the b and c terms
    expected_two = -(
        k.sel(predictor="b") * predictors["b"][0]
        + k.sel(predictor="c") * predictors["c"][0]
    )
    ## in the parts' dim order
    expected_two = expected_two.transpose(*parts.sel(part="two").dims)
    np.testing.assert_allclose(parts.sel(part="two"), expected_two, atol=1e-10)

    ## pooled: one k, no grid dims; the parts still add up to y
    parts_p, k_p, _ = src.stats.split_parts(
        predictors, y, ["one", "two"], ["a", "b", "c"], pooled=True
    )
    assert k_p.dims == ("predictor",)
    np.testing.assert_allclose(parts_p.sum("part"), y, atol=1e-10)


def test_get_fit_stats_known_line():
    """y = 2x + 1 plus a little noise: slope 2, intercept 1, r near 1; and r is
    exactly 1 without noise."""

    ## points on a line
    x = np.linspace(-2, 2, 101)
    y = 2 * x + 1

    ## exact line
    r, slope, intercept = src.stats.get_fit_stats(x, y)
    np.testing.assert_allclose([r, slope, intercept], [1, 2, 1])

    ## the same line with noise
    rng = np.random.default_rng(0)
    y_noisy = y + 0.5 * rng.standard_normal(x.size)
    r, slope, intercept = src.stats.get_fit_stats(x, y_noisy)

    ## the correlation matches numpy's; slope and intercept near the line's
    np.testing.assert_allclose(r, np.corrcoef(x, y_noisy)[0, 1])
    np.testing.assert_allclose([slope, intercept], [2, 1], atol=0.2)


def test_get_binned_means_drops_sparse_bins():
    """Means of y = x^2 in two full bins, and a bin with too few points left out."""

    ## 30 points in [0, 1), 30 in [1, 2), 2 in [2, 3)
    x = np.concatenate([np.full(30, 0.5), np.full(30, 1.5), np.full(2, 2.5)])
    y = x**2

    ## bins of width 1; at least 20 points per bin
    centres, means = src.stats.get_binned_means(x, y, np.arange(0, 4), min_count=20)

    ## the sparse third bin is dropped
    np.testing.assert_allclose(centres, [0.5, 1.5])
    np.testing.assert_allclose(means, [0.25, 2.25])


def test_get_centered_tendency_linear_and_quadratic():
    """A linear ramp has a constant tendency; t^2 gives 2t (exact for centered
    differences); the ends are NaN."""

    ## monthly time axis
    time = xr.date_range("2000-01-01", periods=6, freq="MS", use_cftime=True)
    t = np.arange(6.0)

    ## linear ramp of 0.3 per month
    dxdt = src.stats.get_centered_tendency(
        xr.DataArray(0.3 * t, coords=dict(time=time))
    )
    np.testing.assert_allclose(dxdt.values[1:-1], 0.3)
    assert np.isnan(dxdt.values[0]) and np.isnan(dxdt.values[-1])

    ## quadratic: (t+1)^2 - (t-1)^2 over 2 = 2t
    dxdt = src.stats.get_centered_tendency(xr.DataArray(t**2, coords=dict(time=time)))
    np.testing.assert_allclose(dxdt.values[1:-1], 2 * t[1:-1])
