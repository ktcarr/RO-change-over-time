"""
Statistics: changes over time, composites, and regressions.
"""

import functools

import numpy as np
import pandas as pd
import scipy.stats
import xarray as xr

import src.constants
import src.data
import src.indices
import src.utils


def frac_change(x, x0=None):
    """
    Fractional change relative to a baseline, (x - x0) / x0.

    Args:
        - x (xr.DataArray): data with a "year" dimension
        - x0 (xr.DataArray or float): baseline; if None, use the first year of x

    Returns:
        - frac (xr.DataArray): fractional change (0.1 means +10%)
    """

    ## default baseline is the first window
    if x0 is None:
        x0 = x.isel(year=0)
    else:
        pass

    ## compute the fractional change
    frac = (x - x0) / x0

    return frac


def get_composite_hov(
    anom,
    T34,
    varnames,
    years,
    window_size=480,
    peak_month=12,
    q=0.95,
    is_warm=True,
    event_type=None,
    indices=None,
):
    """
    Equatorial (LATS_EQ) composites of strong ENSO events in each window.

    In each window, events are the months `peak_month` when T34 is beyond its q
    (El Niño) or 1 - q (La Niña) quantile over that calendar month; each event's
    sample runs from lag -12 to +12 months. The composite is the mean over events.

    Args:
        - anom (xr.Dataset): EOF-compressed anomalies (ensemble mean removed): for
          each name in varnames, the scores (member, time, mode) and the patterns
          in "<name>_comp"
        - T34 (xr.DataArray): Niño 3.4 anomalies (member, time), used to pick events
        - varnames (list of str): fields to composite
        - years (list of int): window centers (see get_window)
        - window_size (int): window length (months)
        - peak_month (int): calendar month of the event peak (lag 0)
        - q (float): quantile defining a strong event
        - is_warm (bool): True for El Niño, False for La Niña
        - event_type (int or None): None keeps all events; 1, 2, or 3 keeps only
          single-, double-, or triple-year events (consecutive peaks beyond the
          cutoff; see src.utils.sort_peak_idx). For a multi-year event, the
          composite uses its first peak
        - indices (xr.Dataset or None): optional extra series (member, time), such
          as the ENSO longitude index, composited as they are (no reconstruction)

    Returns:
        - comp (xr.Dataset): dims (year, lag, longitude) for each field in varnames
          (meridional mean over LATS_EQ), plus the composite "T_34" and any
          `indices` (year, lag)
    """

    ## warm events are above the q quantile; cold events below the 1 - q quantile
    if is_warm:
        q_cut = q
        check_cutoff = lambda x, cut: x > cut  # noqa: E731
    else:
        q_cut = 1 - q
        check_cutoff = lambda x, cut: x < cut  # noqa: E731

    ## scores of the fields, plus the index used to pick the events
    scores = xr.merge([anom[varnames], T34.rename("T_34")])

    ## extra series composited as they are, if any
    if indices is None:
        index_names = []
    else:
        index_names = list(indices)
        scores = xr.merge([scores, indices])

    ## meridional mean, applied to the EOF patterns before reconstructing
    def eq_mean(x):
        """
        Mean over the equatorial band.

        Args:
            - x (xr.DataArray): field with a "latitude" dimension

        Returns:
            - x_eq (xr.DataArray): mean over LATS_EQ
        """
        return x.sel(latitude=slice(*src.constants.LATS_EQ)).mean("latitude")

    ## composite for each window
    comps = []
    for year in years:

        ## this window's months
        window = src.data.get_window(scores, year, window_size)

        ## mean over the events in this window, dims (lag, ...)
        comp_scores = src.utils.make_composite(
            idx=window["T_34"],
            data=window,
            peak_month=peak_month,
            q=q_cut,
            check_cutoff=check_cutoff,
            event_type=event_type,
        )

        ## the index (and any extra series), as composited
        comp = comp_scores[["T_34"] + index_names]

        ## equatorial fields from the composite scores
        for varname in varnames:
            comp[varname] = src.utils.reconstruct_fn(
                components=anom[f"{varname}_comp"],
                scores=comp_scores[varname],
                fn=eq_mean,
            )
        comps.append(comp)

    ## stack the windows along a "year" dimension
    comp = xr.concat(comps, dim=xr.DataArray(years, dims="year", name="year"))

    return comp.transpose("year", "lag", ...)


def get_quantile_composites(data, idx, q=0.9):
    """
    Mean of data over the times when an index is beyond its q (warm) or 1 - q
    (cold) quantile.

    Args:
        - data (xr.DataArray): data with a "time" dimension (and optionally others,
          such as "member", over which the quantiles are computed separately)
        - idx (xr.DataArray): index used to pick the times, same "time" (and
          "member") as data
        - q (float): quantile defining a warm event (cold: 1 - q)

    Returns:
        - comps (xr.Dataset): "warm" and "cold" composites (data averaged over
          the selected times)
    """

    ## times above the upper quantile, and below the lower one
    is_warm = idx > idx.quantile(q=q, dim="time")
    is_cold = idx < idx.quantile(q=1 - q, dim="time")

    ## average over those times (dropping the "quantile" coordinate)
    warm = data.where(is_warm).mean("time").drop_vars("quantile")
    cold = data.where(is_cold).mean("time").drop_vars("quantile")

    return xr.Dataset({"warm": warm, "cold": cold})


def clim_at_lags(clim, lags, peak_month=12):
    """
    Monthly climatology arranged along composite lags (lag 0 = peak_month).

    Args:
        - clim (xr.DataArray or xr.Dataset): climatology with a "month" dimension
          (1-12)
        - lags (xr.DataArray): composite lags (months), with dimension "lag"
        - peak_month (int): calendar month of lag 0

    Returns:
        - clim_lag (xr.DataArray or xr.Dataset): the climatology of each lag's
          calendar month, with "lag" in place of "month"
    """

    ## calendar month of each lag (e.g., lag -1 is November when lag 0 is December)
    months = 1 + np.mod(lags + peak_month - 1, 12)

    ## pick that month for each lag
    clim_lag = clim.sel(month=months).drop_vars("month")

    return clim_lag


def regress_by_sign(x, y, by_month=False):
    """
    Regression slope of y on x, separately for x > 0, x < 0, and all x.

    Each member and window gets its own fit: the regression is over "time" only.
    Fitting x > 0 and x < 0 separately gives a piecewise-linear relation, which
    captures El Niño/La Niña asymmetry.

    Args:
        - x (xr.DataArray): predictor, e.g. windowed Niño 3.4 anomalies with dims
          (member, year, time)
        - y (xr.DataArray): target, same dims as x
        - by_month (bool): if True, fit each calendar month separately (adds a
          "month" dimension)

    Returns:
        - slopes (xr.Dataset): slope of y on x for x > 0 ("pos"), x < 0 ("neg"),
          and all x ("all"), with x's dims other than "time" (plus "month")
    """

    ## predictor and target in one dataset, so masking applies to both
    data = xr.merge([x.rename("x"), y.rename("y")])

    ## subsets: all samples, warm (x > 0), and cold (x < 0)
    subsets = dict(
        all=data, pos=data.where(data["x"] > 0), neg=data.where(data["x"] < 0)
    )

    ## regression settings: one fit per member and window
    kwargs = dict(x_vars=["x"], y_vars=["y"], dims=["time"])

    ## fit each subset
    slopes = xr.Dataset()
    for name, subset in subsets.items():

        ## one fit for each calendar month, or one for all months together
        if by_month:
            coefs = subset.groupby("time.month").map(
                src.utils.regress_xr_proj, **kwargs
            )
        else:
            coefs = src.utils.regress_xr_proj(subset, **kwargs)

        ## keep the slope (dropping the predictor-index coordinate)
        slopes[name] = coefs["y"].drop_vars("j")

    return slopes


def get_lag_growth_rate(T, lag=1, month=None, by_month=False):
    """
    Growth rate of T from lag regression, separately for warm and cold starts.

    Regresses T(t + lag) on T(t), giving a slope S per member and window. If
    T(t + lag) = S T(t), then T grows at the rate R = log(S) / lag. Warm and cold
    subsets are chosen by the sign of T(t).

    Args:
        - T (xr.DataArray): windowed monthly anomalies, dims (member, year, time),
          as from src.utils.get_windowed
        - lag (int): months between the two times
        - month (int or None): calendar month of the starting time t; None uses
          all months
        - by_month (bool): if True, fit each starting month separately (adds a
          "month" dimension)

    Returns:
        - R (xr.Dataset): growth rate (yr^-1) for T(t) > 0 ("pos"), T(t) < 0
          ("neg"), and all T(t) ("all")
    """

    ## starting values, and the values `lag` months later on the same time axis;
    ## pairs stay within a window, since the shift is along "time"
    T0 = T.isel(time=slice(None, -lag))
    Tf = T.isel(time=slice(lag, None)).assign_coords(time=T0.time)

    ## (optional) keep only one starting month
    if month is None:
        T0_sel = T0
        Tf_sel = Tf
    else:
        T0_sel = src.utils.sel_month(T0, months=month)
        Tf_sel = src.utils.sel_month(Tf, months=month)

    ## lag-regression slope S
    S = regress_by_sign(T0_sel, Tf_sel, by_month=by_month)

    ## growth rate: log(S) per `lag` months, times 12 months per year
    R = 12 / lag * np.log(S)

    return R


def get_extremes(data, index, n, largest=True, dim="time"):
    """
    Samples where an index is most extreme: the n largest (e.g. El Niño) or
    smallest (La Niña) values of the index.

    Args:
        - data (xr.DataArray or xr.Dataset): data with dimension dim
        - index (xr.DataArray): 1-D index along dim, used to rank the samples;
          must not contain NaN (argsort would rank NaN as the largest value)
        - n (int): number of samples to keep
        - largest (bool): keep the largest values if True, else the smallest
        - dim (str): sample dimension of data and index

    Returns:
        - extremes (xr.DataArray or xr.Dataset): data at the n chosen samples
          (in order of increasing index)
    """

    ## NaN would be ranked as the largest value, so refuse it
    if bool(index.isnull().any()):
        raise ValueError("index contains NaN")
    else:

        ## positions of the samples, from the smallest index value to the largest
        order = index.argsort().values

        ## the n largest or the n smallest
        if largest:
            chosen = order[-n:]
        else:
            chosen = order[:n]

        ## data at those samples
        extremes = data.isel({dim: chosen})

    return extremes


def get_eq_sigma(components, scores, group, lons=(130, 290)):
    """
    Standard deviation of an EOF-compressed field along the equator, by season or
    month: the standard deviation at each grid point in the equatorial band
    (LATS_EQ), pooling members and times, then averaged over latitude.

    Args:
        - components (xr.DataArray): EOF patterns (mode, latitude, longitude)
        - scores (xr.DataArray): EOF scores (member, time, mode), e.g. anomalies
          from the ensemble mean in one 40-year window
        - group (str): "season" or "month" (an attribute of time.dt)
        - lons (tuple of float): (west, east) longitude bounds (degrees east)

    Returns:
        - sigma (xr.DataArray): standard deviation, dims (group, longitude)
    """

    ## restrict the patterns to the equatorial band before reconstructing
    get_band = functools.partial(src.indices.get_eq_band, lons=lons)

    ## each group's variance at each grid point, from the scores' covariance
    sigma_list = []
    labels = []
    for label, scores_group in scores.groupby(f"time.{group}"):
        var = src.utils.reconstruct_var(scores_group, components, fn=get_band)

        ## standard deviation, averaged over the band's latitudes
        sigma_list.append(np.sqrt(var).mean("latitude"))
        labels.append(label)

    ## one array with a season (or month) dimension
    sigma = xr.concat(sigma_list, dim=pd.Index(labels, name=group))

    return sigma


def get_eq_skew(components, scores, group, lons=(130, 290)):
    """
    Skewness of an EOF-compressed field's equatorial profile (the average over
    LATS_EQ), by season or month, pooling members and times.

    Args:
        - components (xr.DataArray): EOF patterns (mode, latitude, longitude)
        - scores (xr.DataArray): EOF scores (member, time, mode)
        - group (str): "season" or "month" (an attribute of time.dt)
        - lons (tuple of float): (west, east) longitude bounds (degrees east)

    Returns:
        - skew (xr.DataArray): sample skewness (biased estimator), dims
          (group, longitude)
    """

    ## equatorial profiles of every sample; dims (member, time, longitude)
    get_profile = functools.partial(src.indices.get_eq_profile, lons=lons)
    profile = src.utils.reconstruct_fn(components, scores, fn=get_profile)

    ## each group's skewness, pooling members and times
    skew_list = []
    labels = []
    for label, profile_group in profile.groupby(f"time.{group}"):
        samples = profile_group.stack(sample=["time", "member"])

        ## skewness along the sample dimension
        skew_group = xr.apply_ufunc(
            scipy.stats.skew,
            samples,
            input_core_dims=[["sample"]],
            kwargs=dict(axis=-1),
        )
        skew_list.append(skew_group)
        labels.append(label)

    ## one array with a season (or month) dimension
    skew = xr.concat(skew_list, dim=pd.Index(labels, name=group))

    return skew


def get_variance_contributions(T, q_cold=0.25, q_warm=0.75):
    """
    Contributions of warm and cold anomalies to the variance of T, in each window
    (as in fig:variance-changes).

    T is first measured from the median of its window (over members and times), so
    the result doesn't depend on how T was centered beforehand (e.g. mean or median
    removed, or a drift in a simulation). The mean square about the median,
    sum(T^2) / N, then splits into a warm part (samples above the q_warm quantile),
    a cold part (below the q_cold quantile), and a neutral part. The quantiles pool
    members and times in each window; the sums are over times, for each member.

    Args:
        - T (xr.DataArray): one value per season (e.g. DJF means, from
          src.data.get_djf), dims (member, year, time)
        - q_cold (float): quantile below which samples are cold
        - q_warm (float): quantile above which samples are warm

    Returns:
        - contrib (xr.Dataset): "total", "warm" and "cold" mean squares (units of
          T squared), dims (member, year)
    """

    ## measure from each window's median (over members and times)
    T = T - T.median(["member", "time"])

    ## warm/cold thresholds: quantiles over members and times in each window
    T_cold = T.quantile(q=q_cold, dim=["member", "time"]).drop_vars("quantile")
    T_warm = T.quantile(q=q_warm, dim=["member", "time"]).drop_vars("quantile")

    ## number of samples per member in each window
    N = (~np.isnan(T)).sum("time")

    ## mean square about the median, over all samples
    contrib = xr.Dataset()
    contrib["total"] = (T**2).sum("time") / N

    ## the same sum over warm samples only, then over cold samples only
    contrib["warm"] = (T.where(T > T_warm) ** 2).sum("time") / N
    contrib["cold"] = (T.where(T < T_cold) ** 2).sum("time") / N

    return contrib


def stack_month(x, month):
    """
    One calendar month of windowed data, with members and times pooled into one
    sample dim "s".

    Args:
        - x (xr.DataArray): dims (member, year, time, ...), time from
          src.utils.get_windowed (so .dt.month is the calendar month)
        - month (int): calendar month (1-12)

    Returns:
        - x_m (xr.DataArray): dims (year, s, ...)
    """

    ## keep the month, pool members and times
    x_m = x.sel(time=x.time.dt.month == month).stack(s=["time", "member"])

    ## windows first, samples second, any other dims after
    x_m = x_m.transpose("year", "s", ...)

    return x_m


def regress_by_month(X, y, predictor_dim="predictor"):
    """
    Multiple linear regression without intercept, y = sum_i k_i X_i, in each
    window and calendar month, pooling members and times (least squares). Meant
    for data already centered on each window's mean for each calendar month (as
    in src.ro.load_ro_data), so no intercept is needed.

    Args:
        - X (xr.DataArray): predictors, dims (member, year, time, predictor_dim)
        - y (xr.DataArray): response, dims (member, year, time)
        - predictor_dim (str): name of X's predictor dim

    Returns:
        - coef (xr.DataArray): coefficients k_i, dims (year, month, predictor_dim)
        - r2 (xr.DataArray): fraction of y's sum of squares explained (y is
          centered, so this is the usual R^2), dims (year, month)
    """

    ## one regression per calendar month
    coef_list = []
    r2_list = []
    for month in range(1, 13):

        ## samples of this month, dims (year, s, predictor) and (year, s)
        X_m = stack_month(X, month).transpose("year", "s", predictor_dim).values
        y_m = stack_month(y, month).values

        ## least-squares coefficients in each window, dims (year, predictor)
        X_pinv = np.linalg.pinv(X_m)
        coef_m = np.einsum("yps,ys->yp", X_pinv, y_m)

        ## fitted values and the fraction of the sum of squares they explain
        y_fit = np.einsum("ysp,yp->ys", X_m, coef_m)
        ss_res = ((y_m - y_fit) ** 2).sum(axis=1)
        ss_tot = (y_m**2).sum(axis=1)

        ## store
        coef_list.append(coef_m)
        r2_list.append(1 - ss_res / ss_tot)

    ## label: windows, months (1-12), predictors
    coords = dict(year=X.year.values, month=np.arange(1, 13))
    coef = xr.DataArray(
        np.stack(coef_list, axis=1),
        coords=dict(**coords, **{predictor_dim: X[predictor_dim].values}),
        dims=["year", "month", predictor_dim],
    )
    r2 = xr.DataArray(np.stack(r2_list, axis=1), coords=coords, dims=["year", "month"])

    return coef, r2


def remove_regression_by_month(y, x):
    """
    Remove from y the part that follows x linearly, in each window and calendar
    month (pooling members and times, no intercept): y_perp = y - b x, with b the
    least-squares slope of y on x. Used for high cloud minus the part that follows
    mid cloud (High* = C_high - b' C_mid), so that mid cloud is credited with the
    deep convective cloud the two bands share (earlier, the other way round: Mid*
    = C_mid - b C_high).

    Args:
        - y (xr.DataArray): the variable to remove x from, dims (member, year, time)
        - x (xr.DataArray): the variable removed, same dims and units as y

    Returns:
        - y_perp (xr.DataArray): y minus b x, dims (member, year, time)
        - b (xr.DataArray): the slope of y on x (y's units per x's units), dims
          (year, month)
    """

    ## slope of y on x, dims (year, month)
    X = x.expand_dims(predictor=["x"], axis=-1)
    b, _ = regress_by_month(X, y)
    b = b.sel(predictor="x", drop=True)

    ## b x, with each sample's window and calendar month, dims (member, year, time)
    b_x = (x.groupby("time.month") * b).drop_vars("month")

    ## remove it
    y_perp = y - b_x

    return y_perp, b


def get_vif_by_month(X, predictor_dim="predictor"):
    """
    Variance inflation factor of each predictor, in each window and calendar
    month, pooling members and times: VIF_i = 1 / (1 - R_i^2), with R_i^2 the
    fraction of X_i's variance explained by the other predictors; computed as the
    diagonal of the inverse of the predictors' correlation matrix. 1 means
    uncorrelated with the others; above ~5-10, the coefficient k_i of a
    multiple regression is poorly determined.

    Args:
        - X (xr.DataArray): predictors, dims (member, year, time, predictor_dim)
        - predictor_dim (str): name of X's predictor dim

    Returns:
        - vif (xr.DataArray): dims (year, month, predictor_dim)
    """

    ## one set of VIFs per window and calendar month, dims (month, year, predictor)
    vif_list = []
    for month in range(1, 13):

        ## samples of this month, dims (year, s, predictor)
        X_m = stack_month(X, month).transpose("year", "s", predictor_dim).values

        ## in each window: correlation matrix of the predictors (over samples),
        ## then the diagonal of its inverse
        vif_m = []
        for X_y in X_m:
            corr = np.corrcoef(X_y, rowvar=False)
            vif_m.append(np.diag(np.linalg.inv(corr)))
        vif_list.append(np.stack(vif_m))

    ## label: windows, months (1-12), predictors
    vif = xr.DataArray(
        np.stack(vif_list, axis=1),
        coords={
            "year": X.year.values,
            "month": np.arange(1, 13),
            predictor_dim: X[predictor_dim].values,
        },
        dims=["year", "month", predictor_dim],
    )

    return vif


def regress_samples(X, y, sample_dim="s", predictor_dim="predictor"):
    """
    Multiple linear regression without intercept, y = sum_i k_i X_i, by least
    squares over sample_dim, separately for every value of the other dims (e.g.
    one regression per grid point). Meant for data already centered over the
    samples, so no intercept is needed (as regress_by_month, which pools the
    samples of each window and calendar month instead).

    Args:
        - X (xr.DataArray): predictors, dims (sample_dim, predictor_dim, ...),
          any order; the other dims (e.g. latitude, longitude) must be y's
        - y (xr.DataArray): response, dims (sample_dim, ...)
        - sample_dim (str): dim summed over in the least squares
        - predictor_dim (str): name of X's predictor dim

    Returns:
        - coef (xr.DataArray): coefficients k_i, dims (..., predictor_dim)
        - r2 (xr.DataArray): fraction of y's sum of squares explained (y is
          centered, so this is the usual R^2), dims (...)

    Raises:
        - ValueError: if X's and y's sample coordinates differ (xr.align with
          join="exact"), so the samples can't be paired by position
    """

    ## the samples must be the same, in the same order
    X, y = xr.align(X, y, join="exact")

    ## the other dims, in y's order; X arranged as (..., sample, predictor)
    batch_dims = []
    for d in y.dims:
        if d != sample_dim:
            batch_dims.append(d)

    ## as numpy arrays, samples (and predictors) last
    X_v = X.transpose(*batch_dims, sample_dim, predictor_dim).values
    y_v = y.transpose(*batch_dims, sample_dim).values

    ## least-squares coefficients for each batch, dims (..., predictor)
    coef_v = np.einsum("...ps,...s->...p", np.linalg.pinv(X_v), y_v)

    ## fitted values and the fraction of the sum of squares they explain
    y_fit = np.einsum("...sp,...p->...s", X_v, coef_v)
    ss_res = ((y_v - y_fit) ** 2).sum(axis=-1)
    ss_tot = (y_v**2).sum(axis=-1)

    ## label: y's other dims (with their coordinates), then the predictors
    coords = dict()
    for d in batch_dims:
        if d in y.coords:
            coords[d] = y[d].values

    ## coefficients and R^2 as labelled arrays
    coef = xr.DataArray(
        coef_v,
        coords=dict(**coords, **{predictor_dim: X[predictor_dim].values}),
        dims=[*batch_dims, predictor_dim],
    )
    r2 = xr.DataArray(1 - ss_res / ss_tot, coords=coords, dims=batch_dims)

    return coef, r2


def get_vif_samples(X, sample_dim="s", predictor_dim="predictor"):
    """
    Variance inflation factor of each predictor over sample_dim, separately for
    every value of the other dims (e.g. one set per grid point): the diagonal of
    the inverse of the predictors' correlation matrix, as get_vif_by_month.

    Args:
        - X (xr.DataArray): predictors, dims (sample_dim, predictor_dim, ...),
          any order
        - sample_dim (str): dim the correlations are computed over
        - predictor_dim (str): name of X's predictor dim

    Returns:
        - vif (xr.DataArray): dims (..., predictor_dim); NaN for every
          predictor at a point where one of them is constant over the samples
    """

    ## the other dims, in X's order; X arranged as (..., sample, predictor)
    batch_dims = []
    for d in X.dims:
        if d not in [sample_dim, predictor_dim]:
            batch_dims.append(d)

    ## as a numpy array, samples and predictors last
    X_v = X.transpose(*batch_dims, sample_dim, predictor_dim).values

    ## standardize each predictor over the samples; a constant predictor (zero
    ## standard deviation, e.g. low cloud where the surface is above 700 hPa)
    ## gives NaN, which the inverse passes on to all of that point's VIFs
    with np.errstate(invalid="ignore", divide="ignore"):
        X_v = X_v - X_v.mean(axis=-2, keepdims=True)
        X_v = X_v / X_v.std(axis=-2, keepdims=True)

        ## correlation matrices, dims (..., predictor, predictor)
        corr = np.einsum("...sp,...sq->...pq", X_v, X_v) / X_v.shape[-2]

        ## diagonal of each inverse, dims (..., predictor)
        vif_v = np.diagonal(np.linalg.inv(corr), axis1=-2, axis2=-1)

    ## label: X's other dims, then the predictors
    coords = dict()
    for d in batch_dims:
        if d in X.coords:
            coords[d] = X[d].values

    ## as a labelled array
    vif = xr.DataArray(
        vif_v,
        coords=dict(**coords, **{predictor_dim: X[predictor_dim].values}),
        dims=[*batch_dims, predictor_dim],
    )

    return vif


def get_common_mode(M, H, dims):
    """
    Split two fields into their common mode and the remainder: the first and
    second principal components of their correlation matrix. Used for mid and
    high cloud, whose covarying part C should follow deep convection (deep
    convective cloud fills both layers), while the remainder D holds high cloud
    without mid cloud beneath (e.g. cirrus) against mid cloud without high cloud
    above (e.g. congestus, altostratus).

    With each field scaled by its standard deviation over dims, the principal
    components of two variables are always the scaled sum and difference:
    C = (M/σ_M + H/σ_H)/√2, D = (H/σ_H - M/σ_M)/√2. C and D are uncorrelated
    over dims, and C explains a fraction (1 + r)/2 of the scaled variance, r the
    correlation of M and H. Pass every dim the weights should be fixed over (e.g.
    the windows as well as the samples), so C means the same thing over time.

    Args:
        - M (xr.DataArray): first field (e.g. mid cloud anomaly, %)
        - H (xr.DataArray): second field, same dims as M (e.g. high cloud)
        - dims (list of str): dims the standard deviations and the correlation
          are computed over; the other dims (e.g. latitude, longitude) get their
          own weights

    Returns:
        - C (xr.DataArray): common mode, in units of standard deviation, same
          dims as M
        - D (xr.DataArray): remainder, positive where H exceeds M (scaled), same
          dims as M
        - stats (xr.Dataset): "sigma_M", "sigma_H" (units of M, H), "corr" (r)
          and "frac_C" ((1 + r)/2), over the other dims
    """

    ## standard deviations over dims (about the mean over dims)
    sigma_M = M.std(dims)
    sigma_H = H.std(dims)

    ## each field scaled to unit standard deviation
    M_s = M / sigma_M
    H_s = H / sigma_H

    ## correlation of the two fields over dims
    corr = xr.corr(M, H, dim=dims)

    ## first principal component: the scaled sum (common mode)
    C = (M_s + H_s) / np.sqrt(2)

    ## second principal component: the scaled difference (remainder)
    D = (H_s - M_s) / np.sqrt(2)

    ## the weights and how much of the scaled variance the common mode explains
    stats = xr.Dataset(
        dict(sigma_M=sigma_M, sigma_H=sigma_H, corr=corr, frac_C=(1 + corr) / 2)
    )

    return C, D, stats


def center_samples(x, sample_dim="s"):
    """
    Remove the mean over the samples (e.g. the members and years of one window
    and calendar month), separately for every value of the other dims (e.g. at
    each grid point).

    Args:
        - x (xr.DataArray): dims (sample_dim, ...)
        - sample_dim (str): dim of the samples

    Returns:
        - x_c (xr.DataArray): x minus its mean over sample_dim, same dims
    """

    ## mean over the samples, removed
    x_c = x - x.mean(sample_dim)

    return x_c


def get_cubic_pinv(T, sample_dim="s", params=("T1", "T2", "T3")):
    """
    Pseudo-inverse of the predictors T, T^2, T^3 of the cubic fit without
    intercept (as src.ro.fit_alpha), for one set of samples (e.g. one window and
    calendar month). Applied to any x on the same samples, it gives x's cubic
    fit coefficients, at every point at once (the predictors are the same).

    Args:
        - T (xr.DataArray): T on the samples, dims (sample_dim,)
        - sample_dim (str): dim of the samples
        - params (tuple of str): labels of the coefficients (src.ro.R_PARAMS;
          not imported, since src.ro imports this module)

    Returns:
        - P (xr.DataArray): dims (param, sample_dim); xr.dot(P, x,
          dim=sample_dim) gives the coefficients of x
    """

    ## predictors T, T^2, T^3, dims (sample, param)
    powers = []
    for i in range(1, len(params) + 1):
        powers.append(T.values**i)
    X = np.stack(powers, axis=-1)

    ## pseudo-inverse, dims (param, sample), labelled like T
    P = xr.DataArray(
        np.linalg.pinv(X),
        coords={"param": list(params), sample_dim: T[sample_dim].values},
        dims=["param", sample_dim],
    )

    return P


def split_parts(
    predictors,
    y,
    part_names,
    predictor_names,
    pooled=False,
    sample_dim="s",
    grid_dims=("latitude", "longitude"),
):
    """
    Regress -y on a model's predictors (least squares without intercept, data
    centered over the samples) and split y into parts: each part is the sum of
    its predictors' terms, y = -sum_j k_j X_j + residual. Used for the cloud
    shortwave effect Q* and cloud fraction predictors, where k > 0 means
    shortwave blocked per unit of cloud.

    Args:
        - predictors (dict): name -> (xr.DataArray, part name); the arrays have
          y's dims, (sample_dim, ...) (e.g. a grid, or none for region averages)
        - y (xr.DataArray): response, centered over sample_dim, dims
          (sample_dim, ...)
        - part_names (list of str): every part label of the output, in order;
          "resid" (y minus the other parts) is added if missing; a label no
          predictor has gets NaN
        - predictor_names (list of str): every predictor label of the output
          (e.g. those of all models compared), NaN where this model has none
        - pooled (bool): if True, one set of coefficients for all points (the
          samples of every grid point pooled); if False, one set per point
        - sample_dim (str): dim of the samples
        - grid_dims (tuple of str): dims pooled with the samples if pooled

    Returns:
        - parts (xr.DataArray): y's parts, dims (part, sample_dim, ...), part as
          part_names; they add up to y
        - k (xr.DataArray): coefficients (units of y per unit of predictor),
          dims (..., predictor) without the grid dims if pooled; predictor as
          predictor_names
        - r2 (xr.DataArray): fraction of y's sum of squares the regression
          explains, dims (...) (none if pooled)
    """

    ## the predictors' arrays, in the dict's order
    names = list(predictors)
    X_list = []
    for name in names:
        X_list.append(predictors[name][0])

    ## stacked, dims (predictor, sample, ...), labelled by name
    X = xr.concat(X_list, dim="predictor").assign_coords(predictor=names)

    ## regression of -y: on all points' samples at once, or point by point
    if pooled:
        ## pool each point's samples into one sample dim "sp"
        X_s = X.stack(sp=[sample_dim, *grid_dims])
        y_s = y.stack(sp=[sample_dim, *grid_dims])

        ## one regression over all of them
        k, r2 = regress_samples(X_s, -y_s, sample_dim="sp")
    else:
        ## one regression per point
        k, r2 = regress_samples(X, -y, sample_dim=sample_dim)

    ## each predictor's term k_j X_j (y = minus the sum of the terms)
    terms = -(X * k)

    ## sum the terms of each part
    parts = xr.Dataset()
    for name in names:
        part = predictors[name][1]
        if part in parts:
            parts[part] = parts[part] + terms.sel(predictor=name, drop=True)
        else:
            parts[part] = terms.sel(predictor=name, drop=True)

    ## residual: y minus the sum of the parts
    recon = parts.to_dataarray(dim="part").sum("part")
    parts["resid"] = y - recon

    ## the residual label, if the caller's list lacks it
    labels = list(part_names)
    if "resid" not in labels:
        labels.append("resid")

    ## every part and predictor label, NaN where the model has none
    parts = parts.to_dataarray(dim="part").reindex(part=labels)
    k = k.reindex(predictor=list(predictor_names))

    return parts, k, r2


def get_leading_eof(x, sample_dims=("member", "time")):
    """
    Leading EOF of a field, with sqrt(cos(latitude)) weights, by SVD.

    Grid points with any missing value (land) are left out of the SVD. The
    sign of the PC is arbitrary: the caller chooses it (e.g. from the
    regression pattern).

    Args:
        - x (xr.DataArray): anomalies, dims sample_dims + (latitude, longitude)
        - sample_dims (tuple of str): dimensions pooled as samples

    Returns:
        - pc (xr.DataArray): the standardized principal component (mean 0,
          standard deviation 1 over the samples), dims sample_dims
        - frac_var (float): fraction of the weighted variance explained by the
          leading EOF
    """

    ## samples x space, samples first
    x_2d = x.stack(sample=list(sample_dims), space=["latitude", "longitude"])
    x_2d = x_2d.transpose("sample", "space")

    ## grid points with a value in every sample (ocean)
    is_ocean = np.isfinite(x_2d).all("sample").values

    ## remove each grid point's mean over the samples
    X = x_2d.values[:, is_ocean]
    X = X - X.mean(axis=0)

    ## weights: sqrt(cos(latitude)), so each point counts by its area
    lat = x_2d["latitude"].values[is_ocean]
    w = np.sqrt(np.cos(np.deg2rad(lat)))

    ## SVD of the weighted data; the first column of U is the leading PC's shape
    U, S, _ = np.linalg.svd(X * w, full_matrices=False)

    ## standardized PC (mean 0, standard deviation 1)
    pc_values = U[:, 0] * S[0]
    pc_values = (pc_values - pc_values.mean()) / pc_values.std()

    ## back to the sample dims: reuse one grid point's coordinates, then unstack
    pc = x_2d.isel(space=0, drop=True).copy(data=pc_values).unstack("sample")
    pc = pc.rename("pc")

    ## fraction of the weighted variance explained by the leading EOF
    frac_var = float(S[0] ** 2 / np.sum(S**2))

    return pc, frac_var


def get_fit_stats(x, y):
    """
    Correlation, least-squares slope and intercept of y on x, pooling all points.

    Args:
        - x (np.ndarray): predictor values, 1-D
        - y (np.ndarray): predicted values, 1-D, same length as x

    Returns:
        - r (float): Pearson correlation of x and y
        - slope (float): least-squares slope of y on x (units of y per unit of x)
        - intercept (float): least-squares intercept (units of y)
    """

    ## departures from the means
    x_dev = x - x.mean()
    y_dev = y - y.mean()

    ## slope = cov(x, y) / var(x); the line passes through the means
    slope = np.sum(x_dev * y_dev) / np.sum(x_dev**2)
    intercept = y.mean() - slope * x.mean()

    ## correlation = cov(x, y) / (std(x) std(y))
    r = np.sum(x_dev * y_dev) / np.sqrt(np.sum(x_dev**2) * np.sum(y_dev**2))

    return r, slope, intercept


def get_binned_means(x, y, bins, min_count=20):
    """
    Mean of y in bins of x, for bins with enough points.

    Args:
        - x (np.ndarray): values that are binned, 1-D
        - y (np.ndarray): values averaged in each bin, 1-D, same length as x
        - bins (np.ndarray): bin edges, 1-D
        - min_count (int): fewest points in a bin for its mean to be kept

    Returns:
        - centres (np.ndarray): centres of the bins kept
        - means (np.ndarray): mean of y in each bin kept
    """

    ## bin index of each point (1 = first bin; 0 and len(bins) are outside)
    idx = np.digitize(x, bins)

    ## mean of y in each bin with at least min_count points
    centres = []
    means = []
    for i in range(1, len(bins)):
        in_bin = idx == i
        if in_bin.sum() >= min_count:
            centres.append(0.5 * (bins[i - 1] + bins[i]))
            means.append(y[in_bin].mean())

    return np.array(centres), np.array(means)


def get_centered_tendency(x):
    """
    Time tendency of monthly data by centered differences, (x[t+1] - x[t-1]) / 2,
    as in the RO fits with centered differences; the first and last months are
    NaN.

    Args:
        - x (xr.DataArray): monthly data with a "time" dimension

    Returns:
        - dxdt (xr.DataArray): tendency, units of x per month, same dims as x
    """

    ## next month minus previous month, over the two months between them
    dxdt = (x.shift(time=-1) - x.shift(time=1)) / 2

    return dxdt
