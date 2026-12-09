"""
Checks of Tuckman & Yang (2026)'s lag-linear model of ENSO strength against CESM2
(historical + SSP3-7.0, 100 members), with their metric (#14).

Tuckman & Yang (arXiv:2603.03458, "The Rise and Fall of ENSO in a Warming World")
predict the change in ENSO strength from global-mean SST alone:
    dM(t) = a dG(t) + b dG(t - lag),
with a > 0, b < 0 (their CESM2 SSP3-7.0 fit: a = 0.247, b = -0.307, lag = 27.2 yr;
Extended Data Table 2). dG(t) - dG(t - lag) stands for the upper-ocean
stratification (surface warming minus the lagged warming of the subsurface).

Checks:
    1. Peak timing, two ways.
       a. Our criterion (not in their paper): differentiating the model, dM/dt
          changes sign when G'(t) / G'(t - lag) = -b/a (1.24). Does this ratio fall
          below 1.24 when CESM2's ENSO strength peaks? The ratio of derivatives is
          noisy: G' is near zero before ~1975, and each volcanic eruption becomes two
          steps in the 20-year moving mean.
       b. Their analytic route ("Solving for Peak ENSO Magnitude", eqs. 8-10): fit
          dG(t) = c + (dT_inf / 2) [1 + erf((t - t0) / tau_W)]. Their transient
          component, -b [dG(t) - dG(t - lag)], then peaks at t0 + lag / 2; the full
          model peaks earlier when a + b < 0 (found here numerically from the
          fitted curve). The offset c is ours: dG is relative to 1960-1980, not to
          preindustrial.
    2. Stratification. Does CESM2's Nino 3 stratification follow the proxy
       dG(t) - dG(t - lag)?
    3. Their chain of proportionalities (Supplementary Text 3, eqs. 11-13), link by
       link. Stratification is the East Pacific surface minus subsurface
       temperature (over the box depth), with
           EP surface warming    = m3 dG(t)
           subtropical warming   = m4 dG(t)
           EP subsurface warming = m2 (subtropical warming)(t - lag),
       so the stratification change is m3 dG(t) - m2 m4 dG(t - lag): the weighted
       proxy, with no free scale factor. The m's are regressions (through the
       origin, over FIT_YEARS) on CESM2's ensemble means, as in their Fig. S.11.
       Their text does not define the subsurface depth or the subtropical region;
       ours: EP surface = Nino 3 SST; EP subsurface = Nino 3 (210-270E, 5S-5N)
       mean over 50-80 m (centred at 65 m, the deepest layer available; their box
       is the top ~80 m); subtropical = Pacific SST over 15-30 deg in both
       hemispheres, 130E-280E (poleward of their downwelling latitude, ~16 deg).
       All are annual means, 20-year causal moving means, relative to 1960-1980.

Their metric, as described in their methods (main text eq. 1 and the "Comprehensive
Models" section):
    - East Pacific temperature: Nino 3 SST (tos, 210-270E, 5S-5N).
    - Anomaly T' = T - (20-year causal moving mean) - (mean seasonal cycle), per member.
    - dM = (std of T') / (std in 1960-1980) - 1, smoothed with a 20-year causal moving
      mean.
    - dG: global-mean SST, 20-year moving mean, minus its 1960-1980 value.
    Choices of ours where their text is not specific: the seasonal cycle is the
    mean over each member's whole record (after removing the moving mean); the
    variance for a year is taken over that year's 12 months and all members, about
    their mean. Removing that mean matters: the causal moving mean lags the forced
    warming, so T' keeps a forced part (0.4-0.5 K in Nino 3 after 2040), which would
    otherwise count as variance and push the peak from ~2040 to ~2070. Also,
    "1960-1980" is the 21 years 1960-1980 inclusive; the moving means of dG are also
    causal.

Stratification: Nino 3 (210-270E) dT/dz across 50 m, i.e. (mean over 0-50 m minus
mean over 50-80 m) / 50 m, as in fig_scripts/cesm2-meanstate.py panel (e); ensemble
mean, annual means, 20-year causal moving mean.

For reference, panel (a) also shows the metric used in the rest of this repo:
std of Nino 3.4 SST anomalies (ensemble mean removed), pooled over members in
centred 40-year windows.

Inputs: DATA_FP/cesm/{Th_emean.nc, Th_anom.nc, Th_3D.nc} and the CESM2-LE tos files
(MMLEA archive, regridded to 2.5 deg). Global-mean, subtropical and tropical SST are
cached in CACHE_FP/tuckman_yang/sst_indices.nc (reading the 100 tos files takes
~10 min).

Outputs, in SAVE_FP/tuckman_yang/: tuckman_yang_checks.png/pdf (checks 1-2),
tuckman_yang_proxy.png/pdf (check 3), tuckman_yang_overlay.png/pdf (subtropical
SST, tropical Pacific SST and the Nino 3 subsurface overlaid, and subsurface minus
tropical surface), and the key numbers printed.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; submit as a PBS
job the first time, to build the cache):
    python explore/tuckman_yang_checks.py
"""

import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
import scipy.special
import xarray as xr

import src.data
import src.plot

## Tuckman & Yang's CESM2 SSP3-7.0 fit (Extended Data Table 2): coefficients on
## dG(t) and dG(t - lag) (per K), and the lag (years)
A_TY = 0.247
B_TY = -0.307
LAG_TY = 27.2

## length (years) of the causal moving means
SMOOTH_YEARS = 20

## reference period (years, inclusive) for dM and dG
REF_YEARS = slice(1960, 1980)

## fit period (years) for the least-squares refit of a and b
FIT_YEARS = slice(1880, 2100)

## Nino 3 longitudes (deg E), for the stratification
NINO3_LONS = slice(210, 270)

## folder of the CESM2-LE SST files (regridded tos, one file per member, 1850-2100)
TOS_FP = pathlib.Path(
    "/glade/campaign/collections/rda/data/d651039/cesm2_lens/Omon/tos"
)

## subtropical Pacific for check 3: latitude band (deg, both hemispheres) and
## longitudes (deg E)
SUBTROP_LATS = (15, 30)
SUBTROP_LONS = slice(130, 280)

## tropical Pacific for figure 3, as in Tuckman & Yang's Extended Data Fig. 2b:
## latitudes and longitudes (deg E)
TROP_LATS = slice(-5, 5)
TROP_LONS = slice(130, 290)

## output folder under SAVE_FP, and cache subfolder under CACHE_FP
SUBDIR = "tuckman_yang"

## window (months) for the reference metric in panel (a)
WINDOW_SIZE = 480

## years over which the error-function trajectory is evaluated (beyond 2100, so
## the model's peak can be found even if it falls after the record ends)
ERF_YEARS = np.arange(1850, 2401)


def load_sst_indices():
    """
    Global-mean, subtropical-Pacific and tropical-Pacific SST of every member
    (area-weighted means of tos over ocean points), cached on scratch.

    Returns:
        - sst_idx (xr.Dataset): "global_sst", "subtrop_sst" and "trop_sst" (deg C),
          each with dims (member, time), monthly
    """

    ## cached file
    cache_fp = src.data.get_cache_fp(SUBDIR, "sst_indices.nc")

    if cache_fp.is_file():

        ## read the cache
        sst_idx = xr.open_dataset(cache_fp)

    else:

        ## one file per member, sorted as in preprocess/preprocess_cesm.py
        files = sorted(TOS_FP.glob("*.nc"))

        ## loop over members, keeping the three means of each
        means = []
        for f in files:

            ## SST (deg C), dims (time, lat, lon); land points are NaN
            tos = xr.open_dataset(f)["tos"].squeeze(drop=True)

            ## area weights on the regular grid: cos(latitude); xarray's
            ## weighted mean skips the NaN (land) points
            weights = np.cos(np.deg2rad(tos["lat"]))

            ## global mean
            global_sst = tos.weighted(weights).mean(["lat", "lon"])

            ## subtropical Pacific: points in either hemisphere's latitude band
            abs_lat = np.abs(tos["lat"])
            in_band = (abs_lat >= SUBTROP_LATS[0]) & (abs_lat <= SUBTROP_LATS[1])

            ## keep the band within the Pacific longitudes, then average
            subtrop = tos.sel(lon=SUBTROP_LONS).where(in_band)
            subtrop_sst = subtrop.weighted(weights).mean(["lat", "lon"])

            ## tropical Pacific box
            trop = tos.sel(lat=TROP_LATS, lon=TROP_LONS)
            trop_sst = trop.weighted(weights).mean(["lat", "lon"])

            ## load now, so the file can be closed
            member_means = xr.Dataset(
                dict(global_sst=global_sst, subtrop_sst=subtrop_sst, trop_sst=trop_sst)
            )
            means.append(member_means.load())

        ## stack members along a new dimension
        sst_idx = xr.concat(means, dim="member")
        sst_idx = sst_idx.assign_coords(member=np.arange(len(files)))

        ## save the cache
        sst_idx.to_netcdf(cache_fp)

    return sst_idx


def causal_mean(x, n=SMOOTH_YEARS):
    """
    Causal (trailing) n-year moving mean of an annual series: the value at year t is
    the mean over years t - n + 1 to t.

    Args:
        - x (xr.DataArray): annual series, dim "year"
        - n (int): window length (years)

    Returns:
        - xm (xr.DataArray): smoothed series (NaN for the first n - 1 years)
    """

    ## trailing window: xarray's rolling mean is right-aligned when center=False
    xm = x.rolling(year=n, center=False).mean()

    return xm


def shift_years(x, lag):
    """
    Value of an annual series at year t - lag, for a non-integer lag (linear
    interpolation); NaN before the record starts.

    Args:
        - x (xr.DataArray): annual series, dim "year"
        - lag (float): lag (years)

    Returns:
        - x_lag (xr.DataArray): x(t - lag), on x's years
    """

    ## interpolate the series at the lagged years
    lagged_years = x["year"].values - lag
    vals = x.interp(year=lagged_years).values

    ## put it back on the original years
    x_lag = xr.DataArray(vals, coords=dict(year=x["year"]), dims="year")

    return x_lag


def get_ty_enso_strength(T):
    """
    Tuckman & Yang's change in ENSO strength, dM (main text eq. 1), from monthly
    Nino 3 SST.

    Args:
        - T (xr.DataArray): Nino 3 SST (deg C), dims (member, time), monthly

    Returns:
        - dM (xr.DataArray): fractional change in std from 1960-1980, smoothed with
          a 20-year causal moving mean, dim "year"
    """

    ## 20-year (240-month) causal moving mean, per member
    T_bar = T.rolling(time=12 * SMOOTH_YEARS, center=False).mean()

    ## remove it, then the mean seasonal cycle of what is left (per member)
    resid = T - T_bar
    T_prime = resid.groupby("time.month") - resid.groupby("time.month").mean()

    ## remove each year's mean over its months and all members: the forced
    ## warming the trailing moving mean has not caught up with yet
    by_year = T_prime.groupby("time.year")
    T_prime = by_year - by_year.mean(["time", "member"])

    ## variance by year: mean of T'^2 over the year's months and all members
    var = (T_prime**2).groupby("time.year").mean(["time", "member"])

    ## the first 20 years have no moving mean yet
    var = var.where(var["year"] >= T["time.year"].values[0] + SMOOTH_YEARS)

    ## std, relative to the reference period
    std = np.sqrt(var)
    dM_raw = std / std.sel(year=REF_YEARS).mean() - 1

    ## smooth with a 20-year causal moving mean
    dM = causal_mean(dM_raw)

    return dM


def get_window_std(anom, window_size=WINDOW_SIZE):
    """
    Reference metric: std of anomalies pooled over members and a centred window, as a
    fractional change from the first window.

    Args:
        - anom (xr.DataArray): anomalies (K), dims (member, time), monthly
        - window_size (int): window length (months)

    Returns:
        - dsig (xr.DataArray): fractional change in std, dim "year" (window centre)
    """

    ## calendar year of each month
    years = anom["time.year"].values

    ## window centres, so every window lies inside the record
    half = window_size // 24
    centres = np.arange(years[0] + half, years[-1] + 2 - half)

    ## std of each window
    stds = []
    for c in centres:
        ## months in the window [c - half, c + half)
        in_window = (years >= c - half) & (years < c + half)
        stds.append(float(anom.isel(time=in_window).std()))

    ## fractional change from the first window
    sig = xr.DataArray(stds, coords=dict(year=centres), dims="year")
    dsig = sig / sig.isel(year=0) - 1

    return dsig


def get_nino3_subsurface():
    """
    Nino 3 temperature over 50-80 m (5S-5N, 210-270E), ensemble mean, annual means.

    Returns:
        - T_sub (xr.DataArray): temperature (deg C), dim "year"
    """

    ## mean temperature over the top 50 m and 80 m (deg C), Nino 3 longitudes,
    ## ensemble mean
    th = xr.open_dataset(pathlib.Path(os.environ["DATA_FP"], "cesm", "Th_3D.nc"))
    th = th[["T_50", "T_80"]].sel(longitude=NINO3_LONS).mean(["longitude", "member"])

    ## mean over 50-80 m from the two layer means (10 m levels)
    T_sub = (80 * th["T_80"] - 50 * th["T_50"]) / 30

    ## annual means
    T_sub = T_sub.groupby("time.year").mean()

    return T_sub


def regress_through_origin(y, x):
    """
    Slope of y on x through the origin, over FIT_YEARS, and the fit's R^2.

    Args:
        - y (xr.DataArray): predictand, dim "year"
        - x (xr.DataArray): predictor, dim "year"

    Returns:
        - m (float): slope (units of y per unit of x)
        - r2 (float): R^2 of y against m x (about y's mean)
    """

    ## common years without NaNs
    pair = xr.merge([y.rename("y"), x.rename("x")]).sel(year=FIT_YEARS)
    pair = pair.dropna("year")

    ## least-squares slope through the origin
    m = float((pair["x"] * pair["y"]).sum() / (pair["x"] ** 2).sum())

    ## R^2 of the fit
    resid = pair["y"] - m * pair["x"]
    r2 = 1 - float((resid**2).sum() / ((pair["y"] - pair["y"].mean()) ** 2).sum())

    return m, r2


def get_change(x):
    """
    20-year causal moving mean of an annual series, minus its 1960-1980 mean.

    Args:
        - x (xr.DataArray): annual series, dim "year"

    Returns:
        - dx (xr.DataArray): smoothed change, dim "year"
    """

    ## smooth, then subtract the reference-period mean
    xm = causal_mean(x)
    dx = xm - xm.sel(year=REF_YEARS).mean()

    return dx


def get_nino3_dTdz():
    """
    Nino 3 stratification across 50 m, ensemble mean, as annual means.

    Returns:
        - dTdz (xr.DataArray): (mean over 0-50 m minus mean over 50-80 m) / 50 m (K/m),
          dim "year"
    """

    ## mean temperature over the top 50 m and 80 m (deg C), Nino 3 longitudes,
    ## ensemble mean
    th = xr.open_dataset(pathlib.Path(os.environ["DATA_FP"], "cesm", "Th_3D.nc"))
    th = th[["T_50", "T_80"]].sel(longitude=NINO3_LONS).mean(["longitude", "member"])

    ## mean over 50-80 m, from the two layer means (the model's levels are 10 m
    ## thick here, so thickness weights are exact)
    T_sub = (80 * th["T_80"] - 50 * th["T_50"]) / 30

    ## gradient; positive when the top 50 m is warmer than the layer below
    dTdz = (th["T_50"] - T_sub) / 50

    ## annual means
    dTdz = dTdz.groupby("time.year").mean()

    return dTdz


def erf_trajectory(t, c, dT_inf, t0, tau):
    """
    Tuckman & Yang's idealized warming trajectory (their eq. 8), plus an offset.

    Args:
        - t (np.ndarray): years
        - c (float): offset (K), the value long before the warming
        - dT_inf (float): warming amplitude (K)
        - t0 (float): year of the fastest warming
        - tau (float): warming timescale (years)

    Returns:
        - dG (np.ndarray): warming (K) at the years t
    """

    ## offset plus a smooth step of height dT_inf centred on t0
    dG = c + 0.5 * dT_inf * (1 + scipy.special.erf((t - t0) / tau))

    return dG


def fit_erf(dG):
    """
    Least-squares fit of the error-function trajectory to the warming.

    Args:
        - dG (xr.DataArray): warming (K), dim "year"

    Returns:
        - params (tuple of float): (c, dT_inf, t0, tau), as in erf_trajectory
    """

    ## years with data (the causal moving mean is NaN for the first years)
    dG = dG.dropna("year")

    ## first guess: no offset, 5 K of warming, fastest in 2100, over a century
    guess = [0.0, 5.0, 2100.0, 100.0]

    ## fit
    params, _ = scipy.optimize.curve_fit(
        erf_trajectory, dG["year"].values, dG.values, p0=guess, maxfev=20000
    )

    return tuple(float(p) for p in params)


def get_lag_linear_peak(a, b, erf_params, lag):
    """
    Year in which the lag-linear model peaks when the warming follows the fitted
    error-function trajectory (found numerically, on ERF_YEARS).

    Args:
        - a (float): coefficient on dG(t) (per K)
        - b (float): coefficient on dG(t - lag) (per K)
        - erf_params (tuple of float): (c, dT_inf, t0, tau), from fit_erf
        - lag (float): lag (years)

    Returns:
        - peak_year (int): year of the model's maximum
        - dM (np.ndarray): the model's ENSO strength on ERF_YEARS
    """

    ## warming now and lag years earlier, on the smooth trajectory
    dG_now = erf_trajectory(ERF_YEARS, *erf_params)
    dG_lag = erf_trajectory(ERF_YEARS - lag, *erf_params)

    ## the model, and the year of its maximum
    dM = a * dG_now + b * dG_lag
    peak_year = int(ERF_YEARS[np.argmax(dM)])

    return peak_year, dM


def fit_lag_linear(dM, dG, lag):
    """
    Least-squares fit of dM(t) = a dG(t) + b dG(t - lag) (no intercept), over
    FIT_YEARS.

    Args:
        - dM (xr.DataArray): change in ENSO strength, dim "year"
        - dG (xr.DataArray): change in global-mean SST (K), dim "year"
        - lag (float): lag (years)

    Returns:
        - coefs (tuple of float): (a, b), per K
        - r2 (float): coefficient of determination of the fit
    """

    ## predictors and target on common years, without NaNs
    X = xr.merge(
        [
            dM.rename("y"),
            dG.rename("x0"),
            shift_years(dG, lag).rename("x1"),
        ]
    )
    X = X.sel(year=FIT_YEARS).dropna("year")

    ## least squares without intercept (dM and dG are both ~0 in 1960-1980)
    design = np.stack([X["x0"].values, X["x1"].values], axis=1)
    coefs, _, _, _ = np.linalg.lstsq(design, X["y"].values, rcond=None)

    ## R^2 of the fit
    resid = X["y"].values - design @ coefs
    r2 = 1 - (resid**2).sum() / ((X["y"].values - X["y"].values.mean()) ** 2).sum()

    return (float(coefs[0]), float(coefs[1])), float(r2)


if __name__ == "__main__":

    ## ---- data ----
    data_fp = pathlib.Path(os.environ["DATA_FP"], "cesm")

    ## Nino 3 and 3.4 SST: the ensemble mean plus each member's anomaly from it
    ## (deg C), dims (member, time)
    emean = xr.open_dataset(data_fp / "Th_emean.nc")
    anom = xr.open_dataset(data_fp / "Th_anom.nc")
    T3 = emean["T_3"] + anom["T_3"]

    ## global-mean SST, ensemble mean, annual means (deg C)
    sst_idx = load_sst_indices().mean("member").groupby("time.year").mean()
    gsst = sst_idx["global_sst"]

    ## dG: 20-year causal moving mean, relative to the reference period (K)
    G = causal_mean(gsst)
    dG = G - G.sel(year=REF_YEARS).mean()

    ## ---- ENSO strength ----
    ## Tuckman & Yang's metric
    dM = get_ty_enso_strength(T3)

    ## this repo's metric, for reference (Nino 3.4, ensemble mean removed)
    dsig40 = get_window_std(anom["T_34"])

    ## lag-linear model with their CESM2 coefficients
    dM_ty = A_TY * dG + B_TY * shift_years(dG, LAG_TY)

    ## lag-linear model refitted to dM here, with their lag
    (a_fit, b_fit), r2_fit = fit_lag_linear(dM, dG, LAG_TY)
    dM_fit = a_fit * dG + b_fit * shift_years(dG, LAG_TY)

    ## R^2 of their coefficients on dM here, over the same years
    both = xr.merge([dM.rename("y"), dM_ty.rename("p")]).sel(year=FIT_YEARS)
    both = both.dropna("year")
    resid_ty = both["y"] - both["p"]
    r2_ty = 1 - float((resid_ty**2).sum() / ((both["y"] - both["y"].mean()) ** 2).sum())

    ## ---- check 1: warming-rate ratio ----
    ## warming rate (K/yr) of the smoothed series, and its ratio to the rate lag
    ## years earlier
    dGdt = dG.differentiate("year")
    ratio = dGdt / shift_years(dGdt, LAG_TY)

    ## ---- check 1b: their analytic route, with an error-function fit ----
    ## fit the trajectory to the smoothed warming (the same series the model uses)
    erf_params = fit_erf(dG)
    c_erf, dT_inf, t0, tau_w = erf_params
    dG_erf = erf_trajectory(ERF_YEARS, *erf_params)

    ## their transient component peaks half a lag after the fastest warming
    peak_transient = t0 + LAG_TY / 2

    ## the full model's peak on the fitted trajectory, for both sets of coefficients
    peak_ty, _ = get_lag_linear_peak(A_TY, B_TY, erf_params, LAG_TY)
    peak_fit, _ = get_lag_linear_peak(a_fit, b_fit, erf_params, LAG_TY)

    ## the ratio of warming rates on the fitted trajectory (smooth)
    dGdt_erf = np.gradient(dG_erf, ERF_YEARS)
    dGdt_erf_lag = np.interp(ERF_YEARS - LAG_TY, ERF_YEARS, dGdt_erf)
    ratio_erf = dGdt_erf / dGdt_erf_lag

    ## CESM2's peak, with their metric
    peak_cesm = int(dM.idxmax())

    ## ---- check 2: stratification ----
    ## Nino 3 dT/dz, causal moving mean, change from the reference period (K/m)
    S = causal_mean(get_nino3_dTdz())
    dS = S - S.sel(year=REF_YEARS).mean()

    ## Tuckman & Yang's proxy (K), scaled to dS by least squares over FIT_YEARS
    proxy = dG - shift_years(dG, LAG_TY)
    pair = xr.merge([dS.rename("s"), proxy.rename("p")]).sel(year=FIT_YEARS)
    pair = pair.dropna("year")
    k_proxy = float((pair["s"] * pair["p"]).sum() / (pair["p"] ** 2).sum())
    r_proxy = float(np.corrcoef(pair["s"], pair["p"])[0, 1])

    ## ---- check 3: the chain of proportionalities ----

    ## EP surface (Nino 3 SST, ensemble mean), EP subsurface, subtropical SST
    dT_surf = get_change(emean["T_3"].groupby("time.year").mean())
    dT_sub = get_change(get_nino3_subsurface())
    dT_subtrop = get_change(sst_idx["subtrop_sst"])

    ## the three links (their Fig. S.11)
    m3, r2_m3 = regress_through_origin(dT_surf, dG)
    m4, r2_m4 = regress_through_origin(dT_subtrop, dG)
    dT_subtrop_lag = shift_years(dT_subtrop, LAG_TY)
    m2, r2_m2 = regress_through_origin(dT_sub, dT_subtrop_lag)

    ## stratification as surface minus subsurface (K), and the proxies
    dStrat = dT_surf - dT_sub
    proxy_w = m3 * dG - m2 * m4 * shift_years(dG, LAG_TY)
    proxy_u = dG - shift_years(dG, LAG_TY)

    ## R^2 of the weighted proxy against the stratification (no fitted scale)
    pair_w = xr.merge([dStrat.rename("s"), proxy_w.rename("p")]).sel(year=FIT_YEARS)
    pair_w = pair_w.dropna("year")
    resid_w = pair_w["s"] - pair_w["p"]
    r2_w = 1 - float(
        (resid_w**2).sum() / ((pair_w["s"] - pair_w["s"].mean()) ** 2).sum()
    )

    ## ---- key numbers ----
    print(f"peak of dM (T&Y metric, causal): {int(dM.idxmax())}")
    print(
        f"peak of the reference metric (centred 40-yr windows): {int(dsig40.idxmax())}"
    )
    print(f"peak of the lag-linear model, T&Y coefficients: {int(dM_ty.idxmax())}")
    print(f"peak of the lag-linear model, refitted: {int(dM_fit.idxmax())}")
    print(f"T&Y coefficients: R^2 = {r2_ty:.2f} on dM here")
    print(f"refit: a = {a_fit:.3f}, b = {b_fit:.3f}, -b/a = {-b_fit / a_fit:.2f}")
    print(f"refit: R^2 = {r2_fit:.2f}")
    print(
        f"erf fit: c = {c_erf:.2f} K, dT_inf = {dT_inf:.2f} K, t0 = {t0:.0f},"
        f" tau_W = {tau_w:.0f} yr"
    )
    print(f"transient component peaks at t0 + lag/2 = {peak_transient:.0f}")
    print(f"full model on the erf trajectory peaks in: T&Y {peak_ty}, refit {peak_fit}")
    print(f"m3 (EP surface on dG) = {m3:.2f}, R^2 = {r2_m3:.2f}")
    print(f"m4 (subtropical on dG) = {m4:.2f}, R^2 = {r2_m4:.2f}")
    print(f"m2 (EP subsurface on lagged subtropical) = {m2:.2f}, R^2 = {r2_m2:.2f}")
    print(f"weighted proxy: m3 = {m3:.2f}, m2 m4 = {m2 * m4:.2f}; R^2 = {r2_w:.2f}")
    for y in range(1980, 2101, 20):
        print(
            f"  {y}: surface-minus-subsurface {float(dStrat.sel(year=y)):+.2f} K,"
            f" weighted proxy {float(proxy_w.sel(year=y)):+.2f} K"
        )
    print(f"dS vs proxy: r = {r_proxy:.3f}, slope = {k_proxy * 1e3:.1f} mK/m per K")
    for y in range(1960, 2101, 10):
        print(
            f"  {y}: dM {float(dM.sel(year=y)):+.3f}  ratio {float(ratio.sel(year=y)):6.2f}"
            f"  dG {float(dG.sel(year=y)):5.2f} K  dS {float(dS.sel(year=y)) * 1e3:6.2f} mK/m"
        )

    ## ---- figure ----
    fig, axs = plt.subplots(4, 1, figsize=(6.5, 10), sharex=True)

    ## (a) ENSO strength and the lag-linear predictions
    ax = axs[0]
    ax.plot(dM["year"], dM, c="k", label="CESM2, T&Y metric (Niño 3, causal)")
    ax.plot(
        dsig40["year"],
        dsig40,
        c="gray",
        lw=1,
        label=r"CESM2, $\sigma(T_{34})$, centred 40-yr windows",
    )
    ax.plot(
        dM_ty["year"],
        dM_ty,
        c="C1",
        ls="--",
        label=f"lag-linear, T&Y coefficients ($R^2$ = {r2_ty:.2f})",
    )
    ax.plot(
        dM_fit["year"],
        dM_fit,
        c="C2",
        ls="--",
        label=f"lag-linear, refitted ($R^2$ = {r2_fit:.2f})",
    )
    ax.axhline(0, c="k", lw=0.5)
    ax.set_ylabel("ENSO strength, fractional change")
    ax.set_title("(a) ENSO strength", loc="left", fontsize=10)
    ax.legend(fontsize=7)

    ## (b) warming and its error-function fit, with the peak years
    ax = axs[1]
    ax.plot(dG["year"], dG, c="k", label=r"$\Delta G$ (global-mean SST, causal)")
    ax.plot(
        ERF_YEARS,
        dG_erf,
        c="C0",
        ls="--",
        label=rf"erf fit: $t_0$ = {t0:.0f}, $\tau_W$ = {tau_w:.0f} yr",
    )
    ax.axvline(peak_cesm, c="k", lw=1, label=f"CESM2 peak ({peak_cesm})")
    ax.axvline(
        peak_ty,
        c="C1",
        lw=1,
        ls=":",
        label=f"model peak, T&Y coefficients ({peak_ty})",
    )
    ax.axvline(
        peak_transient,
        c="C0",
        lw=1,
        ls=":",
        label=rf"$t_0 + t_{{lag}}/2$ ({peak_transient:.0f})",
    )
    ax.set_ylabel("K")
    ax.set_title("(b) Warming and the predicted peak", loc="left", fontsize=10)
    ax.legend(fontsize=7)

    ## (c) ratio of warming rates against the threshold -b/a
    ax = axs[2]
    ax.plot(ratio["year"], ratio, c="gray", lw=0.8, label=r"from $\Delta G$")
    ax.plot(ERF_YEARS, ratio_erf, c="C0", label="from the erf fit")
    ax.axhline(
        -B_TY / A_TY, c="C1", ls="--", label=rf"$-b/a$ = {-B_TY / A_TY:.2f} (T&Y)"
    )
    ax.axhline(
        -b_fit / a_fit, c="C2", ls="--", label=rf"$-b/a$ = {-b_fit / a_fit:.2f} (refit)"
    )
    ax.axhline(1, c="k", lw=0.5)
    ax.set_ylim(0, 3)
    ax.set_ylabel(r"$G'(t)\,/\,G'(t-27.2\,\mathrm{yr})$")
    ax.set_title("(c) Ratio of warming rates", loc="left", fontsize=10)
    ax.legend(fontsize=7)

    ## (d) stratification against the proxy
    ax = axs[3]
    ax.plot(
        dS["year"],
        dS * 1e3,
        c="k",
        label=r"CESM2 Niño 3 $\partial T/\partial z$ change",
    )
    ax.plot(
        proxy["year"],
        k_proxy * proxy * 1e3,
        c="C1",
        ls="--",
        label=rf"$k\,[\Delta G(t)-\Delta G(t-27.2)]$, $r$ = {r_proxy:.2f}",
    )
    ax.set_ylabel("mK/m")
    ax.set_title("(d) Stratification", loc="left", fontsize=10)
    ax.set_xlabel("year (end of the 20-yr causal window; centre for gray)")
    ax.legend(fontsize=7)
    ax.set_xlim(1870, 2100)

    ## save
    fig.tight_layout()
    src.plot.save_fig(fig, "tuckman_yang_checks", subdir=SUBDIR, png=True)

    ## ---- figure 2: the chain, link by link ----
    fig, axs = plt.subplots(4, 1, figsize=(6.5, 9), sharex=True)

    ## (a) EP surface against m3 dG
    ax = axs[0]
    ax.plot(dT_surf["year"], dT_surf, c="k", label="Niño 3 SST")
    ax.plot(
        dG["year"],
        m3 * dG,
        c="C1",
        ls="--",
        label=rf"$m_3\,\Delta G$, $m_3$ = {m3:.2f}",
    )
    ax.set_title(
        f"(a) East Pacific surface ($R^2$ = {r2_m3:.2f})", loc="left", fontsize=10
    )

    ## (b) subtropical SST against m4 dG
    ax = axs[1]
    ax.plot(dT_subtrop["year"], dT_subtrop, c="k", label="subtropical Pacific SST")
    ax.plot(
        dG["year"],
        m4 * dG,
        c="C1",
        ls="--",
        label=rf"$m_4\,\Delta G$, $m_4$ = {m4:.2f}",
    )
    ax.set_title(
        f"(b) Subtropical surface ($R^2$ = {r2_m4:.2f})", loc="left", fontsize=10
    )

    ## (c) EP subsurface against m2 times the lagged subtropical SST
    ax = axs[2]
    ax.plot(dT_sub["year"], dT_sub, c="k", label="Niño 3, 50-80 m")
    ax.plot(
        dT_subtrop_lag["year"],
        m2 * dT_subtrop_lag,
        c="C1",
        ls="--",
        label=rf"$m_2\,\times$ subtropical SST 27.2 yr earlier, $m_2$ = {m2:.2f}",
    )
    ax.set_title(
        f"(c) East Pacific subsurface ($R^2$ = {r2_m2:.2f})", loc="left", fontsize=10
    )

    ## (d) stratification against the weighted and unweighted proxies
    ax = axs[3]
    ax.plot(dStrat["year"], dStrat, c="k", label="Niño 3 SST minus 50-80 m")
    ax.plot(
        proxy_w["year"],
        proxy_w,
        c="C1",
        ls="--",
        label=rf"$m_3\Delta G(t) - m_2 m_4 \Delta G(t-27.2)$ ($R^2$ = {r2_w:.2f})",
    )
    ax.plot(
        proxy_u["year"],
        proxy_u,
        c="gray",
        lw=1,
        ls=":",
        label=r"unweighted: $\Delta G(t) - \Delta G(t-27.2)$",
    )
    ax.set_title("(d) Stratification", loc="left", fontsize=10)
    ax.set_xlabel("year (end of the 20-yr causal window)")
    ax.set_xlim(1870, 2100)

    ## shared axis labels and legends
    for ax in axs:
        ax.set_ylabel("change (K)")
        ax.axhline(0, c="k", lw=0.5)
        ax.legend(fontsize=7, loc="upper left")

    ## save
    fig.tight_layout()
    src.plot.save_fig(fig, "tuckman_yang_proxy", subdir=SUBDIR, png=True)

    ## ---- figure 3: the lag argument, curves overlaid ----

    ## tropical Pacific SST, ensemble mean, change from the reference period (K)
    dT_trop = get_change(sst_idx["trop_sst"])

    ## EP subsurface minus tropical surface (K): negative when the surface has
    ## warmed more, i.e. when stratification has increased
    dSub_minus_trop = dT_sub - dT_trop

    ## the same difference if the subsurface simply followed subtropical SST
    ## 27.2 yr earlier (no slopes)
    dLag_minus_trop = dT_subtrop_lag - dT_trop

    ## two panels: the curves, then their difference
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)

    ## (a) the three warming curves, plus the lagged subtropical curve
    ax = axs[0]
    ax.plot(dT_subtrop["year"], dT_subtrop, c="C0", label="(i) subtropical Pacific SST")
    ax.plot(dT_trop["year"], dT_trop, c="C3", label="(ii) tropical Pacific SST")
    ax.plot(dT_sub["year"], dT_sub, c="k", label="(iii) Niño 3, 50-80 m")
    ax.plot(
        dT_subtrop_lag["year"],
        dT_subtrop_lag,
        c="C0",
        ls="--",
        label="(i) 27.2 yr earlier",
    )
    ax.set_title("(a) Warming", loc="left", fontsize=10)

    ## (b) subsurface minus tropical surface, and the lagged version
    ax = axs[1]
    ax.plot(dSub_minus_trop["year"], dSub_minus_trop, c="k", label="(iii) $-$ (ii)")
    ax.plot(
        dLag_minus_trop["year"],
        dLag_minus_trop,
        c="C0",
        ls="--",
        label="(i) 27.2 yr earlier $-$ (ii)",
    )
    ax.set_title("(b) Subsurface minus tropical surface", loc="left", fontsize=10)
    ax.set_xlabel("year (end of the 20-yr causal window)")
    ax.set_xlim(1870, 2100)

    ## shared axis labels and legends
    for ax in axs:
        ax.set_ylabel("change (K)")
        ax.axhline(0, c="k", lw=0.5)
        ax.legend(fontsize=7, loc="upper left")

    ## save
    fig.tight_layout()
    src.plot.save_fig(fig, "tuckman_yang_overlay", subdir=SUBDIR, png=True)
