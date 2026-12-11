"""
Checks of src.ro_cases.get_cloud_alpha_profile (equatorial profiles of the
shortwave cloud feedback alpha* and of mid cloud's response to T), for the
default RO case ac1_alphaTc in the 2010 window, against the Niño 3 fits:
    - alpha*'s mean over Niño 3's longitudes equals get_cloud_alpha's "total"
      (the fit is linear in the flux; the two differ only in the latitude
      weights of the 5°S-5°N mean, cos(5°) > 0.996, and the box's edge
      points);
    - beta_mid's mean over Niño 3's longitudes equals the same fit of the
      Niño 3 mean mid cloud;
    - the parts add up: total = cldlow + cldmed + cldhgh + resid.
The low and mid parts are not compared with get_cloud_alpha's: k is fitted at
each longitude in the profile and once for Niño 3 there, so they differ by
design. One window only, so a bug in another window's alignment isn't caught.

Environment: the repo's envs (envs/bin/python -m pytest tests), on a Casper
node, with DATA_FP, SAVE_FP and CACHE_FP set; reads the case's saved results
and the consolidated fields (~2 minutes).
"""

import numpy as np
import pytest
import xarray as xr

import src.data
import src.ro
import src.ro_cases
import src.utils

## the case and window checked
TAG = "ac1_alphaTc"
YEAR = 2010

## Niño 3's longitudes (degrees east)
NINO3_LONS = slice(210, 270)

## tolerance of the Niño 3 comparisons, relative to the coefficients' typical
## size (the band mean isn't cos-latitude weighted, and the profile's edge
## longitudes may differ from the box's by half a grid step)
RTOL = 0.03


@pytest.fixture(scope="module")
def profile():
    """
    The profiles in the checked window.

    Returns:
        - alpha (xr.Dataset): from get_cloud_alpha_profile, dims (year, cycle,
          param, longitude)
    """

    ## one window
    alpha = src.ro_cases.get_cloud_alpha_profile(TAG, [YEAR])

    return alpha


def nino3_mean(x):
    """
    The mean over Niño 3's longitudes of a profile in the checked window.

    Args:
        - x (xr.DataArray): dims (year, cycle, param, longitude)

    Returns:
        - x_n3 (xr.DataArray): dims (cycle, param)
    """

    ## the longitudes, then the plain mean
    x_n3 = x.sel(year=YEAR, longitude=NINO3_LONS).mean("longitude")

    return x_n3


def assert_close(a, b):
    """
    Assert two coefficient arrays agree within RTOL of b's mean size, per
    coefficient.

    Args:
        - a, b (xr.DataArray): dims (cycle, param)

    Returns:
        - None
    """

    ## each coefficient's largest difference against its typical size
    for param in src.ro.R_PARAMS:
        diff = float(np.abs(a - b).sel(param=param).max())
        size = float(np.abs(b).sel(param=param).mean())
        assert diff <= RTOL * size, f"{param}: max diff {diff:.3g}, size {size:.3g}"

    return None


def test_total_matches_nino3(profile):
    """alpha*'s Niño 3 longitudes average to get_cloud_alpha's total."""

    ## the Niño 3 fit, in the same window
    alpha_n3 = src.ro_cases.get_cloud_alpha(TAG)["total"].sel(year=YEAR)

    ## the profile's Niño 3 mean against it
    assert_close(nino3_mean(profile["total"]), alpha_n3)


def test_beta_mid_matches_nino3(profile):
    """beta_mid's Niño 3 longitudes average to the fit of Niño 3 mid cloud."""

    ## the case and its folder
    case = src.ro_cases.CASES[TAG]
    case_dir = src.ro_cases.get_case_dir(TAG)

    ## its data in the window, and T's scale (K)
    data = xr.open_dataset(f"{case_dir}/data.nc").load()
    T_scale = data.attrs["T_scale"]
    data = data.sel(year=[YEAR])

    ## the fits' seasonal coordinate
    cycle = xr.open_dataset(f"{case_dir}/fits.nc")["cycle"].load()

    ## Niño 3 mid cloud (%), cut into the window
    mid = 100 * src.data.load_region_avg("cldmed", region="3")
    mid = src.utils.get_windowed(
        mid, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    mid = mid.sel(year=[YEAR])

    ## centered as the profile's: each calendar month's mean, then as the case
    center = mid.groupby("time.month").mean(["time", "member"])
    mid = (mid.groupby("time.month") - center).drop_vars("month")
    mid = src.ro_cases.center_like_case(mid, case)

    ## its fit, sign flipped (a response, not a damping), per kelvin
    fit = -src.ro_cases.fit_case_alpha(
        case, data, mid.transpose("member", "year", "time"), cycle=cycle
    )

    ## coefficient n divided by T_scale^(n-1)
    per_K = xr.DataArray(
        [1.0, T_scale, T_scale**2], coords=dict(param=src.ro.R_PARAMS), dims="param"
    )
    beta_n3 = (fit.sel(param=src.ro.R_PARAMS) / per_K).sel(year=YEAR)

    ## the profile's Niño 3 mean against it
    assert_close(nino3_mean(profile["beta_mid"]), beta_n3)


def test_parts_add_up(profile):
    """The cloud parts and the residual add up to alpha*."""

    ## the sum of the parts
    parts = profile["cldlow"] + profile["cldmed"] + profile["cldhgh"]
    total = parts + profile["resid"]

    ## equal to roundoff
    np.testing.assert_allclose(total.values, profile["total"].values, atol=1e-10)
