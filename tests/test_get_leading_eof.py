"""
Checks of src.stats.get_leading_eof on synthetic fields with a known leading
pattern (no CESM2 data; runs anywhere with the repo's environment).

The sample is small (2 members x 200 times on a 5 x 8 grid), so it can't catch
problems that show only with real land masks or large arrays.
"""

import numpy as np
import xarray as xr

import src.stats


def make_field(seed=0):
    """
    Synthetic field: a known pattern times a random amplitude, plus weak noise,
    with one land point (NaN).

    Args:
        - seed (int): random seed

    Returns:
        - x (xr.DataArray): dims (member, time, latitude, longitude)
        - pattern (np.ndarray): the known pattern, dims (latitude, longitude)
        - amp (np.ndarray): the amplitudes, dims (member, time)
    """

    ## random numbers and the grid
    rng = np.random.default_rng(seed)
    lat = np.linspace(-10, 10, 5)
    lon = np.linspace(120, 280, 8)

    ## pattern: largest at the equator, growing eastward
    pattern = np.outer(np.cos(np.deg2rad(lat * 6)), np.linspace(0.2, 1.0, 8))

    ## amplitudes and noise
    amp = rng.standard_normal((2, 200))
    noise = 0.05 * rng.standard_normal((2, 200, 5, 8))
    values = amp[..., None, None] * pattern + noise

    ## one land point, missing in every sample
    values[:, :, 0, 0] = np.nan

    ## labelled array
    x = xr.DataArray(
        values,
        dims=["member", "time", "latitude", "longitude"],
        coords=dict(member=[0, 1], time=np.arange(200), latitude=lat, longitude=lon),
    )

    return x, pattern, amp


def test_pc_matches_amplitude():
    """The standardized PC matches the known amplitude (up to sign)."""

    ## leading EOF of the synthetic field
    x, _, amp = make_field()
    pc, frac_var = src.stats.get_leading_eof(x)

    ## dims and standardization
    assert pc.dims == ("member", "time")
    assert abs(float(pc.mean())) < 1e-10
    assert abs(float(pc.std()) - 1.0) < 1e-10

    ## correlation with the true amplitude, either sign
    r = np.corrcoef(pc.values.ravel(), amp.ravel())[0, 1]
    assert abs(r) > 0.99

    ## nearly all the variance is in the one pattern
    assert frac_var > 0.95


def test_regression_recovers_pattern():
    """Regressing the field on the PC recovers the pattern's shape."""

    ## leading EOF, then regression of the field on the PC
    x, pattern, _ = make_field(seed=1)
    pc, _ = src.stats.get_leading_eof(x)
    reg = (x * pc).mean(["member", "time"])

    ## compare the shape over the ocean points (correlation, either sign)
    is_ocean = np.isfinite(reg.values)
    r = np.corrcoef(reg.values[is_ocean], pattern[is_ocean])[0, 1]
    assert abs(r) > 0.99
