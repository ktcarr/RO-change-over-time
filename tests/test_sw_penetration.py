"""
Checks of src.ro.get_sw_absorbed_fraction (shortwave absorbed above the mixed
layer, Paulson and Simpson 1977, Jerlov type I) against values computed by
hand. Needs no data; run with the repo's environment (envs/bin/python -m pytest).
"""

import numpy as np
import xarray as xr

import src.ro


def test_known_values():
    """Fraction absorbed at 0, 28 and 50 m matches the formula by hand."""

    ## by hand: 1 - [0.58 exp(-H/0.35) + 0.42 exp(-H/23)]
    expected = {
        0: 0.0,
        28: 1 - 0.42 * np.exp(-28 / 23),
        50: 1 - 0.42 * np.exp(-50 / 23),
    }

    ## the function (the red band's term is negligible below a few meters)
    for H, value in expected.items():
        assert np.isclose(src.ro.get_sw_absorbed_fraction(H), value, atol=1e-6)


def test_increases_with_depth():
    """A deeper layer absorbs more, and the fraction stays within (0, 1)."""

    ## depths from 5 to 100 m, as a DataArray like get_mld's output
    H = xr.DataArray(np.linspace(5, 100, 20), dims="time")
    f_abs = src.ro.get_sw_absorbed_fraction(H)

    ## monotonic, and a proper fraction
    assert (f_abs.diff("time") > 0).all()
    assert ((f_abs > 0) & (f_abs < 1)).all()
