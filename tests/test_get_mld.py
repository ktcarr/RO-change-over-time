"""
Checks of src.ro.get_mld on CESM2's ensemble-mean Niño 3 mixed-layer depth:
each varying depth has only a time coordinate (so the fluxes it divides can be
cut into windows) and the reference window's mean depth. Reads the consolidated
"mld" field (DATA_FP); run with the repo's environment. Doesn't check the
values against CESM2 beyond the mean.
"""

import numpy as np

import src.ro
import src.utils


def test_seasonal_and_time_coords_and_mean():
    """The seasonal and time-varying depths: time coordinate only, 50 m mean."""

    for kind in ["seasonal", "time"]:
        ## the depth, dims (time,)
        H = src.ro.get_mld(kind, H_mean=50, ref_year=1870)

        ## only a time coordinate (a leftover "year" broke get_windowed)
        assert list(H.coords) == ["time"], (kind, list(H.coords))

        ## cutting into windows works, and the reference window averages 50 m
        H_windowed = src.utils.get_windowed(
            H, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
        )
        assert np.isclose(float(H_windowed.sel(year=1870).mean()), 50, rtol=1e-3)
