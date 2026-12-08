"""
Checks of the alternative RO temperatures (src.data.load_T3_anom, and
src.ro.load_ro_data with t_source): relative SST against a direct calculation
from the raw Niño 3 and 15S-15N mean SSTs, and that load_ro_data's T_3 and
T_scale come from the chosen variable. Reads CESM2's indices (DATA_FP); run with
the repo's environment. The direct check uses three years (1900-1902): it can't
catch a problem limited to other times (e.g. a time misalignment that only
shows at the record's ends).
"""

import os
import pathlib

import numpy as np
import xarray as xr

import src.data
import src.ro

## years of the direct check
YEARS = slice("1900-01", "1902-12")


def test_rsst_matches_direct_calculation():
    """RSST anomaly = (Niño 3 SST - 15S-15N mean SST) minus its ensemble mean."""

    ## raw Niño 3 SST and 15S-15N mean SST, all members, three years
    cesm_fp = pathlib.Path(os.environ["DATA_FP"], "cesm")
    T3 = xr.open_dataset(cesm_fp / "Th.nc")["T_3"].sel(time=YEARS)
    trop = xr.open_dataset(cesm_fp / "trop_sst.nc")["trop_sst_15"].sel(time=YEARS)

    ## relative SST and its anomaly (ensemble mean removed)
    rsst = T3 - trop
    expected = rsst - rsst.mean("member")

    ## the function's version, same years
    result = src.data.load_T3_anom("rsst").sel(time=YEARS)

    ## equal to single-precision roundoff (K)
    assert np.allclose(result, expected.transpose(*result.dims), atol=1e-4)


def test_ml50_differs_from_sst():
    """The 50 m temperature is a different variable from SST, but close to it."""

    ## both anomalies, three years
    ml50 = src.data.load_T3_anom("ml50").sel(time=YEARS)
    sst = src.data.load_T3_anom("sst").sel(time=YEARS)

    ## correlated (the same events) but not identical
    corr = xr.corr(ml50, sst).values.item()
    assert 0.8 < corr < 0.9999


def test_load_ro_data_uses_t_source():
    """load_ro_data's T_scale is the chosen variable's standard deviation."""

    ## the 50 m temperature as T
    _, T_scale = src.ro.load_ro_data(t_source="ml50")

    ## standard deviation of the 50 m anomalies over the record
    expected = src.data.load_T3_anom("ml50").std().values.item()

    ## the same, and different from SST's
    _, T_scale_sst = src.ro.load_ro_data(t_source="sst")
    assert np.isclose(T_scale, expected, rtol=1e-3)
    assert not np.isclose(T_scale, T_scale_sst, rtol=1e-2)
