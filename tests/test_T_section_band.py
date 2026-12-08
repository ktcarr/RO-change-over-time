"""
Which consolidated equatorial temperature section matches Th_3D.nc (top-50 m
temperature computed directly from CESM2 output, the source of the RO's T50
index): consolidated_05 (5S-5N average) or consolidated (1.5S-1.5N).

Compares the top-50 m mean of each EOF-reconstructed section with Th_3D's
T_50 over Niño 3 longitudes (150W-90W), in 1990-2009, for 20 members: the
mean of the ensemble-mean state, and the correlation and standard deviation of
the anomalies (ensemble mean of the 20 members removed). The sample can't
catch differences outside Niño 3 or outside these years (the 5S-5N
reconstruction loses variance west of about 160E).

Environment: the repo's envs/bin/python on Casper, with DATA_FP set (reads
DATA_FP/cesm/Th_3D.nc and the consolidated EOF files).
"""

import os
import pathlib

import pytest
import xarray as xr

import src.data
import src.utils

## the sample: years, members, and Niño 3 longitudes (degrees east)
PERIOD = slice("1990", "2009")
MEMBERS = slice(0, 20)
NINO3_LONS = slice(210, 270)


def avg_top50_nino3(comp):
    """
    Average section patterns over the top 50 m and Niño 3 longitudes.

    Args:
        - comp (xr.DataArray): patterns, dims (mode, z_t, longitude)

    Returns:
        - comp_avg (xr.DataArray): averaged patterns, dims (mode,)
    """
    comp_avg = comp.sel(z_t=slice(0, 50), longitude=NINO3_LONS).mean(
        ["z_t", "longitude"]
    )
    return comp_avg


def get_nino3_T50(section):
    """
    Niño 3 top-50 m temperature from one EOF-compressed section, and from
    Th_3D, in the sample.

    Args:
        - section (str): "wide" (consolidated_05, 5S-5N) or "narrow"
          (consolidated, 1.5S-1.5N)

    Returns:
        - rec (xr.DataArray): reconstructed total temperature (degC), dims
          (member, time)
        - raw (xr.DataArray): Th_3D's T_50 (degC), same dims
    """

    ## EOF scores and patterns of the chosen section
    if section == "wide":
        forced, anom = src.utils.load_consolidated_05()
    else:
        forced, anom = src.data.load_eofs(["T"])

    ## patterns averaged over the top 50 m (levels 5-45 m) and Niño 3
    comp_forced = avg_top50_nino3(forced["T_comp"])
    comp_anom = avg_top50_nino3(anom["T_comp"])

    ## total = forced + anomaly, reconstructed from the scores
    T_forced = xr.dot(forced["T"].sel(time=PERIOD), comp_forced, dim="mode")
    T_anom = xr.dot(
        anom["T"].sel(time=PERIOD).isel(member=MEMBERS), comp_anom, dim="mode"
    )
    rec = (T_forced + T_anom).transpose("member", "time")

    ## Th_3D's top-50 m temperature over the same longitudes
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "Th_3D.nc")
    raw = xr.open_dataset(fp)

    ## same sample, averaged over Niño 3 longitudes (Th_3D's grid is ~1.1°)
    raw = raw["T_50"].sel(time=PERIOD, longitude=NINO3_LONS).isel(member=MEMBERS)
    raw = raw.mean("longitude")

    return rec, raw


@pytest.fixture(scope="module")
def wide():
    """
    Niño 3 T50 from the 5S-5N section and from Th_3D.

    Returns:
        - (rec, raw) (tuple of xr.DataArray): see get_nino3_T50
    """
    return get_nino3_T50("wide")


@pytest.fixture(scope="module")
def narrow():
    """
    Niño 3 T50 from the 1.5S-1.5N section and from Th_3D.

    Returns:
        - (rec, raw) (tuple of xr.DataArray): see get_nino3_T50
    """
    return get_nino3_T50("narrow")


def test_wide_mean_matches(wide):
    """The 5S-5N section's mean state is within 0.1 K of Th_3D's."""
    rec, raw = wide
    assert abs(float(rec.mean() - raw.mean())) < 0.1


def test_wide_anomalies_match(wide):
    """The 5S-5N section's anomalies correlate with Th_3D's (r > 0.95) and
    have the same standard deviation within 10%."""
    rec, raw = wide

    ## anomalies: remove the ensemble mean of the sample
    rec_anom = rec - rec.mean("member")
    raw_anom = raw - raw.mean("member")

    ## correlation and ratio of standard deviations
    r = float(xr.corr(rec_anom, raw_anom))
    sd_ratio = float(rec_anom.std() / raw_anom.std())

    ## both close to Th_3D's
    assert r > 0.95
    assert 0.9 < sd_ratio < 1.1


def test_narrow_is_a_different_band(narrow):
    """The 1.5S-1.5N section is colder than Th_3D by more than 0.5 K (the
    equatorial cold tongue is narrower than 5S-5N), so Th_3D is not on it."""
    rec, raw = narrow
    assert float(raw.mean() - rec.mean()) > 0.5
