"""
Known-answer tests for src/data.py.
"""

import os
import pathlib

import numpy as np
import pytest
import xarray as xr

import src.data
import src.utils


def test_load_T34_anom_rejects_unknown_index():
    """An unknown index name raises a ValueError before any data are read."""

    ## "ml_80" is a typo for "ml80"
    with pytest.raises(ValueError):
        src.data.load_T34_anom(index="ml_80")


def test_load_T34_total_rejects_unknown_index():
    """An unknown index name raises a ValueError before any data are read."""

    ## "SST" (capitalized) is not a valid name
    with pytest.raises(ValueError):
        src.data.load_T34_total(index="SST")


def test_get_window_matches_get_windowed():
    """get_window cuts out the same months as get_windowed's window."""

    ## monthly series 1850-2100 equal to the month's index
    time = xr.date_range("1850-01-01", "2100-12-01", freq="MS")
    x = xr.DataArray(np.arange(len(time), dtype=float), coords=dict(time=time))

    ## all windows (40-year length, 5-year stride)
    windowed = src.utils.get_windowed(x, window_size=480, stride=60)

    ## compare full windows, including the first (2080 is the last full one)
    for year in [1870, 2010, 2080]:
        window = src.data.get_window(x, year, window_size=480)
        np.testing.assert_array_equal(window.values, windowed.sel(year=year).values)


def test_get_window_month_keeps_one_month():
    """get_window_month keeps one value per year: the chosen month in the window."""

    ## monthly data, 1850-1949, whose value is the month number
    time = xr.date_range("1850-01-01", periods=1200, freq="MS", use_cftime=True)
    x = xr.DataArray(
        np.tile(time.month, (2, 1)).astype(float),
        coords=dict(member=[0, 1], time=time),
    )

    ## December in the window centered on 1900 (1880-1919)
    x_dec = src.data.get_window_month(x, 1900, month=12, window_size=480)

    ## dims (member, time), with 40 Decembers per member
    assert x_dec.dims == ("member", "time")
    assert x_dec.sizes["time"] == 40

    ## the first is in 1880, and all values are December's
    assert x_dec.time.dt.year.values[0] == 1880
    assert (x_dec == 12).all()


def test_flux_to_tendency():
    """100 W/m^2 into a 50 m layer warms it by about 15 K/yr."""

    ## 100 W/m^2 * (360 days * 86400 s) / (1020 kg/m^3 * 4200 J/kg/K * 50 m)
    expected = 100 * 360 * 8.64e4 / (1.02e3 * 4.2e3 * 50)
    assert np.isclose(src.data.flux_to_tendency(100.0, H=50), expected)

    ## halving the depth doubles the tendency
    assert np.isclose(src.data.flux_to_tendency(100.0, H=25), 2 * expected)


def test_get_djf_keeps_full_seasons():
    """
    A 40-year window has 39 full DJF seasons; each DJF mean is the mean of its
    December, January, and February.
    """

    ## monthly values equal to the month's index in the window (0, 1, 2, ...)
    time = xr.date_range("1850-01-01", periods=480, freq="MS")
    x = xr.DataArray(np.arange(480.0), coords=dict(time=time))

    ## DJF means
    x_djf = src.data.get_djf(x)

    ## the first full DJF is Dec 1850 (index 11) to Feb 1851 (index 13)
    assert x_djf.sizes["time"] == 39
    np.testing.assert_allclose(x_djf.values[0], 12)

    ## the rest follow every 12 months; the last is Dec 1888 to Feb 1889
    np.testing.assert_allclose(np.diff(x_djf.values), 12)
    assert x_djf.time.dt.year.values[-1] == 1888


def test_get_season_keeps_full_seasons():
    """
    Seasonal means for the chosen season only, dropping partial seasons at the
    ends of the data.
    """

    ## three years of monthly data whose value is the month number
    time = xr.date_range("1850-01-01", periods=36, freq="MS")
    x = xr.DataArray(time.month.astype(float), coords=dict(time=time))

    ## Sep-Oct-Nov: every year is complete; mean of 9, 10, 11 is 10
    son = src.data.get_season(x, start_month=9)
    np.testing.assert_array_equal(son.time.dt.year, [1850, 1851, 1852])
    np.testing.assert_allclose(son.values, 10.0)

    ## Nov-Dec-Jan: the first (Jan only) and last (Nov-Dec) are partial
    ndj = src.data.get_season(x, start_month=11)
    np.testing.assert_array_equal(ndj.time.dt.year, [1850, 1851])
    np.testing.assert_allclose(ndj.values, (11 + 12 + 1) / 3)


def test_get_3month_means():
    """Seasons start in November; the time mean is removed first."""

    ## months Nov 2000 - Oct 2001 with values 0, ..., 11 (mean 5.5)
    time = xr.date_range("2000-11-01", periods=12, freq="MS")
    x = xr.DataArray(np.arange(12.0), coords=dict(time=time))
    x_3mo = src.data.get_3month_means(x)

    ## NDJ, FMA, MJJ, ASO means: 1, 4, 7, 10, minus 5.5
    np.testing.assert_allclose(x_3mo, [-4.5, -1.5, 1.5, 4.5])
    assert list(x_3mo.time.dt.month.values) == [11, 2, 5, 8]


def test_load_F_clearsky_and_cloud_signs(monkeypatch):
    """
    load_F keeps fsnsc's sign (positive into the ocean, like fsns) and builds
    the cloud effect swcre as fsns - fsnsc. Uses stand-in region averages, so
    it reads no data; it checks the sign logic, not the files.
    """

    ## stand-in region averages: all-sky 200, clear-sky 250 W/m^2 (clouds block 50)
    fake = dict(fsns=200.0, fsnsc=250.0)

    ## the stand-in replaces the EOF reconstruction
    def fake_region_avg(varname, region="34", total=False):
        """
        Stand-in for src.data.load_region_avg: a constant flux.

        Args:
            - varname (str): "fsns" or "fsnsc"
            - region (str): ignored
            - total (bool): ignored

        Returns:
            - x (xr.DataArray): the flux (W/m^2), dims (time,), length 1
        """
        return xr.DataArray([fake[varname]], dims="time")

    monkeypatch.setattr(src.data, "load_region_avg", fake_region_avg)

    ## clear-sky shortwave keeps CESM's sign (positive downward)
    np.testing.assert_allclose(src.data.load_F("fsnsc", region="3"), [250.0])

    ## cloud effect: all-sky minus clear-sky, negative when clouds block sunlight
    np.testing.assert_allclose(src.data.load_F("swcre", region="3"), [-50.0])


def test_cloud_fractions_and_cloud_effect_in_forced_data():
    """
    The cloud fractions load through load_eofs, and the forced (ensemble-mean)
    values over Niño 3 in 1850-1859 are plausible: fractions between 0 and 1,
    and less shortwave reaching the surface with clouds than without
    (fsns - fsnsc < 0). Reads only the forced scores of those 10 years; it
    can't catch problems in the anomalies or in later years. Needs DATA_FP
    (Casper, the repo's envs).
    """

    ## forced scores and patterns of the cloud fractions and shortwave fluxes
    varnames = src.data.CLOUD_VARNAMES + ["fsns", "fsnsc"]
    forced, _ = src.data.load_eofs(varnames)

    ## the first ten years only
    forced = forced.sel(time=slice("1850-01-01", "1859-12-31"))

    ## Niño 3 averages, dims (time,)
    nino3 = src.utils.reconstruct_wrapper(forced, fn=src.utils.get_nino3).load()

    ## each cloud fraction lies between 0 and 1, and is not all zero
    for varname in src.data.CLOUD_VARNAMES:
        assert (nino3[varname] >= 0).all() and (nino3[varname] <= 1).all()
        assert nino3[varname].mean() > 0.01

    ## clouds block sunlight: the cloud effect is negative in every month (W/m^2)
    swcre = nino3["fsns"] - nino3["fsnsc"]
    assert (swcre < 0).all()


def test_get_window_climatology_matches_reconstruct_first():
    """
    get_window_climatology (window and average the EOF scores, then
    reconstruct) gives the same Niño 3 climatology as reconstructing the Niño 3
    series first and then windowing and averaging it. Uses the forced low cloud
    fraction (all years, all windows); it checks the order of operations and
    the month labels, not the data. Needs DATA_FP (Casper, the repo's envs).
    """

    ## forced scores and patterns of the low cloud fraction
    forced, _ = src.data.load_eofs(["cldlow"])

    ## scores first: climatology in each window, dims (year, month)
    clim = src.data.get_window_climatology(forced, fn=src.utils.get_nino3)["cldlow"]

    ## reconstruction first: Niño 3 series, dims (time,)
    series = src.utils.reconstruct_wrapper(forced, fn=src.utils.get_nino3)["cldlow"]

    ## then the same windows and calendar-month means
    windowed = src.utils.get_windowed(series, window_size=480, stride=120)
    expected = windowed.groupby("time.month").mean()

    ## same values (up to rounding), same windows and months
    xr.testing.assert_allclose(clim.load(), expected.load())


def test_load_window_field_matches_region_avg():
    """
    The Niño 3 average of load_window_field's anomaly field equals the windowed
    Niño 3 series of load_region_avg (reconstructed with
    src.utils.reconstruct_wrapper) for the same window. Low cloud, 3 members,
    the 2010 window only; it checks the window's months, the time labels and
    the dot-product reconstruction, but not other variables or windows (2080,
    the last full one, is checked only through get_window's own test). Needs
    DATA_FP (Casper, the repo's envs).
    """

    ## gridded anomaly field of the 2010 window, 3 members
    members = [0, 1, 2]
    field = src.data.load_window_field(["cldlow"], 2010, members=members)["cldlow"]

    ## its Niño 3 average, dims (year, member, time)
    nino3_field = src.utils.get_nino3(field)

    ## Niño 3 series of the whole record, then the same window
    series = src.data.load_region_avg("cldlow", region="3").sel(member=members)
    windowed = src.utils.get_windowed(series, window_size=480, stride=120)
    expected = windowed.sel(year=[2010]).transpose("year", "member", "time")

    ## same values (up to rounding) and the same labels
    xr.testing.assert_allclose(nino3_field.load(), expected.load(), atol=1e-12)


def test_load_window_field_total_adds_forced():
    """
    The total field (total=True) is the anomaly plus the ensemble mean:
    total minus anomaly is the same for every member and equals the forced
    Niño 3 series of the window. Low cloud, 2 members, the 1870 window; it
    checks how the forced part is added, not its values. Needs DATA_FP
    (Casper, the repo's envs).
    """

    ## total and anomaly fields of the 1870 window, 2 members
    members = [0, 1]
    total = src.data.load_window_field(["cldlow"], 1870, total=True, members=members)
    anom = src.data.load_window_field(["cldlow"], 1870, members=members)

    ## their difference, averaged over Niño 3, dims (year, member, time)
    diff = src.utils.get_nino3(total["cldlow"] - anom["cldlow"]).load()

    ## forced Niño 3 series of the same window, dims (time,)
    forced, _ = src.data.load_eofs(["cldlow"])
    forced_nino3 = src.utils.reconstruct_wrapper(forced, fn=src.utils.get_nino3)
    forced_window = src.data.get_window(forced_nino3["cldlow"], 1870).load()

    ## each member's difference is the forced series
    for member in members:
        np.testing.assert_allclose(
            diff.sel(year=1870, member=member).values,
            forced_window.values,
            atol=1e-12,
        )


def test_load_region_avg_total_matches_window_field():
    """
    load_region_avg(total=True) is the anomaly plus the forced Niño 3 series:
    in the 1870 window, it equals the Niño 3 average of load_window_field's
    total field. Low cloud, 2 members; it checks how the forced part is added
    and labelled, not other variables or regions. Needs DATA_FP (Casper, the
    repo's envs).
    """

    ## Niño 3 average of the total gridded field, dims (year, member, time)
    members = [0, 1]
    field = src.data.load_window_field(["cldlow"], 1870, total=True, members=members)
    nino3_field = src.utils.get_nino3(field["cldlow"])

    ## total Niño 3 series of the whole record, then the same window
    series = src.data.load_region_avg("cldlow", region="3", total=True)
    windowed = src.utils.get_windowed(
        series.sel(member=members), window_size=480, stride=120
    )
    expected = windowed.sel(year=[1870]).transpose("year", "member", "time")

    ## same values (up to rounding) and the same labels
    xr.testing.assert_allclose(nino3_field.load(), expected.load(), atol=1e-12)


def test_load_window_field_rejects_short_window():
    """
    A window that runs past the end of the record (2090: 2070-2109, record
    ends in 2100) raises a ValueError instead of returning a short field. Reads
    only the EOF files' metadata and scores' time axis. Needs DATA_FP.
    """

    ## window 2090 would have only 31 years of data
    with pytest.raises(ValueError):
        src.data.load_window_field(["cldlow"], 2090, members=[0])


def test_get_window_warming_linear_series():
    """
    For an SST rising by 1 K per year, the warming between two windows equals
    the years between their centers (140 K from 1870 to 2010, 70 K from 2010 to
    2080). Synthetic data, no files read; it checks the window means and the
    pairing, not trop_sst.nc.
    """

    ## monthly SST rising 1/12 K per month from 1850 to 2100
    time = xr.date_range("1850-01-01", "2100-12-01", freq="MS")
    sst = xr.DataArray(np.arange(len(time)) / 12, coords=dict(time=time))

    ## warming between the RO windows (40 years, every 10 years)
    warming = src.data.get_window_warming(sst, [(2010, 1870), (2080, 2010)])

    ## the years between the window centers
    np.testing.assert_allclose(warming[(2010, 1870)], 140.0)
    np.testing.assert_allclose(warming[(2080, 2010)], 70.0)


def test_load_or_compute_caches(tmp_path, monkeypatch):
    """
    get_cache_fp puts the file under CACHE_FP/<subdir>; load_or_compute
    computes once, reads the cache on the next call, and recomputes when asked.
    Uses a temporary CACHE_FP and a small synthetic dataset; no data read.
    """

    ## a temporary cache directory
    monkeypatch.setenv("CACHE_FP", str(tmp_path))
    fp = src.data.get_cache_fp("test_subdir", "x.nc")
    assert fp == tmp_path / "test_subdir" / "x.nc"

    ## count the calls of the computation; each call returns the call count
    calls = []

    def compute():
        """
        Stand-in computation: records the call.

        Returns:
            - ds (xr.Dataset): variable "x" equal to the number of calls so far
        """
        calls.append(1)
        return xr.Dataset(dict(x=("i", [float(len(calls))])))

    ## first call computes and saves
    ds1 = src.data.load_or_compute(fp, compute)
    assert len(calls) == 1 and fp.is_file()

    ## second call reads the cache (no new computation, same value)
    ds2 = src.data.load_or_compute(fp, compute)
    assert len(calls) == 1
    xr.testing.assert_identical(ds1, ds2)

    ## recompute overwrites the cache with the new result
    ds3 = src.data.load_or_compute(fp, compute, recompute=True)
    assert len(calls) == 2 and float(ds3["x"][0]) == 2.0


def test_set_month_times_ignores_the_labels():
    """
    Two series with the same months but labels one month apart (as the MMLEA
    files, #22) get the same labels, January 1850 to December 2100, and keep
    their values.
    """

    ## the same values, labeled by the start and by the end of each month
    values = np.arange(3012.0)
    series = []
    for start in ["1850-01-01", "1850-02-01"]:
        time = xr.date_range(
            start, freq="MS", periods=3012, calendar="noleap", use_cftime=True
        )
        series.append(xr.DataArray(values, coords=dict(time=time), dims="time"))

    ## relabel both
    by_start, by_end = [src.data.set_month_times(x) for x in series]

    ## identical, and the labels span the record
    xr.testing.assert_identical(by_start, by_end)
    np.testing.assert_array_equal(by_end.values, values)

    ## from January 1850 to December 2100
    assert str(by_end.time.values[0])[:7] == "1850-01"
    assert str(by_end.time.values[-1])[:7] == "2100-12"


def test_set_month_times_rejects_other_lengths():
    """A series without 3012 months is refused: it may start in another month."""

    ## 3011 months
    short = xr.DataArray(np.zeros(3011), dims="time")
    with pytest.raises(ValueError):
        src.data.set_month_times(short)


@pytest.mark.parametrize("name", ["Th.nc", "Th_anom.nc"])
def test_index_files_have_no_shifted_member(name):
    """
    Every member of the T and h index files has a value in every month of
    1850-2100, and the files have no other months. A member joined with shifted
    labels would lack January 1850 and add January 2101 (#22). It can't find a
    shift of all members together. Needs DATA_FP (Casper, the repo's envs).
    """

    ## the whole file (12 MB)
    Th = xr.open_dataset(pathlib.Path(os.environ["DATA_FP"], "cesm", name)).load()

    ## the months of the record, and no gaps
    assert Th.sizes["time"] == 3012
    for varname in Th.data_vars:
        assert Th[varname].notnull().all(), varname
