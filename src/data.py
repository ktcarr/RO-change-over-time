"""
Loading and preparing data: indices and fields from DATA_FP, unit conversions,
windows, and seasonal means.
"""

import calendar
import os
import pathlib

import xarray as xr

import src.constants
import src.indices
import src.utils

## observational datasets from the CESM Climate Variability Diagnostics Package
CVDP_OBS_FP = pathlib.Path("/glade/campaign/cgd/cas/asphilli/CVDP-OBS")

## surface flux components in consolidated/flux_{forced,anom}_with_clearsky.nc:
## net shortwave, net longwave, latent heat, and clear-sky net shortwave
FLUX_VARNAMES = ["fsns", "flns", "lhflx", "fsnsc"]

## low, mid, and high cloud fractions (0-1) in consolidated/cldfrac_{forced,anom}.nc
CLOUD_VARNAMES = ["cldlow", "cldmed", "cldhgh"]


def get_cache_fp(subdir, name):
    """
    Path of a cached intermediate result under CACHE_FP (on scratch: safe to
    delete, rebuilt by the script that made it). Creates the subdirectory.

    Args:
        - subdir (str): subdirectory of CACHE_FP, e.g. "cloud_feedback"
        - name (str): file name, e.g. "cloud_response_maps.nc"

    Returns:
        - fp (pathlib.Path): CACHE_FP/subdir/name
    """

    ## the subdirectory, created if needed
    cache_dir = pathlib.Path(os.environ["CACHE_FP"], subdir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ## the file's path (the file itself may not exist yet)
    fp = cache_dir / name

    return fp


def load_or_compute(fp, compute_fn, recompute=False):
    """
    Read a cached dataset, or compute it and cache it.

    The cache doesn't know the settings that produced it: after changing them,
    pass recompute=True (or delete the file).

    Args:
        - fp (pathlib.Path): netCDF file of the cache (e.g. from get_cache_fp)
        - compute_fn (callable): no arguments; returns the xr.Dataset to cache
        - recompute (bool): if True, compute and overwrite the cache even if it
          exists

    Returns:
        - ds (xr.Dataset): the dataset, loaded into memory
    """

    ## read the cache if it exists and isn't to be replaced
    if fp.is_file() and not recompute:
        ## load into memory and close the file, so it can be overwritten later
        with xr.open_dataset(fp) as f:
            ds = f.load()

    ## otherwise compute it and save it
    else:
        ds = compute_fn().load()
        ds.to_netcdf(fp)

    return ds


def load_total(varnames):
    """
    Load CESM2 consolidated (EOF-compressed) fields as forced + anomaly.

    Fields that also exist in the "wide" consolidated data (consolidated_05,
    which covers a wider latitude band) are taken from there.

    Args:
        - varnames (list of str): variables to load (EOF scores, e.g. "sst", "T")

    Returns:
        - total (xr.Dataset): forced + anomaly scores for each variable, plus the
          EOF components ("<var>_comp") needed to reconstruct spatial fields
    """

    ## load the standard consolidated data, then the wide version
    forced, anom = src.utils.load_consolidated()
    forced_wide, anom_wide = src.utils.load_consolidated_05()

    ## replace each variable with its wide version where one exists
    for v in list(forced_wide):
        forced[v] = forced_wide[v]
        anom[v] = anom_wide[v]

    ## total = forced + anomaly (scores share the same EOF components)
    total = anom[varnames] + forced[varnames]

    ## add the EOF components so the fields can be reconstructed
    comp_names = []
    for v in varnames:
        comp_names.append(f"{v}_comp")
    total = xr.merge([forced[comp_names], total])

    return total


def load_nino_anom(index="sst"):
    """
    Monthly Niño 4, 3.4, and 3 anomalies (ensemble mean removed) for each member.

    Args:
        - index (str): which indices to use:
            - "sst": SST-based indices (Th_anom.nc, via src.utils.load_cesm_indices);
              the ones the RO fits use
            - "ml50" or "ml80": indices from mixed-layer temperature averaged over the
              top 50 or 80 m (Th_50.nc or Th_80.nc)

    Returns:
        - nino_anom (xr.Dataset): "T_4", "T_34", "T_3", each with dims (member, time)
    """

    ## SST-based indices (already stored as anomalies, but removing the ensemble
    ## mean again is harmless and keeps the two cases the same)
    if index == "sst":
        nino = src.utils.load_cesm_indices()

    ## mixed-layer indices; "ml80" -> Th_80.nc
    elif index in ["ml50", "ml80"]:
        nino = src.utils.load_cesm_indices_3d(mld=int(index[2:]))

    ## anything else is a typo
    else:
        raise ValueError(f"index must be 'sst', 'ml50', or 'ml80', not {index!r}")

    ## anomalies: remove the ensemble mean (the forced response)
    nino = nino[["T_4", "T_34", "T_3"]]
    nino_anom = nino - nino.mean("member")

    return nino_anom


def set_month_times(data, first_year=1850, n_months=3012):
    """
    Give a CESM2 series or field standard monthly time labels, by position: its
    first value is January of first_year, its second February, and so on.

    The MMLEA files (d651039/cesm2_lens) all start in January 1850, but a few
    label each month by its end (January 1850 as 1850-02-01) and the others by
    its start. Joined by label, those members would be shifted by one month (#22).

    Args:
        - data (xr.DataArray or xr.Dataset): monthly data, with a "time" dim
        - first_year (int): year of the first value, a January
        - n_months (int): number of months expected (3012: 1850-2100)

    Returns:
        - data (same type): the same values, labeled by the start of each month
          (no-leap calendar)
    """

    ## a file of another length may not start in January of first_year
    if data.sizes["time"] == n_months:
        time = xr.date_range(
            start=f"{first_year}-01-01",
            freq="MS",
            periods=n_months,
            calendar="noleap",
            use_cftime=True,
        )
    else:
        raise ValueError(f"expected {n_months} months, got {data.sizes['time']}")

    return data.assign_coords(time=time)


def load_T34_anom(index="sst"):
    """
    Monthly Niño 3.4 anomalies (ensemble mean removed) for each member.

    Args:
        - index (str): which Niño 3.4 index to use ("sst", "ml50", "ml80"; see
          load_nino_anom)

    Returns:
        - T34_anom (xr.DataArray): anomalies, dims (member, time)
    """
    return load_nino_anom(index)["T_34"]


def load_T3_anom(t_source="sst"):
    """
    Monthly Niño 3 temperature anomalies (ensemble mean removed) for each member,
    from one of three variables: the RO's T in the sensitivity tests.

    Args:
        - t_source (str): which variable:
            - "sst": Niño 3 SST (Th_anom.nc), the RO's usual T
            - "ml50": Niño 3 temperature averaged over the top 50 m (Th_50.nc),
              the layer whose heat budget the fluxes' 50 m conversion assumes
            - "rsst": relative SST, Niño 3 SST minus the 15S-15N mean SST
              (trop_sst.nc, "trop_sst_15", all longitudes, ocean only)

    Returns:
        - T3_anom (xr.DataArray): anomalies (K), dims (member, time)
    """

    ## Niño 3 SST anomalies (ensemble mean removed)
    if t_source == "sst":
        T3_anom = load_nino_anom("sst")["T_3"]

    ## Niño 3 temperature averaged over the top 50 m
    elif t_source == "ml50":
        T3_anom = load_nino_anom("ml50")["T_3"]

    ## relative SST: Niño 3 SST minus the tropical-mean SST, each with its
    ## ensemble mean removed (the difference of anomalies is the anomaly of the
    ## difference)
    elif t_source == "rsst":
        sst_anom = load_nino_anom("sst")["T_3"]

        ## 15S-15N mean SST of each member, and its anomaly
        fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "trop_sst.nc")
        trop = xr.open_dataset(fp)["trop_sst_15"]
        trop_anom = trop - trop.mean("member")

        ## relative SST anomaly
        T3_anom = sst_anom - trop_anom

    ## anything else is a typo
    else:
        raise ValueError(f"t_source must be 'sst', 'ml50' or 'rsst', not {t_source!r}")

    return T3_anom.rename("T_3")


def load_nino3_rsst(trop_var="trop_sst_15"):
    """
    Monthly Niño 3 relative SST: Niño 3 SST minus the tropical-mean SST, both
    totals (ensemble mean included, so the forced change is in it).

    Args:
        - trop_var (str): the tropical mean subtracted, a variable of
          trop_sst.nc (default: 15°S-15°N, all longitudes, ocean only)

    Returns:
        - rsst (xr.DataArray): K, dims (member, time), 1850-2100
    """

    ## Niño 3 SST (total), to December 2100 as the other data
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "Th.nc")
    T3 = xr.open_dataset(fp)["T_3"].sel(time=slice(None, "2100-12"))

    ## the tropical-mean SST
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "trop_sst.nc")
    trop = xr.open_dataset(fp)[trop_var]

    ## relative SST
    rsst = T3 - trop

    return rsst


def load_eli(varname="eli_05"):
    """
    Monthly ENSO longitude index (ELI) anomalies (ensemble mean removed): the
    average longitude of the equatorial Pacific grid points whose SST exceeds the
    equatorial-mean SST (computed by preprocess/preprocess_cesm.py).

    Args:
        - varname (str): variable in DATA_FP/cesm/eli.nc; "eli_05" uses the
          5S-5N mean SST as the threshold

    Returns:
        - eli_anom (xr.DataArray): anomalies (degrees longitude), dims
          (member, time)
    """

    ## ELI of each member
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "eli.nc")
    eli = xr.open_dataset(fp)[varname]

    ## anomalies: remove the ensemble mean (the forced response)
    eli_anom = eli - eli.mean("member")

    return eli_anom


def load_eli_forced(varname="eli_05"):
    """
    Forced (ensemble-mean) monthly ENSO longitude index; see load_eli.

    Args:
        - varname (str): variable in DATA_FP/cesm/eli.nc

    Returns:
        - eli_forced (xr.DataArray): ensemble mean (degrees longitude), dims (time)
    """

    ## ELI of each member
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "eli.nc")
    eli = xr.open_dataset(fp)[varname]

    ## forced response: the ensemble mean
    eli_forced = eli.mean("member")

    return eli_forced


def load_trop_sst_forced(lat_bound=30):
    """
    Forced (ensemble-mean) monthly tropical-mean SST over all longitudes, to
    scale changes by tropical warming. From DATA_FP/cesm/trop_sst.nc (made by
    scripts/cesm2/preprocess/preprocess_cesm.py: a plain mean over the ocean
    grid points between -lat_bound and lat_bound, without area weights).

    Args:
        - lat_bound (int): latitude bound of the band (degrees; 5, 10, ..., 30)

    Returns:
        - sst_forced (xr.DataArray): ensemble-mean tropical SST (°C), dims (time)
    """

    ## the band's mean SST in each member, dims (member, time)
    fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "trop_sst.nc")
    sst = xr.open_dataset(fp)[f"trop_sst_{lat_bound:02d}"]

    ## forced response: the ensemble mean
    sst_forced = sst.mean("member")

    return sst_forced


def get_window_warming(sst, changes, window_size=480, stride=120):
    """
    Warming between pairs of windows: the change in the window mean (all
    months) of a forced SST series, e.g. to express change maps per kelvin of
    tropical warming.

    Args:
        - sst (xr.DataArray): forced monthly SST (°C or K), dims (time)
        - changes (list of tuple of int): (later window, earlier window) pairs,
          labelled by their centers as in src.utils.get_windowed
        - window_size (int): window length (months)
        - stride (int): spacing of the window centers (months)

    Returns:
        - warming (dict): (later, earlier) -> change in the window mean (K)
    """

    ## mean of each window, dims (year,)
    window_mean = src.utils.get_windowed(
        sst, window_size=window_size, stride=stride
    ).mean("time")

    ## difference between the two windows of each pair
    warming = dict()
    for late, early in changes:
        diff = window_mean.sel(year=late) - window_mean.sel(year=early)
        warming[(late, early)] = float(diff)

    return warming


def load_T34_total(index="sst"):
    """
    Monthly Niño 3.4 index (total, forced response included) for each member.

    Args:
        - index (str): which Niño 3.4 index to use:
            - "sst": SST-based index (Th.nc)
            - "ml50" or "ml80": mixed-layer temperature averaged over the top 50 or
              80 m (Th_50.nc or Th_80.nc)

    Returns:
        - T34 (xr.DataArray): index (degrees C), dims (member, time), 1850-2100
    """

    ## SST-based index; drop Jan 2101 (only in files made before #22) so it ends in
    ## Dec 2100 like the other data (as src.utils.load_cesm_indices does)
    if index == "sst":
        fp = pathlib.Path(os.environ["DATA_FP"], "cesm", "Th.nc")
        T34 = xr.open_dataset(fp)["T_34"].sel(time=slice(None, "2100-12"))

    ## mixed-layer index; "ml80" -> Th_80.nc
    elif index in ["ml50", "ml80"]:
        T34 = src.utils.load_cesm_indices_3d(mld=int(index[2:]))["T_34"]

    ## anything else is a typo
    else:
        raise ValueError(f"index must be 'sst', 'ml50', or 'ml80', not {index!r}")

    return T34


def load_Q34(H=50, varname="nhf"):
    """
    Surface heat flux anomaly over Niño 3.4, as a temperature tendency (see
    load_Q).

    Args:
        - H (float): mixed-layer depth (m)
        - varname (str): "nhf", "fsns", "flns", or "lhflx" (see load_Q)

    Returns:
        - Q34 (xr.DataArray): anomalies (ensemble mean removed), K/yr, dims
          (member, time)
    """

    ## Niño 3.4 average
    Q34 = load_Q(H=H, varname=varname, region="34")

    return Q34


def load_eofs(varnames):
    """
    CESM2 consolidated (EOF-compressed) fields: the ensemble mean ("forced") and
    the anomalies from it, for the chosen variables.

    Args:
        - varnames (list of str): variables in consolidated/{forced,anom}.nc
          (e.g. "sst", "pr", "nhf"), in
          consolidated/flux_{forced,anom}_with_clearsky.nc (FLUX_VARNAMES), or
          in consolidated/cldfrac_{forced,anom}.nc (CLOUD_VARNAMES); CESM's
          units and sign conventions (see load_F; cloud fractions are 0-1)

    Returns:
        - forced (xr.Dataset): for each name, the scores (time, mode) and the
          patterns "<name>_comp" (mode, latitude, longitude)
        - anom (xr.Dataset): same, with scores (member, time, mode)
    """

    ## surface flux components and cloud fractions are in their own files
    forced_main, anom_main = src.utils.load_consolidated()
    forced_flux, anom_flux = src.utils.load_flux_data()
    forced_cloud, anom_cloud = src.utils.load_cloud_data()

    ## each variable's scores and patterns, from the file that has it
    forced_list = []
    anom_list = []
    for varname in varnames:
        names = [varname, f"{varname}_comp"]
        if varname in FLUX_VARNAMES:
            forced_list.append(forced_flux[names])
            anom_list.append(anom_flux[names])
        elif varname in CLOUD_VARNAMES:
            forced_list.append(forced_cloud[names])
            anom_list.append(anom_cloud[names])
        else:
            forced_list.append(forced_main[names])
            anom_list.append(anom_main[names])

    ## one dataset for each
    forced = xr.merge(forced_list)
    anom = xr.merge(anom_list)

    return forced, anom


## longitudes of the equatorial profiles (degrees east; 120°E-80°W), as the
## cloud profiles of #3
EQ_PROFILE_LONS = (120, 280)


def get_eq_profile(x):
    """
    The equatorial profile of a field over EQ_PROFILE_LONS (the region "eq" of
    load_region_avg).

    Args:
        - x (xr.DataArray or xr.Dataset): dims (..., latitude, longitude)

    Returns:
        - profile (xr.DataArray or xr.Dataset): the 5°S-5°N mean, dims (...,
          longitude)
    """

    ## the band's mean at each longitude
    profile = src.indices.get_eq_profile(x, lons=EQ_PROFILE_LONS)

    return profile


def load_region_avg(varname, region="34", total=False):
    """
    CESM2 anomaly (ensemble mean removed) or total field averaged over a Niño
    region, reconstructed from the consolidated (EOF-compressed) fields.

    Args:
        - varname (str): a variable in consolidated/anom.nc (e.g. "sst", "nhf"),
          a flux component (FLUX_VARNAMES), or a cloud fraction
          (CLOUD_VARNAMES); fluxes keep CESM's sign conventions (see load_F)
        - region (str): "3" (Niño 3), "34" (Niño 3.4), "4" (Niño 4), or "eq"
          (the equatorial profile: the 5°S-5°N mean at each longitude in
          EQ_PROFILE_LONS, src.indices.get_eq_profile)
        - total (bool): if False, the anomaly; if True, the total (ensemble
          mean plus anomaly), as in load_window_field

    Returns:
        - x (xr.DataArray): region average, dims (member, time), plus
          longitude for region "eq"
    """

    ## EOF scores and patterns of the ensemble mean and the anomalies
    forced, anom = load_eofs([varname])

    ## function that averages a field over the region
    if region == "3":
        region_fn = src.utils.get_nino3
    elif region == "34":
        region_fn = src.utils.get_nino34
    elif region == "4":
        region_fn = src.utils.get_nino4
    elif region == "eq":
        region_fn = get_eq_profile
    else:
        raise ValueError(f"region must be '3', '34', '4' or 'eq', not {region!r}")

    ## region average of the anomaly, from the EOF scores, dims (member, time)
    x = src.utils.reconstruct_wrapper(anom[[varname, f"{varname}_comp"]], fn=region_fn)
    x = x[varname]

    ## the ensemble mean's region average (dims (time,)), if wanted
    if total:
        x_forced = src.utils.reconstruct_wrapper(
            forced[[varname, f"{varname}_comp"]], fn=region_fn
        )[varname]
    else:
        x_forced = 0.0

    ## total or anomaly
    x = x + x_forced

    return x


def load_F(varname="nhf", region="34", total=False):
    """
    Surface heat flux anomaly (ensemble mean removed) averaged over a Niño
    region, positive into the ocean.

    Args:
        - varname (str): "nhf" (net surface heat flux, from consolidated/anom.nc),
          one of its components from consolidated/flux_anom_with_clearsky.nc:
          "fsns" (net shortwave), "flns" (net longwave), "lhflx" (latent heat),
          "fsnsc" (clear-sky net shortwave), or "swcre" (surface shortwave cloud
          effect, fsns - fsnsc: the shortwave the clouds add, negative when they
          block sunlight)
        - region (str): "3", "34", "4" or "eq" (see load_region_avg)
        - total (bool): if False, the anomaly; if True, the total (ensemble mean
          plus anomaly; see load_region_avg)

    Returns:
        - F (xr.DataArray): anomalies (or totals), W m^-2, dims (member, time)
    """

    ## the cloud effect is not stored: it is the all-sky minus the clear-sky
    ## shortwave (both positive into the ocean)
    if varname == "swcre":
        F = load_F("fsns", region=region, total=total) - load_F(
            "fsnsc", region=region, total=total
        )

    else:
        ## sign that makes the flux positive into the ocean: CESM's FSNS and
        ## FSNSC are positive downward, FLNS and LHFLX positive upward
        ## (nhf = fsns - flns - lhflx - shflx)
        if varname in ["nhf", "fsns", "fsnsc"]:
            sign = 1
        elif varname in ["flns", "lhflx"]:
            sign = -1
        else:
            raise ValueError(f"unknown flux varname: {varname}")

        ## flux anomaly averaged over the region, positive into the ocean
        F = sign * load_region_avg(varname, region=region, total=total)

    return F


def load_Q(H=50, varname="nhf", region="34"):
    """
    Surface heat flux anomaly averaged over a Niño region, as a temperature
    tendency.

    Q = F / (rho * Cp * H): the warming rate the heat flux F would give a
    mixed layer of depth H. All fluxes are positive into the ocean.

    Args:
        - H (float or xr.DataArray): mixed-layer depth (m); a constant, or a
          series with dims (time,) on the fluxes' time axis (see load_mld)
        - varname (str): "nhf", "fsns", "flns", "lhflx", "fsnsc", or "swcre" (see
          load_F)
        - region (str): "3", "34", "4" or "eq" (see load_region_avg)

    Returns:
        - Q (xr.DataArray): anomalies (ensemble mean removed), K/yr, dims
          (member, time)
    """

    ## flux anomaly (W m^-2), positive into the ocean
    F = load_F(varname=varname, region=region)

    ## convert to a temperature tendency (K/yr)
    Q = flux_to_tendency(F, H=H)

    return Q


def flux_to_tendency(F, H=50):
    """
    Convert a surface heat flux to the warming rate it gives a mixed layer.

    Q = F / (rho * Cp * H), in K/yr (with 30-day months, as in the old scripts).

    Args:
        - F (xr.DataArray or float): heat flux (W m^-2)
        - H (float or xr.DataArray): mixed-layer depth (m); a DataArray must
          share F's time coordinate (xarray aligns them)

    Returns:
        - Q (xr.DataArray or float): temperature tendency (K/yr)
    """

    ## W m^-2 -> K/s (dividing by the heat capacity of the layer), then K/yr
    rho_cp = src.constants.RHO_SW * src.constants.CP_SW
    Q = F * src.constants.SEC_PER_YR / (rho_cp * H)

    return Q


def load_mld(region="3"):
    """
    CESM2's ensemble-mean mixed-layer depth averaged over a Niño region, by
    month: the forced seasonal cycle and its change under warming (no
    member-to-member variability).

    From the consolidated (EOF-compressed) field "mld" (CMIP6 mlotst, the
    depth where density exceeds its surface value by 0.03 kg m^-3).

    Args:
        - region (str): "3" (Niño 3), "34" (Niño 3.4), or "4" (Niño 4)

    Returns:
        - H (xr.DataArray): mixed-layer depth (m), dims (time,)
    """

    ## EOF scores and patterns of the ensemble mean (the anomalies aren't used)
    forced, _ = load_eofs(["mld"])

    ## function that averages a field over the region
    if region == "3":
        region_fn = src.utils.get_nino3
    elif region == "34":
        region_fn = src.utils.get_nino34
    elif region == "4":
        region_fn = src.utils.get_nino4
    elif region == "eq":
        region_fn = get_eq_profile
    else:
        raise ValueError(f"region must be '3', '34', '4' or 'eq', not {region!r}")

    ## region average, reconstructed from the EOF scores, dims (time,)
    H = src.utils.reconstruct_wrapper(forced[["mld", "mld_comp"]], fn=region_fn)
    H = H["mld"]

    return H


def load_T34_windowed(index="sst", window_size=480, stride=60):
    """
    Niño 3.4 anomalies (ensemble mean removed), cut into overlapping windows.

    Args:
        - index (str): which Niño 3.4 index to use ("sst", "ml50", "ml80"; see
          load_T34_anom)
        - window_size (int): window length (months); the default is 40 years
        - stride (int): spacing between window centers (months); default 5 years

    Returns:
        - T34_windowed (xr.DataArray): dims (member, year, time); "year" is the
          window center and "time" the month within the window
    """

    ## monthly anomalies
    T34_anom = load_T34_anom(index)

    ## cut into windows
    T34_windowed = src.utils.get_windowed(
        T34_anom, window_size=window_size, stride=stride
    )

    return T34_windowed


def get_window(data, year, window_size=480):
    """
    One window of monthly data, the same months src.utils.get_windowed labels
    with `year` (for data starting in January).

    Cutting out one window is cheaper than windowing the whole record, which
    matters for large fields such as EOF scores.

    Args:
        - data (xr.DataArray or xr.Dataset): monthly data with a "time" dimension
        - year (int): window center, as in get_windowed's "year" coordinate
        - window_size (int): window length (months); a multiple of 24

    Returns:
        - window (xr.DataArray or xr.Dataset): data from January of
          year - window_size / 24 to December of year + window_size / 24 - 1
          (e.g., 1990-2029 for year 2010 and 40-year windows). A window that
          runs past the end of the record is shorter here, where get_windowed
          pads it with NaN
    """

    ## half the window, in years
    half = window_size // 24

    ## select the window's months (keeping the real dates)
    window = data.sel(time=slice(f"{year - half}-01-01", f"{year + half - 1}-12-31"))

    return window


def get_window_month(data, year, month, window_size=480):
    """
    Values in one calendar month within one window (see get_window).

    Args:
        - data (xr.DataArray or xr.Dataset): monthly data, dims (member, time)
        - year (int): window center
        - month (int): calendar month (1-12)
        - window_size (int): window length (months); a multiple of 24

    Returns:
        - x_month (xr.DataArray or xr.Dataset): dims (member, time), one value
          per year in the window
    """

    ## cut out the window, then keep one calendar month
    window = get_window(data, year, window_size)
    x_month = window.sel(time=window.time.dt.month == month)

    return x_month.transpose("member", "time")


def reconstruct_field(eofs):
    """
    Full gridded field from EOF scores and patterns.

    Same result as src.utils.reconstruct_wrapper with no function applied, but
    the sum over modes is a dot product, so the (..., time, mode, latitude,
    longitude) product is never held in memory (about 220 GB for one window of
    all 100 members).

    Args:
        - eofs (xr.Dataset): for each name, the scores (dims include "mode",
          e.g. (member, time, mode)) and the patterns "<name>_comp" (mode,
          latitude, longitude), coslat-weighted as in load_eofs

    Returns:
        - field (xr.Dataset): for each name, the field, dims (scores' dims
          other than mode, latitude, longitude)
    """

    ## names of the variables with patterns ("<name>_comp")
    scores_names = []
    for name in list(eofs):
        if name.endswith("_comp"):
            scores_names.append(name[: -len("_comp")])

    ## reconstruct each variable
    field_list = []
    for name in scores_names:

        ## undo the coslat weighting of the patterns (as reconstruct_fn_da does)
        comp = eofs[f"{name}_comp"] / src.utils.get_coslat_weights(eofs[f"{name}_comp"])

        ## sum of scores times patterns over the modes; NaN (land) propagates
        field_list.append(xr.dot(eofs[name], comp, dim="mode").rename(name))

    ## one dataset
    field = xr.merge(field_list)

    return field


def load_eofs_domain(varnames, lats, lons):
    """
    CESM2 consolidated (EOF-compressed) fields with their patterns cut to a
    region, so a later reconstruction (reconstruct_field) covers only it.

    Args:
        - varnames (list of str): variables (see load_eofs)
        - lats (slice): latitude range (degrees north)
        - lons (slice): longitude range (degrees east)

    Returns:
        - forced (xr.Dataset): ensemble mean: scores (time, mode) and patterns
          "<name>_comp" (mode, latitude, longitude) over the region
        - anom (xr.Dataset): anomalies from it: scores (member, time, mode)
          and patterns over the region
    """

    ## scores and patterns of the whole domain
    forced, anom = load_eofs(varnames)

    ## cut both to the region (the scores have no latitude or longitude)
    region = dict(latitude=lats, longitude=lons)
    forced = forced.sel(region)
    anom = anom.sel(region)

    return forced, anom


def get_season_window_fields(eofs, varnames, year, start_month, window_size=480):
    """
    Seasonal-mean fields in one window, reconstructed from EOF scores.

    The seasonal means are taken of the scores, then the fields are
    reconstructed: the reconstruction is linear, so this equals the seasonal
    means of the fields, at a third of the cost.

    Args:
        - eofs (xr.Dataset): scores and patterns (e.g. from load_eofs_domain)
        - varnames (list of str): variables to reconstruct
        - year (int): window centre (get_window)
        - start_month (int): first month of the season (12 for DJF, ...)
        - window_size (int): window length (months)

    Returns:
        - fields (xr.Dataset): the fields, dims (the scores' dims other than
          mode, e.g. (member, time), then latitude, longitude), one value per
          full season in the window
    """

    ## scores in the window (January of year - 20 to December of year + 19)
    scores = get_window(eofs[varnames], year, window_size)

    ## 3-month means of the chosen season, full seasons only
    scores = get_season(scores, start_month)

    ## put the patterns back, then reconstruct the fields
    comp_names = []
    for name in varnames:
        comp_names.append(f"{name}_comp")
    fields = reconstruct_field(xr.merge([scores, eofs[comp_names]])).load()

    return fields


def load_window_field(varnames, year, total=False, members=None, window_size=480):
    """
    CESM2 gridded field for the months of one RO window, reconstructed from
    the consolidated (EOF-compressed) data.

    The EOF scores are cut to the window before reconstructing, so only one
    window's field is held in memory (about 0.7 GB per variable for all 100
    members), not the whole record's (about 18 GB). The result is labelled
    like src.utils.get_windowed's output, so it lines up with the windowed RO
    data (e.g. src.ro.load_ro_data).

    Args:
        - varnames (list of str): variables for load_eofs (e.g. "sst",
          "fsns", "cldlow"); CESM's units and sign conventions
        - year (int): window center, as in get_windowed's "year" coordinate
          (e.g. 1870, 2010, 2080)
        - total (bool): if False, the anomaly (ensemble mean removed); if True,
          the total field (ensemble mean plus anomaly)
        - members (list of int or None): ensemble members to keep (labels of
          the "member" coordinate, 0-99); None keeps all
        - window_size (int): window length (months); a multiple of 24

    Returns:
        - field (xr.Dataset): for each name, dims (year, member, time,
          latitude, longitude); "year" has the one value `year`, and "time" is
          the month within the window, labelled from January 1850 as in
          get_windowed (so .dt.month gives the calendar month)

    Raises:
        - ValueError: if the window runs past the end of the record (it would
          be shorter than window_size months)
    """

    ## EOF scores and patterns of the ensemble mean and the anomalies
    forced, anom = load_eofs(varnames)

    ## keep the chosen members
    if members is None:
        anom_sel = anom
    else:
        anom_sel = anom.sel(member=members)

    ## cut the anomaly scores to the window's months (patterns have no time dim)
    anom_window = get_window(anom_sel, year, window_size=window_size)

    ## a window past the end of the record is shorter (get_windowed pads it)
    if anom_window.sizes["time"] != window_size:
        raise ValueError(
            f"window {year} has {anom_window.sizes['time']} months, "
            f"not {window_size}: it runs past the end of the record"
        )

    ## anomaly field, dims (member, time, latitude, longitude)
    field = reconstruct_field(anom_window)

    ## ensemble mean (dims (time, latitude, longitude), same dates), if wanted
    if total:
        forced_window = get_window(forced, year, window_size=window_size)
        forced_field = reconstruct_field(forced_window)
    else:
        forced_field = 0.0

    ## total or anomaly field
    field = field + forced_field

    ## label time as get_windowed does: month within the window, from Jan 1850
    time_coord = xr.date_range(start="1850-01-01", freq="MS", periods=window_size)
    field = field.assign_coords(time=time_coord)

    ## window label as a length-1 "year" dim
    field = field.expand_dims(year=[year])

    ## dims in a fixed order
    field = field.transpose("year", "member", "time", "latitude", "longitude")

    return field


def get_window_climatology(eofs, fn, window_size=480, stride=120):
    """
    Monthly climatology of an EOF-compressed field in each window, reduced by
    fn (e.g., a region average or an equatorial profile).

    The windows are those of src.utils.get_windowed (the RO's windows with the
    defaults: 40 years, centered every 10 years). Averaging and windowing act on
    the EOF scores, which is cheaper than reconstructing the field first and
    gives the same result (both steps are linear).

    Args:
        - eofs (xr.Dataset): scores (dims include time and mode) and patterns
          "<name>_comp" (mode, latitude, longitude), e.g. the forced output of
          load_eofs
        - fn (callable): applied to the patterns before they are combined with
          the scores, e.g. src.indices.get_eq_profile; must be linear
        - window_size (int): window length (months)
        - stride (int): spacing of the window centers (months)

    Returns:
        - clim (xr.Dataset): for each name, the climatology reduced by fn, dims
          (year, month, ...) plus any dims of the scores other than time/mode
          (e.g. member)
    """

    ## split the scores (with a time dim) from the patterns (without)
    scores_names = []
    for name in list(eofs):
        if "time" in eofs[name].dims:
            scores_names.append(name)
    scores = eofs[scores_names]

    ## cut the scores into windows, dims (year, time, mode); time is then the
    ## month within the window (labelled from 1850, so .dt.month is correct)
    windowed = src.utils.get_windowed(scores, window_size=window_size, stride=stride)

    ## average each calendar month over the years of each window
    clim_scores = windowed.groupby("time.month").mean()

    ## combine with the patterns, after reducing them with fn
    comp_names = [f"{name}_comp" for name in scores_names]
    clim = src.utils.reconstruct_wrapper(
        xr.merge([clim_scores, eofs[comp_names]]), fn=fn
    )

    ## windows first, then calendar months
    clim = clim.transpose("year", "month", ...)

    return clim


def get_djf_anom(x_windowed):
    """
    DJF means of windowed data, measured from the median of each window.

    Anomalies are measured from the median (over members and years in each
    window) rather than the mean, because ENSO is skewed.

    Args:
        - x_windowed (xr.DataArray): monthly data with dims (member, year, time),
          e.g. from load_T34_windowed

    Returns:
        - x_djf (xr.DataArray): one DJF value per year of each window, minus the
          window's median
    """

    ## seasonal means, with seasons starting in December (DJF, MAM, ...)
    x_seasonal = x_windowed.resample({"time": "QS-DEC"}).mean()

    ## keep DJF; drop the first and last seasons, which are partial (the window
    ## runs Jan-Dec, so they hold only Jan-Feb and only Dec)
    x_djf = x_seasonal.sel(time=x_seasonal.time.dt.month == 12)
    x_djf = x_djf.isel(time=slice(1, -1))

    ## measure from the median over members and years in each window
    x_djf = x_djf - x_djf.median(["member", "time"])

    return x_djf


def get_djf(x):
    """
    DJF means of windowed (or simulated) monthly data, full seasons only.

    The windows run January to December, so the first DJF (January-February only)
    and the last (December only) are partial and are dropped; 39 remain.

    Args:
        - x (xr.Dataset or xr.DataArray): monthly data with a "time" dimension
          starting in January

    Returns:
        - x_djf (xr.Dataset or xr.DataArray): one value per full DJF season
    """

    ## seasonal means, with seasons starting in December (DJF, MAM, JJA, SON)
    x_seasonal = x.resample({"time": "QS-DEC"}).mean()

    ## every 4th season starting from the first full DJF (index 4); the last 4
    ## seasons hold the partial final DJF
    x_djf = x_seasonal.isel(time=slice(4, -4, 4))

    return x_djf


def get_season(x, start_month):
    """
    Three-month seasonal means of monthly data for one season each year (e.g.
    Sep-Oct-Nov for start_month=9), full seasons only.

    Args:
        - x (xr.Dataset or xr.DataArray): monthly data with a "time" dimension
        - start_month (int): first month of the season (1-12)

    Returns:
        - x_season (xr.Dataset or xr.DataArray): one value per full season,
          labeled by its first month
    """

    ## three-month means, with seasons starting in start_month
    rule = f"QS-{calendar.month_abbr[start_month].upper()}"
    x_seasonal = x.resample({"time": rule}).mean()

    ## number of months in each season (partial at the start and end of the data)
    n_months = x["time"].resample({"time": rule}).count()

    ## keep the chosen season, full seasons only
    is_kept = (x_seasonal.time.dt.month == start_month) & (n_months == 3)
    x_season = x_seasonal.sel(time=is_kept.values)

    return x_season


def get_3month_means(x):
    """
    Non-overlapping 3-month means (NDJ, FMA, MJJ, ASO) of departures from the
    time mean.

    Each mean is labeled with its first month (e.g., November for NDJ). Seasons
    cut by the ends of the record are means over the months available.

    Args:
        - x (xr.DataArray or xr.Dataset): monthly data with a "time" dimension

    Returns:
        - x_3mo (xr.DataArray or xr.Dataset): 3-month means
    """

    ## remove the time mean, then average over seasons starting in November
    x_3mo = (x - x.mean("time")).resample({"time": "QS-NOV"}).mean("time")

    return x_3mo


def load_era5_flux():
    """
    ERA5 monthly surface heat fluxes (DATA_FP/era5_nhf_glade.nc), 1950-2022.

    Returns:
        - flux (xr.Dataset): net shortwave "sw", net longwave "lw", latent "lhf",
          sensible "shf", and their sum "nhf" (W m^-2, positive into the ocean,
          ECMWF's convention), dims (time, latitude, longitude), latitude
          ascending
    """

    ## open, dropping the unused date variable
    fp = pathlib.Path(os.environ["DATA_FP"], "era5_nhf_glade.nc")
    flux = xr.open_dataset(fp).drop_vars("utc_date")

    ## latitude ascending (as the Niño-region functions expect)
    flux = flux.reindex(latitude=flux.latitude[::-1])

    ## short names for the fluxes (mean surface net/latent/sensible fluxes)
    names = dict(MSNSWRF="sw", MSNLWRF="lw", MSLHF="lhf", MSSHF="shf")
    flux = flux[list(names)].rename(names)

    ## net surface heat flux
    flux["nhf"] = flux["sw"] + flux["lw"] + flux["lhf"] + flux["shf"]

    return flux


def load_ersst(varname="ssta"):
    """
    ERSSTv5 monthly SST (as provided by CVDP-OBS), 1854-2024.

    Args:
        - varname (str): "ssta" (anomaly from CVDP's monthly climatology) or
          "sst" (total)

    Returns:
        - sst (xr.DataArray): SST (anomaly in K, or total in °C), dims (time,
          latitude, longitude)
    """

    ## open and use this project's coordinate names
    sst = xr.open_dataset(CVDP_OBS_FP / "ersstv5.185401-202412.nc")[varname]
    sst = sst.rename({"lon": "longitude", "lat": "latitude"})

    ## monthly times at the start of each month (to match the other datasets)
    sst["time"] = xr.date_range(start="1854-01", end="2024-12", freq="MS")

    return sst


def load_gpcp():
    """
    GPCP monthly precipitation (as provided by CVDP-OBS), Jan 1979 - Mar 2024.

    Returns:
        - pr (xr.DataArray): precipitation (mm day^-1), dims (time, latitude,
          longitude)
    """

    ## open, using this project's names for the coordinates and the variable
    pr = xr.open_dataset(CVDP_OBS_FP / "gpcp.mon.mean.197901-202403.nc")["precip"]
    pr = pr.rename({"lon": "longitude", "lat": "latitude"}).rename("pr")

    return pr
