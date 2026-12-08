"""
ENSO's spatial structure by season and window (#13): the leading EOF of
tropical Pacific SST anomalies, and the SSH pattern that goes with it.

For each season (DJF, MAM, JJA, SON) and 40-year window (centred on 1870, 2010
and 2080):
    - SST: seasonal means of SST anomalies (ensemble mean removed) over
      120E-80W, 10S-10N, pooled over the 100 members and the years of the
      window; leading EOF by SVD with sqrt(cos(latitude)) weights. The pattern
      is shown as the regression of SST (unweighted) on the standardized PC
      (K per standard deviation of the PC), with the sign chosen so that the
      Niño 3 average is positive (El Niño)
    - SSH: the regression of SSH anomalies (same seasons, members and years)
      on the same standardized PC (cm per standard deviation)

SSH scaled for the change in stratification: the SSH signal of a thermocline
displacement delta is about delta * drho / rho_0, where drho is the density
difference across the thermocline, drho ~ rho_0 * alpha * dT (alpha the thermal
expansion coefficient, dT the temperature difference across the thermocline).
Warming raises both, so the same displacement gives more SSH later. Two scaled
versions of the SSH pattern, from the ensemble-mean equatorial temperature
section (consolidated "T", depth x longitude) averaged over each window, with
TEOS-10 (gsw) at a fixed absolute salinity SA_REF:
    - alpha only: SSH * alpha(1870) / alpha(window), alpha at the mean
      temperature of the top H_ALPHA m (as in scale.py)
    - full drho: SSH * drho(1870) / drho(window), drho = density at the
      deepest level (305 m) minus density of the top H_TOP m
Both at each longitude; so the scaled SSH is in 1870 units of thermocline
displacement.

Figures, one column per season (DJF first), the three windows overlaid, the
legend giving each window's explained variance:
    - eof_profiles: equatorial zonal profiles (5S-5N average); gray lines mark
      Niño 3 (150W-90W)
    - eof_meridional: meridional profiles averaged over Niño 3 longitudes
      (150W-90W)
Rows: the SST pattern, the SSH pattern, and the SSH pattern scaled by alpha
only and by the full drho.

Cache: the patterns and explained variances, in
CACHE_FP/structure/eof_by_window.nc (set RECOMPUTE = True to rebuild), for
later maps.

Outputs, in SAVE_FP/structure/: eof_profiles.png/pdf and
eof_meridional.png/pdf.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; on a
compute node):
    python explore/eof_by_window.py
"""

import gsw
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.constants
import src.data
import src.indices
import src.plot
import src.stats
import src.utils

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## EOF domain: 120E-80W (280E), 10S-10N
EOF_LATS = slice(-10, 10)
EOF_LONS = slice(120, 280)

## Niño 3 longitudes (degrees east), for the sign convention and the plot
NINO3_LONS = (210, 270)

## density scaling: fixed absolute salinity (g/kg), depth of the upper layer
## for drho (m), and depth of the layer whose temperature sets alpha (m)
SA_REF = 35.0
H_TOP = 50
H_ALPHA = 70

## colors of the windows
COLORS = {1870: "tab:blue", 2010: "tab:orange", 2080: "tab:red"}

## output folder (under SAVE_FP) and cache subfolder (under CACHE_FP)
SUBDIR = "structure"
RECOMPUTE = False


def get_leading_eof(sst, ssh):
    """
    Leading EOF of SST anomalies (src.stats.get_leading_eof) and the
    regressions of SST and SSH on its standardized PC.

    Args:
        - sst (xr.DataArray): SST anomalies (K), dims (member, time, latitude,
          longitude)
        - ssh (xr.DataArray): SSH anomalies, same dims and samples

    Returns:
        - result (xr.Dataset): "sst_pattern" (K per standard deviation of the
          PC) and "ssh_pattern" (SSH units per standard deviation), dims
          (latitude, longitude), and "frac_var" (fraction of the weighted SST
          variance explained by the EOF), dims ()
    """

    ## standardized PC (dims (member, time)) and explained variance
    pc, frac_var = src.stats.get_leading_eof(sst, sample_dims=("member", "time"))

    ## departures from the mean over the samples (near zero already)
    sst_dev = sst - sst.mean(["member", "time"])
    ssh_dev = ssh - ssh.mean(["member", "time"])

    ## regression on the PC: mean over samples of departure * PC (the PC is
    ## standardized, so this is the change per standard deviation of the PC)
    sst_pattern = (sst_dev * pc).mean(["member", "time"])
    ssh_pattern = (ssh_dev * pc).mean(["member", "time"])

    ## sign: El Niño (positive Niño 3 SST)
    nino3_avg = src.utils.spatial_avg(
        sst_pattern.sel(latitude=slice(-5, 5), longitude=slice(*NINO3_LONS))
    )
    if nino3_avg < 0:
        sign = -1.0
    else:
        sign = 1.0

    ## one dataset
    result = xr.Dataset(
        dict(
            sst_pattern=sign * sst_pattern,
            ssh_pattern=sign * ssh_pattern,
            frac_var=frac_var,
        )
    )

    return result


def compute_eofs():
    """
    Leading SST EOF and the SSH regression for every season and window.

    Returns:
        - eofs (xr.Dataset): "sst_pattern", "ssh_pattern" (dims (season, year,
          latitude, longitude)) and "frac_var" (dims (season, year))
    """

    ## SST and SSH anomaly scores, with patterns over the domain
    _, anom = src.data.load_eofs_domain(["sst", "ssh"], EOF_LATS, EOF_LONS)

    ## loop over seasons and windows
    by_season = []
    for season, start_month in SEASONS.items():
        by_year = []
        for year in YEARS:

            ## seasonal-mean fields in this window
            fields = src.data.get_season_window_fields(
                anom, ["sst", "ssh"], year, start_month, WINDOW_SIZE
            )

            ## leading EOF and regressions
            result = get_leading_eof(fields["sst"], fields["ssh"])
            by_year.append(result.expand_dims(year=[year]))

        ## stack the windows, then label the season
        by_season.append(xr.concat(by_year, dim="year").expand_dims(season=[season]))

    ## stack the seasons
    eofs = xr.concat(by_season, dim="season")

    return eofs


def get_density_scales():
    """
    Factors that put SSH in 1870 units of thermocline displacement, from the
    ensemble-mean equatorial temperature section averaged over each window.

    Returns:
        - scales (xr.Dataset): "alpha" (alpha(1870) / alpha(window)) and
          "drho" (drho(1870) / drho(window)), dims (year, longitude); both 1 in
          1870 (see the module docstring)
    """

    ## ensemble-mean temperature scores and the section's patterns (depth x
    ## longitude)
    forced, _ = src.data.load_eofs(["T"])

    ## alpha and drho in each window
    alpha_list = []
    drho_list = []
    for year in YEARS:

        ## window-mean temperature section (degC), dims (z_t, longitude)
        scores = src.data.get_window(forced[["T"]], year, WINDOW_SIZE).mean("time")
        T = xr.dot(scores["T"], forced["T_comp"], dim="mode")

        ## alpha (1/K) at the mean temperature of the top H_ALPHA m, at the
        ## pressure of half that depth (1 dbar ~ 1 m)
        T_alpha = T.sel(z_t=slice(0, H_ALPHA)).mean("z_t")
        alpha = gsw.alpha(SA_REF, T_alpha.values, H_ALPHA / 2)

        ## density (kg/m^3) of the top H_TOP m, and at the deepest level
        T_top = T.sel(z_t=slice(0, H_TOP)).mean("z_t")
        rho_top = gsw.rho(SA_REF, T_top.values, H_TOP / 2)

        ## deepest level (305 m), at its own pressure
        T_deep = T.isel(z_t=-1)
        rho_deep = gsw.rho(SA_REF, T_deep.values, float(T_deep["z_t"]))

        ## keep both as DataArrays along longitude
        alpha_list.append(T_alpha.copy(data=alpha).expand_dims(year=[year]))
        drho_list.append(T_top.copy(data=rho_deep - rho_top).expand_dims(year=[year]))

    ## stack the windows
    alpha = xr.concat(alpha_list, dim="year")
    drho = xr.concat(drho_list, dim="year")

    ## factors relative to the first window (1870)
    scales = xr.Dataset(
        dict(
            alpha=alpha.isel(year=0) / alpha,
            drho=drho.isel(year=0) / drho,
        )
    )
    scales = scales.drop_vars("z_t", errors="ignore")

    return scales


def add_scaled_ssh(eofs, scales):
    """
    Add the SSH pattern scaled by alpha only and by the full drho.

    Args:
        - eofs (xr.Dataset): output of compute_eofs
        - scales (xr.Dataset): output of get_density_scales

    Returns:
        - eofs (xr.Dataset): with "ssh_alpha" and "ssh_drho" (cm, in 1870
          units), dims as "ssh_pattern"
    """

    ## the factors on the patterns' longitudes (same 2.5 degree grid; nearest
    ## guards against rounding in the coordinates)
    scales = scales.sel(longitude=eofs["longitude"], method="nearest")
    scales = scales.assign_coords(longitude=eofs["longitude"])

    ## scaled patterns
    eofs = eofs.copy()
    eofs["ssh_alpha"] = eofs["ssh_pattern"] * scales["alpha"]
    eofs["ssh_drho"] = eofs["ssh_pattern"] * scales["drho"]

    return eofs


## rows of the figures: (variable, y label)
ROWS = [
    ("sst_pattern", "SST (K)"),
    ("ssh_pattern", "SSH (cm)"),
    ("ssh_alpha", "SSH, α scaled\n(1870 cm)"),
    ("ssh_drho", "SSH, Δρ scaled\n(1870 cm)"),
]


def plot_rows(profiles, frac_var, coord, xlabel, vlines, name):
    """
    One row per variable in ROWS, one column per season, the windows overlaid;
    saved under SAVE_FP/SUBDIR.

    Args:
        - profiles (xr.Dataset): the ROWS variables, dims (season, year, coord)
        - frac_var (xr.DataArray): explained variance, dims (season, year)
        - coord (str): the x-axis coordinate ("longitude" or "latitude")
        - xlabel (str): x-axis label
        - vlines (tuple of float): x positions of gray dashed guide lines
        - name (str): file name without extension

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows as in ROWS, one column per season; SSH rows share a y range
    fig, axs = plt.subplots(
        len(ROWS), len(SEASONS), figsize=(9, 8), sharex=True, sharey="row"
    )

    ## loop over panels
    for j, season in enumerate(SEASONS):
        for i, (var, ylabel) in enumerate(ROWS):
            ax = axs[i, j]

            ## one line per window
            for year in YEARS:
                p = profiles[var].sel(season=season, year=year)
                frac = 100 * frac_var.sel(season=season, year=year).item()
                ax.plot(p[coord], p, color=COLORS[year], label=f"{year} ({frac:.0f}%)")

            ## guide lines and zero line
            for x in vlines:
                ax.axvline(x, color="gray", lw=0.5, ls="--")
            ax.axhline(0, color="gray", lw=0.5)

            ## labels
            if i == 0:
                ax.set_title(season)
                ax.legend(fontsize=6, title="EV", title_fontsize=6, frameon=False)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(ROWS) - 1:
                ax.set_xlabel(xlabel)

    ## SSH rows: one y range for all three, so the scalings compare directly
    ssh_ylim = axs[1, 0].get_ylim()
    for i in [2, 3]:
        ylim = axs[i, 0].get_ylim()
        ssh_ylim = (min(ssh_ylim[0], ylim[0]), max(ssh_ylim[1], ylim[1]))
    for i in [1, 2, 3]:
        axs[i, 0].set_ylim(ssh_ylim)

    ## tidy and save
    fig.tight_layout()
    src.plot.save_fig(fig, name, subdir=SUBDIR, png=True)

    return fig


if __name__ == "__main__":

    ## patterns for every season and window (cached)
    fp = src.data.get_cache_fp(SUBDIR, "eof_by_window.nc")
    eofs = src.data.load_or_compute(fp, compute_eofs, recompute=RECOMPUTE)

    ## SSH scaled for the change in stratification
    scales = get_density_scales()
    eofs = add_scaled_ssh(eofs, scales)

    ## the factors at Niño 3, for the record
    print("density scales, Niño 3 mean:")
    print(scales.sel(longitude=slice(*NINO3_LONS)).mean("longitude").to_dataframe())

    ## zonal profiles along the equator (5S-5N average)
    lons = (EOF_LONS.start, EOF_LONS.stop)
    zonal = src.indices.get_eq_profile(eofs, lons=lons)
    plot_rows(
        zonal,
        eofs["frac_var"],
        "longitude",
        "Longitude (°E)",
        NINO3_LONS,
        "eof_profiles",
    )

    ## meridional profiles averaged over Niño 3 longitudes
    merid = eofs.sel(longitude=slice(*NINO3_LONS)).mean("longitude")
    plot_rows(
        merid, eofs["frac_var"], "latitude", "Latitude (°N)", (-5, 5), "eof_meridional"
    )
