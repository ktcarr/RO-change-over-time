"""
Equatorial profiles of R, α and R_o for the heat budget of the top 50 m (#15):
the same split as explore/R_maps.py's profiles, but with R fitted to the
tendency of T_50 (the temperature averaged over the top 50 m) instead of SST.

Why: α turns the net heat flux into a warming rate with a fixed 50 m layer, so
it is exactly the flux term of the top 50 m's budget,
    dT_50/dt = Q / (ρ c_p 50 m) + (ocean transport across the layer's edges).
With R from T_50's tendency, R_o = R + α is that budget's ocean part, with no
assumption that SST and T_50 change alike, and the mixed layer's depth plays
no role. With R from SST's tendency (R_maps.py), R_o also holds the difference
between the SST and T_50 tendencies. In Niño 3 the two differ little
(explore/H_eff.py: T_50's slope on SST is 1.05-1.1).

Each longitude's T_50 tendency is fitted as R_maps.py fits each EOF mode's SST
tendency: the RO's own fit (case ac1: centered differences, lag 2, one
harmonic, constant without a seasonal cycle), with the local tendency in place
of the Niño 3 dT/dt and the RO's predictors kept (Niño 3 SST T, ĥ, T², T³).
T_50 is divided by SST's T_scale, so the coefficients are in R_maps.py's units.
T_50 comes from Th_3D.nc: CESM2's ocean temperature averaged over the top 50 m
and over 5°S-5°N (unweighted), on the ocean grid's longitudes (about 1.1°),
for all members, with no EOF compression. Its anomaly is from the ensemble
mean, as the EOF scores'. The 2 longitudes with missing values (land) are
dropped.

α and R from SST are the 5°S-5°N means of R_maps.py's cached maps (2.5°, from
300 EOF modes), interpolated linearly onto Th_3D's longitudes. α is linear in
the flux, so the mean of its map is the fit of the mean flux.

Coefficients: T1 is R's linear part (yr^-1), T2 its quadratic part (yr^-1 per
σ of T_3), as in R_maps.py.

Figure, in SAVE_FP/structure/: R_profiles_T50_ASO: rows T2 and T1; columns
2010 and the change 2010 → 2080 (not per K); solid R (T_50), -α and
R_o = R + α (T_50); thin dashed R and R_o from SST, for comparison.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; R_maps.py's
compute step must have been run):
    python explore/R_profiles_T50.py compute   # fit each longitude, cache
    python explore/R_profiles_T50.py plot      # draw the figure
"""

import os
import sys

import matplotlib.pyplot as plt
import xarray as xr

import src.data
import src.plot
import src.ro

## the RO case whose data, model and fit settings are used
CASE = "ac1"

## calendar months averaged (where R's skewness effect after 2010 is)
MONTH_SETS = {"ASO": [8, 9, 10]}

## the reference window and the later one
REF_YEAR = 2010
LATE_YEAR = 2080

## latitudes averaged for the SST-based profiles (as Th_3D.nc's T_50)
EQ_LATS = slice(-5, 5)

## Niño 3's longitudes (degrees east), marked on the profiles and averaged
## for the printed summary
NINO3_LONS = (210, 270)

## the coefficients shown, with their labels and units
PARAM_LABELS = dict(T2=r"T$^2$ term (yr$^{-1}\sigma^{-1}$)", T1=r"T term (yr$^{-1}$)")

## curves: (field, label, color, line style, line width); -α rather than α,
## so every curve has R's sign (negative damps T)
CURVES = [
    ("R_T50", r"R (T$_{50}$)", "k", "-", 1.5),
    ("minus_alpha", r"$-\alpha$ (50 m)", "tab:red", "-", 1.5),
    ("R_o_T50", r"R$_o$ = R + $\alpha$ (T$_{50}$)", "tab:blue", "-", 1.5),
    ("R_sst", "R (SST)", "k", "--", 0.8),
    ("R_o_sst", r"R$_o$ (SST)", "tab:blue", "--", 0.8),
]

## output folder under SAVE_FP; cache folders under CACHE_FP (this script's,
## and R_maps.py's maps)
SUBDIR = "structure"
CACHE_SUBDIR = "R_maps"


def load_T50_anom():
    """
    CESM2's 5°S-5°N temperature averaged over the top 50 m, as anomalies from
    the ensemble mean, at the longitudes with no missing values.

    Returns:
        - T50 (xr.DataArray): K, dims (member, time, longitude)
    """

    ## the top-50 m temperature section, read into memory (~350 MB)
    path = f"{os.environ['DATA_FP']}/cesm/Th_3D.nc"
    T50 = xr.open_dataset(path)["T_50"].load()

    ## drop longitudes with any missing value (land)
    is_ocean = T50.notnull().all(["member", "time"])
    T50 = T50.sel(longitude=is_ocean)

    ## anomalies: the ensemble mean (forced response) removed
    T50 = T50 - T50.mean("member")

    return T50


def fit_longitudes(T50, data, T_scale, model, fit_kwargs):
    """
    The T-equation coefficients of T_50's tendency at each longitude, in every
    window (as R_maps.fit_modes, with longitudes in place of modes).

    Args:
        - T50 (xr.DataArray): anomalies (K), dims (member, time, longitude)
        - data, T_scale, model, fit_kwargs: from src.ro.load_case

    Returns:
        - coefs (xr.DataArray): dims (longitude, year, cycle, param), as fitted
    """

    ## one window at a time
    coefs = []
    for year in data.year.values:

        ## the tendencies, prepared as ac1's T (divided by T_scale, monthly
        ## means removed, centered difference), with "year"
        tendency = src.ro.get_mode_tendency(T50, year, T_scale, model, kind="sst")
        tendency = tendency.expand_dims(year=[year]).rename(longitude="series")

        ## all longitudes in one solve
        coefs_year = src.ro.fit_tendencies(
            data.sel(year=[year]), tendency, model, fit_kwargs
        )
        coefs.append(coefs_year.rename(series="longitude"))
        print(f"T_50 {year}", flush=True)

    ## stacked along "year"
    coefs = xr.concat(coefs, dim="year")

    return coefs


def load_profiles(months):
    """
    The plotted fields' profiles for one month set: R from T_50, and R and α
    from R_maps.py's SST and flux maps, with R_o and -α.

    Args:
        - months (list of int): calendar months averaged

    Returns:
        - profiles (xr.Dataset): the CURVES fields, dims (year, param,
          longitude), on Th_3D's longitudes
    """

    ## R from T_50 (this script's cache)
    path = src.data.get_cache_fp(CACHE_SUBDIR, f"coefs_T50_{CASE}.nc")
    R_T50 = xr.open_dataarray(path)

    ## R and α maps from SST and the flux (R_maps.py's cache), 5°S-5°N mean
    path = src.data.get_cache_fp(CACHE_SUBDIR, f"maps_{CASE}.nc")
    maps = xr.open_dataset(path).sel(latitude=EQ_LATS).mean("latitude")

    ## onto Th_3D's longitudes (linear interpolation of the 2.5° profiles)
    maps = maps.interp(longitude=R_T50.longitude)

    ## the plotted fields (R_o = R + α, and -α)
    profiles = xr.Dataset(
        dict(
            R_T50=R_T50,
            minus_alpha=-maps["alpha"],
            R_o_T50=R_T50 + maps["alpha"],
            R_sst=maps["R"],
            R_o_sst=maps["R"] + maps["alpha"],
        )
    )

    ## the months' mean, in the two windows shown
    profiles = src.ro.get_month_mean(profiles, months)
    profiles = profiles.sel(year=[REF_YEAR, LATE_YEAR])

    return profiles


def print_nino3(profiles):
    """
    Print each field's Niño 3 mean (the mean over NINO3_LONS of the profile) in
    the two windows and its change.

    Args:
        - profiles (xr.Dataset): from load_profiles

    Returns:
        - None
    """

    ## mean over Niño 3's longitudes
    nino3 = profiles.sel(longitude=slice(*NINO3_LONS)).mean("longitude")

    ## the change between the windows, as a third "year" entry
    change = nino3.sel(year=LATE_YEAR) - nino3.sel(year=REF_YEAR)
    for param in PARAM_LABELS:
        print(f"\nNiño 3, {param}: {REF_YEAR}, {LATE_YEAR}, change")
        for var in profiles.data_vars:
            x = nino3[var].sel(param=param).values
            d = float(change[var].sel(param=param))
            print(f"  {var:12s} {x[0]:7.3f} {x[1]:7.3f} {d:7.3f}")

    return None


def plot_profiles(profiles, set_name):
    """
    The profiles of the T2 and T1 coefficients: the 2010 window (left), and the
    change 2010 → 2080 (right). R = R_o + (-α) for each source.

    Args:
        - profiles (xr.Dataset): from load_profiles
        - set_name (str): the month set's name (for the title)

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## the columns: the reference window, and the change since it
    columns = [
        (str(REF_YEAR), profiles.sel(year=REF_YEAR)),
        (
            f"{REF_YEAR} → {LATE_YEAR}",
            profiles.sel(year=LATE_YEAR) - profiles.sel(year=REF_YEAR),
        ),
    ]

    ## rows: coefficients; columns: the window, the change
    fig, axs = plt.subplots(2, 2, figsize=(8, 4.5), sharex=True, layout="constrained")
    for i, param in enumerate(PARAM_LABELS):
        for j, (title, fields) in enumerate(columns):
            ax = axs[i, j]

            ## one curve per field
            for var, label, color, ls, lw in CURVES:
                profile = fields[var].sel(param=param)
                ax.plot(profile.longitude, profile, c=color, ls=ls, lw=lw, label=label)

            ## zero, and Niño 3's edges
            ax.axhline(0, c="k", lw=0.5, ls=":")
            for lon in NINO3_LONS:
                ax.axvline(lon, c="gray", lw=0.8)

            ## column titles on the top row, longitude on the bottom
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("longitude (°E)")

        ## the coefficient's label on the left
        axs[i, 0].set_ylabel(PARAM_LABELS[param])

    ## the month set, and the legend once
    fig.suptitle(f"5°S-5°N mean, {set_name}: top-50 m budget (solid), SST (dashed)")
    axs[0, 0].legend(fontsize=7)

    return fig


if __name__ == "__main__":

    ## the step to run
    step = sys.argv[1]
    if step == "compute":

        ## the RO case and the T_50 anomalies
        data, T_scale, model, fit_kwargs = src.ro.load_case(CASE)
        T50 = load_T50_anom()

        ## fit and cache (overwrites the cache)
        coefs = fit_longitudes(T50, data, T_scale, model, fit_kwargs)
        path = src.data.get_cache_fp(CACHE_SUBDIR, f"coefs_T50_{CASE}.nc")
        coefs.rename("R_T50").to_netcdf(path)
        print(f"saved {path}")

    elif step == "plot":

        ## one figure per month set
        for set_name, months in MONTH_SETS.items():

            ## the profiles, and their Niño 3 means printed
            profiles = load_profiles(months)
            print_nino3(profiles)

            ## the figure, saved
            fig = plot_profiles(profiles, set_name)
            src.plot.save_fig(
                fig, f"R_profiles_T50_{set_name}", subdir=SUBDIR, png=True
            )
            plt.close(fig)

    else:
        raise ValueError(f"step must be 'compute' or 'plot', not {step!r}")
