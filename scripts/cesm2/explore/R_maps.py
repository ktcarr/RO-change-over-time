"""
Maps of the RO's growth rate R, the net heat flux feedback α and the ocean part
R_o = R + α over the tropical Pacific (#15, for #14): does R_o's quadratic term
shift east into Niño 3 after 2010, as α's shortwave part does, or weaken in
place?

Each map is the RO's own fit (case ac1: centered differences, lag 2, one
harmonic, constant without a seasonal cycle) with a local tendency in place of
the Niño 3 dT/dt, keeping the RO's predictors (Niño 3 T, ĥ, T², T³):
    - R(x): the local SST tendency (src.ro.get_mode_tendency, kind "sst");
    - α(x): minus the local net heat flux's warming rate of a 50 m mixed layer
      (kind "flux"), so that a positive α damps T, as in src.ro.get_alpha;
    - R_o(x) = R(x) + α(x), the split of simulate_case.py.
So R(x) is how the local SST tendency responds to the Niño 3 state: a
regression map, not a local feedback. Its Niño 3 mean is the RO's R (up to the
EOF truncation). The fit is linear in the tendency, so the maps come from the
EOF-compressed fields (src.data.load_eofs, 300 modes): each mode's score
tendency is fitted (src.ro.fit_tendencies), and the coefficients take the
scores' place in src.data.reconstruct_field.

Coefficients (non-dimensional T, in standard deviations of T_3; time in years):
T1 is R's linear part (yr^-1), T2 its quadratic part (yr^-1 per σ), so that
R(T) = T1 + T2 T + T3 T^2.

Figures, in SAVE_FP/structure/, for each month set (MONTH_SETS; means over
those calendar months of the fitted seasonal cycle):
    - R_maps_T2_<set>, R_maps_T1_<set>: rows R, α, R_o; columns 1870, 2010,
      2080 and the changes 2010 - 1870 and 2080 - 2010 per K of tropical
      warming (src.plot.plot_map_rows), with the Niño 3 box;
    - R_profiles_<set>: the 5°S-5°N mean of T2 (top) and T1 (bottom) against
      longitude in 1870, 2010 and 2080, for R, α and R_o, with Niño 3's edges.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python explore/R_maps.py compute   # fit the modes, cache the maps
    python explore/R_maps.py plot      # draw the figures
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

## cmocean colormaps ("cmo.*" names), registered on import
import cmocean  # noqa: F401

import src.data
import src.plot
import src.ro

## the RO case whose data, model and fit settings are used
CASE = "ac1"

## mixed-layer depth that turns the net heat flux into a warming rate (m), as ac1
H_ML = 50

## calendar months averaged in each figure: where R's skewness effect after
## 2010 is (ASO, Aug-Jan; ro_sensitivity/season_R.py), the months of the α
## analysis (Jun-Dec), and where ENSO's pattern shifts (MAM, JJA; #13)
MONTH_SETS = {
    "ASO": [8, 9, 10],
    "Aug-Jan": [8, 9, 10, 11, 12, 1],
    "Jun-Dec": [6, 7, 8, 9, 10, 11, 12],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
}

## windows shown, and the changes between them (later, earlier)
YEARS = [1870, 2010, 2080]
CHANGES = [(2010, 1870), (2080, 2010)]

## changes are per K of tropical warming: forced mean SST over 30°S-30°N
TROP_LAT = 30

## map extent (degrees north, both hemispheres)
MAX_LAT = 15

## latitudes averaged for the equatorial profiles
EQ_LATS = slice(-5, 5)

## Niño 3's longitudes (degrees east), marked on the profiles
NINO3_LONS = (210, 270)

## the coefficients shown, with their labels and units
PARAM_LABELS = dict(T2=r"T$^2$ term (yr$^{-1}\sigma^{-1}$)", T1=r"T term (yr$^{-1}$)")

## output folder under SAVE_FP, and cache folder under CACHE_FP
SUBDIR = "structure"
CACHE_SUBDIR = "R_maps"


def load_case():
    """
    The ac1 case's RO data, scale, model and fit settings (as simulate_case.py
    made them).

    Returns:
        - data (xr.Dataset): T_3 and h_hat, dims (member, year, time)
        - T_scale (float): standard deviation of T_3 (K)
        - model (ro_tools.xro.XRO): the model
        - fit_kwargs (dict): the fit settings
    """

    ## the case's folder and settings
    case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{CASE}"
    with open(f"{case_dir}/config.json") as f:
        case = json.load(f)

    ## its RO data, with T's scale as an attribute
    data = xr.open_dataset(f"{case_dir}/data.nc")[src.ro.VARNAMES].load()
    T_scale = data.attrs["T_scale"]

    ## the model and fit settings, as in simulate_case.py
    model = src.ro.get_model(
        taus=case["taus"], ac_order=case["ac_order"], is_forward=case["is_forward"]
    )
    fit_kwargs = src.ro.get_fit_kwargs(
        fit_constant=case["fit_constant"],
        flat_constant=case["flat_constant"],
        flat_nonlinear=case["flat_nonlinear"],
    )

    return data, T_scale, model, fit_kwargs


def fit_modes(scores, kind, data, T_scale, model, fit_kwargs):
    """
    The T-equation coefficients of every EOF mode's tendency, in every window.

    Args:
        - scores (xr.DataArray): anomaly scores, dims (mode, member, time)
        - kind (str): "sst" or "flux" (src.ro.get_mode_tendency)
        - data, T_scale, model, fit_kwargs: from load_case

    Returns:
        - coefs (xr.DataArray): dims (mode, year, cycle, param), as fitted
    """

    ## one window at a time (one window's scores are ~120 MB)
    coefs = []
    for year in data.year.values:

        ## this window's scores, read into memory
        scores_year = src.data.get_window(scores, year).load()

        ## the modes' tendencies, prepared as ac1's T or fluxes, with "year"
        tendency = src.ro.get_mode_tendency(
            scores_year, year, T_scale, model, kind=kind, H=H_ML
        )
        tendency = tendency.expand_dims(year=[year]).rename(mode="series")

        ## all modes in one solve
        coefs_year = src.ro.fit_tendencies(
            data.sel(year=[year]), tendency, model, fit_kwargs
        )
        coefs.append(coefs_year.rename(series="mode"))
        print(f"{kind} {year}", flush=True)

    ## stacked along "year"
    coefs = xr.concat(coefs, dim="year")

    return coefs


def compute_maps():
    """
    Maps of R and α (all windows, calendar months and coefficients), from the
    modes' fits.

    Returns:
        - maps (xr.Dataset): "R" and "alpha", dims (year, cycle, param,
          latitude, longitude) (alpha: minus the flux's coefficients)
    """

    ## the RO case
    data, T_scale, model, fit_kwargs = load_case()

    ## the anomaly scores and patterns of SST and the net heat flux
    _, anom = src.data.load_eofs(["sst", "nhf"])

    ## each field's map: its modes' coefficients in place of the scores
    maps = xr.Dataset()
    for name, kind in [("sst", "sst"), ("nhf", "flux")]:

        ## every mode's coefficients
        coefs = fit_modes(anom[name], kind, data, T_scale, model, fit_kwargs)

        ## times each mode's pattern, summed over modes
        eofs = xr.Dataset({name: coefs, f"{name}_comp": anom[f"{name}_comp"]})
        maps[name] = src.data.reconstruct_field(eofs)[name]

    ## R is the SST's map; alpha is minus the flux's (positive damps T)
    maps = xr.Dataset(dict(R=maps["sst"], alpha=-maps["nhf"]))
    maps = maps.transpose("year", "cycle", "param", "latitude", "longitude")

    return maps


def get_month_mean(maps, months):
    """
    Mean over some calendar months of the maps' fitted seasonal cycle.

    Args:
        - maps (xr.Dataset): dims include "cycle" (12 values, January first)
        - months (list of int): calendar months (1-12)

    Returns:
        - mean (xr.Dataset): the same without "cycle"
    """

    ## positions on "cycle" (January is position 0)
    positions = []
    for month in months:
        positions.append(month - 1)

    ## mean over those months
    mean = maps.isel(cycle=positions).mean("cycle")

    return mean


def get_levels(fields, n_levels=20, q=0.98):
    """
    Symmetric contour levels for a set of maps: from minus to plus the q-th
    quantile of the absolute value, with an odd number of bins (zero white).

    Args:
        - fields (list of xr.DataArray): the maps that share the levels
        - n_levels (int): number of levels (even, so the bins are odd)
        - q (float): quantile of |value| that sets the range

    Returns:
        - levels (np.ndarray): n_levels levels, increasing
    """

    ## all values of the maps, without NaN (land)
    values = []
    for field in fields:
        v = np.abs(field.values.ravel())
        values.append(v[np.isfinite(v)])
    values = np.concatenate(values)

    ## the range, rounded to 2 significant figures
    amp = float(np.quantile(values, q))
    amp = float(f"{amp:.2g}")

    ## levels symmetric about zero
    levels = np.linspace(-amp, amp, n_levels)

    return levels


def plot_maps(maps_set, param, name, warming):
    """
    Maps of one coefficient for R, α and R_o (rows), in the windows and their
    changes per K (columns), saved by src.plot.plot_map_rows.

    Args:
        - maps_set (xr.Dataset): R, alpha, R_o for one month set, dims (year,
          param, latitude, longitude)
        - param (str): coefficient ("T1" or "T2")
        - name (str): figure file name
        - warming (dict): tropical warming (K) for each change in CHANGES

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## this coefficient, within the shown latitudes
    fields = maps_set.sel(param=param, latitude=slice(-MAX_LAT, MAX_LAT))

    ## the changes per K, for their shared levels
    changes = []
    for var in ["R", "alpha", "R_o"]:
        for late, early in CHANGES:
            diff = fields[var].sel(year=late) - fields[var].sel(year=early)
            changes.append(diff / warming[(late, early)])

    ## shared levels: one set for the windows, one for the changes, so the
    ## rows can be compared
    window_fields = []
    for var in ["R", "alpha", "R_o"]:
        window_fields.append(fields[var].sel(year=YEARS))

    ## the levels from the 98th percentile of |value| of each group
    levels = get_levels(window_fields)
    change_levels = get_levels(changes)

    ## round colorbar ticks: the ends, their halves and zero
    ticks = [levels[0], levels[0] / 2, 0, levels[-1] / 2, levels[-1]]
    change_ticks = [
        change_levels[0],
        change_levels[0] / 2,
        0,
        change_levels[-1] / 2,
        change_levels[-1],
    ]

    ## one row per field; short labels (the units go in the title), so the
    ## rotated labels fit the thin rows
    labels = dict(R="R", alpha=r"$\alpha$", R_o=r"R$_o$")
    rows = []
    for var in ["R", "alpha", "R_o"]:
        rows.append(
            dict(
                label=labels[var],
                data=fields[var],
                levels=levels,
                change_levels=change_levels,
                cmap="cmo.balance",
                ticks=ticks,
                change_ticks=change_ticks,
            )
        )

    ## title: the coefficient and its units, and the month set (the last part
    ## of the figure name, e.g. "ASO")
    suptitle = f"{PARAM_LABELS[param]}, {name.split('_')[-1]}; "
    suptitle += r"R$_o$ = R + $\alpha$"

    ## the maps, saved
    fig = src.plot.plot_map_rows(
        rows,
        name,
        YEARS,
        CHANGES,
        warming,
        max_lat=MAX_LAT,
        row_height=0.8,
        subdir=SUBDIR,
        suptitle=suptitle,
    )

    return fig


def plot_profiles(maps_set, set_name):
    """
    The 5°S-5°N mean of the T2 and T1 coefficients against longitude, for R,
    α and R_o, in the shown windows.

    Args:
        - maps_set (xr.Dataset): R, alpha, R_o for one month set, dims (year,
          param, latitude, longitude)
        - set_name (str): the month set's name (for the title)

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## equatorial means
    profiles = maps_set.sel(latitude=EQ_LATS).mean("latitude")

    ## one color per window, early to late
    colors = src.plot.sample_cmap("cmo.amp", len(YEARS))

    ## rows: coefficients; columns: R, alpha, R_o
    titles = dict(R="R", alpha=r"$\alpha$", R_o=r"R$_o$ = R + $\alpha$")
    fig, axs = plt.subplots(
        2, 3, figsize=(9, 4.5), sharex=True, sharey="row", layout="constrained"
    )
    for i, param in enumerate(PARAM_LABELS):
        for j, var in enumerate(["R", "alpha", "R_o"]):
            ax = axs[i, j]

            ## one curve per window
            for year, color in zip(YEARS, colors):
                profile = profiles[var].sel(param=param, year=year)
                ax.plot(profile.longitude, profile, c=color, label=str(year))

            ## zero, and Niño 3's edges
            ax.axhline(0, c="k", lw=0.8, ls="--")
            for lon in NINO3_LONS:
                ax.axvline(lon, c="gray", lw=0.8)

            ## column titles on the top row
            if i == 0:
                ax.set_title(titles[var])
            else:
                ax.set_xlabel("longitude (°E)")

        ## the coefficient's label on the left
        axs[i, 0].set_ylabel(PARAM_LABELS[param])

    ## the month set, and the windows' legend
    fig.suptitle(f"5°S-5°N mean, {set_name}")
    axs[0, 0].legend(fontsize=8)

    return fig


if __name__ == "__main__":

    ## the cached maps (every window, month and coefficient)
    path = src.data.get_cache_fp(CACHE_SUBDIR, f"maps_{CASE}.nc")

    ## the step to run
    step = sys.argv[1]
    if step == "compute":

        ## fit and cache (overwrites the cache)
        maps = compute_maps()
        maps.to_netcdf(path)
        print(f"saved {path}")

    elif step == "plot":

        ## the maps, with R_o
        maps = xr.open_dataset(path).load()
        maps["R_o"] = maps["R"] + maps["alpha"]

        ## tropical warming between the windows of each change (K)
        warming = src.data.get_window_warming(
            src.data.load_trop_sst_forced(lat_bound=TROP_LAT),
            CHANGES,
            window_size=src.ro.WINDOW_SIZE,
            stride=src.ro.STRIDE,
        )

        ## one set of figures per month set
        for set_name, months in MONTH_SETS.items():

            ## mean over the months, in the shown windows
            maps_set = get_month_mean(maps, months).sel(year=YEARS)

            ## maps of the quadratic and linear coefficients
            for param in ["T2", "T1"]:
                fig = plot_maps(maps_set, param, f"R_maps_{param}_{set_name}", warming)
                plt.close(fig)

            ## equatorial profiles
            fig = plot_profiles(maps_set, set_name)
            src.plot.save_fig(fig, f"R_profiles_{set_name}", subdir=SUBDIR, png=True)
            plt.close(fig)

    else:
        raise ValueError(f"step must be 'compute' or 'plot', not {step!r}")
