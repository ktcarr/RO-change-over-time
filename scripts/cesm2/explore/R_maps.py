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
    - R_maps_T2_<set>, R_maps_T1_<set>: rows R, -α, R_o; columns 2010, then
      the change 2010 → 2080 per K of tropical warming, with the 2010 field as
      open black contours, and the Niño 3 box (src.plot.plot_change_maps, as
      the cloud feedback maps of #3);
    - R_profiles_<set>: the 5°S-5°N mean of T2 (top) and T1 (bottom) against
      longitude, for R, -α and R_o: in 2010 (left) and the change 2010 → 2080
      (right, not per K), with Niño 3's edges.
The figures show -α, not α, so all three rows share R's sign convention:
positive grows T, negative (blue) damps it.

The same figures with CESM2's own mixed-layer depth (suffix "_mld"): α uses
the ensemble-mean mixed layer at each grid point, averaged over each window
(all months), H(x), instead of 50 m. H is constant within a window and the fit
is linear, so this is exactly α(x) × 50 m / H(x), with no refit; R is
unchanged and R_o = R + α changes with α. α is masked where H < MLD_MIN
(coastal shelf seas, where H falls to ~1 m). Also mld_maps: H in 2010 and its
change 2010 → 2080 per K; and R_nino3_change_mld, the analogue of the check
figure (no fit to compare with).

Check (step "check"): the maps' Niño 3 means against the ac1 fits, for every
window, calendar month and coefficient: R against the T row of fits.nc, α
against alpha.nc's net heat flux feedback. alpha.nc's flux is itself rebuilt
from the EOFs, so α should match to roundoff; fits.nc's T_3 comes from
Th_anom.nc, not the EOFs, so R's gap measures the EOF truncation (also shown
directly: the EOF-rebuilt Niño 3 SST against T_3). Figure R_maps_check.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python explore/R_maps.py compute   # fit the modes, cache the maps
    python explore/R_maps.py plot      # draw the figures
    python explore/R_maps.py check     # Niño 3 means against the ac1 fits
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
import src.utils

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
CHANGES = [(2080, 2010)]

## changes are per K of tropical warming: forced mean SST over 30°S-30°N
TROP_LAT = 30

## map extent: the whole domain of the consolidated data (101°E-61°W,
## 29°S-29°N), as the cloud feedback maps
MAX_LAT = 29
LON_RANGE = (101, 299)

## filled-contour levels of each coefficient's maps, 7 bins each (an odd
## number, so 0 is white): the 1870 column and the change columns (per K of
## tropical warming), shared by all month sets so they can be compared; sized
## for ASO, Aug-Jan and Jun-Dec (MAM and JJA are about twice as large and
## saturate). The open contours of the starting field are the inner bin
## edges of the 1870 levels (0 left out)
MAP_LEVELS = dict(
    T2=dict(ref=np.linspace(-0.7, 0.7, 8), change=np.linspace(-0.28, 0.28, 8)),
    T1=dict(ref=np.linspace(-2.8, 2.8, 8), change=np.linspace(-0.84, 0.84, 8)),
)
for _levels in MAP_LEVELS.values():
    _levels["contours"] = _levels["ref"][2:-2]

## the fields drawn in the maps (rows) and profiles (columns), with their
## labels: -α rather than α, so that every one has R's sign (negative damps T)
PLOT_VARS = dict(R="R", minus_alpha=r"$-\alpha$", R_o=r"R$_o$ = R + $\alpha$")

## shallowest mixed layer (m) where α is shown with the local depth: shallower
## window means are coastal shelf seas (northern Australia, Java Sea), where
## dividing by H ~ 1 m would swamp the maps
MLD_MIN = 10

## levels of the mixed-layer depth maps (m; change in m per K), as MAP_LEVELS
MLD_LEVELS = dict(
    ref=np.linspace(0, 70, 8),
    change=np.linspace(-5.6, 5.6, 8),
    contours=np.array([20, 40, 60]),
)

## the reference window of the maps (left column)
REF_YEAR = 2010

## latitudes averaged for the equatorial profiles
EQ_LATS = slice(-5, 5)

## Niño 3's longitudes (degrees east), marked on the profiles
NINO3_LONS = (210, 270)

## the coefficients shown, with their labels and units
PARAM_LABELS = dict(T2=r"T$^2$ term (yr$^{-1}\sigma^{-1}$)", T1=r"T term (yr$^{-1}$)")

## month sets drawn in the check figure, with their colors
CHECK_SET = "ASO"

## windows of the check figure (2010 and after: the change being studied)
CHECK_YEARS = slice(2010, 2080)

## line styles of the maps' and the fits' Niño 3 means in the check figure
LINESTYLES = dict(map="-", fit="--")

## line colors of the fields in the check figure and the profiles
FIELD_COLORS = dict(R="k", minus_alpha="tab:red", R_o="tab:blue")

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


def plot_maps(maps_set, param, set_name, warming, suffix=""):
    """
    Maps of one coefficient for R, -α and R_o (rows): the 1870 window, then its
    changes per K, saved by src.plot.plot_change_maps.

    Args:
        - maps_set (xr.Dataset): the PLOT_VARS fields for one month set, dims
          (year, param, latitude, longitude)
        - param (str): coefficient ("T1" or "T2")
        - set_name (str): the month set's name (in the label and file name)
        - warming (dict): tropical warming (K) for each change in CHANGES
        - suffix (str): appended to the file name (e.g. "_mld")

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## this coefficient, rows in plotting order
    fields = maps_set.sel(param=param)[list(PLOT_VARS)]

    ## the maps, saved; the month set goes in the colorbar label
    fig = src.plot.plot_change_maps(
        fields,
        PLOT_VARS,
        MAP_LEVELS[param],
        "cmo.balance",
        f"{set_name} {PARAM_LABELS[param]}",
        f"R_maps_{param}_{set_name}{suffix}",
        ref_year=REF_YEAR,
        changes=CHANGES,
        warming=warming,
        subdir=SUBDIR,
        max_lat=MAX_LAT,
        lon_range=LON_RANGE,
    )

    return fig


def plot_profiles(maps_set, set_name, tag=""):
    """
    The 5°S-5°N mean of the T2 and T1 coefficients against longitude: R, -α
    and R_o in the 2010 window (left), and their change 2010 → 2080 (right).
    R = R_o + (-α), so in each panel the black curve is the sum of the others.

    Args:
        - maps_set (xr.Dataset): the PLOT_VARS fields for one month set, dims
          (year, param, latitude, longitude)
        - set_name (str): the month set's name (for the title)
        - tag (str): appended to the title (e.g. the mixed-layer depth used)

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## equatorial means
    profiles = maps_set.sel(latitude=EQ_LATS).mean("latitude")

    ## the columns: the reference window, and the change since it
    late, early = CHANGES[0]
    columns = [
        (str(early), profiles.sel(year=early)),
        (f"{early} → {late}", profiles.sel(year=late) - profiles.sel(year=early)),
    ]

    ## rows: coefficients; columns: the window, the change
    fig, axs = plt.subplots(2, 2, figsize=(8, 4.5), sharex=True, layout="constrained")
    for i, param in enumerate(PARAM_LABELS):
        for j, (title, fields) in enumerate(columns):
            ax = axs[i, j]

            ## one curve per field, colored as in the Niño 3 figure
            for var, color in FIELD_COLORS.items():
                profile = fields[var].sel(param=param)
                ax.plot(profile.longitude, profile, c=color, label=PLOT_VARS[var])

            ## zero, and Niño 3's edges
            ax.axhline(0, c="k", lw=0.8, ls="--")
            for lon in NINO3_LONS:
                ax.axvline(lon, c="gray", lw=0.8)

            ## column titles on the top row
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("longitude (°E)")

        ## the coefficient's label on the left
        axs[i, 0].set_ylabel(PARAM_LABELS[param])

    ## the month set, and the fields' legend
    fig.suptitle(f"5°S-5°N mean, {set_name}{tag}")
    axs[0, 0].legend(fontsize=8)

    return fig


def get_nino3_check(maps):
    """
    The maps' Niño 3 means next to the ac1 case's own Niño 3 fits.

    Args:
        - maps (xr.Dataset): "R" and "alpha", dims (year, cycle, param,
          latitude, longitude) (from compute_maps)

    Returns:
        - check (xr.Dataset): "R_map", "R_fit", "alpha_map", "alpha_fit", dims
          (year, cycle, param) with param = src.ro.R_PARAMS
    """

    ## the case's folder and fits
    case_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity/{CASE}"
    fits = xr.open_dataset(f"{case_dir}/fits.nc")

    ## R from the T row, alpha from the net heat flux
    R_fit = src.ro.get_R_coefs(fits)
    alpha_fit = xr.open_dataset(f"{case_dir}/alpha.nc")["nhf"]

    ## the maps' Niño 3 means (cos-latitude weighted, as the indices)
    nino3 = src.utils.get_nino3(maps)

    ## side by side, on R's coefficients (alpha.nc also has "h")
    check = xr.Dataset(
        dict(
            R_map=nino3["R"].sel(param=src.ro.R_PARAMS),
            R_fit=R_fit,
            alpha_map=nino3["alpha"].sel(param=src.ro.R_PARAMS),
            alpha_fit=alpha_fit.sel(param=src.ro.R_PARAMS),
        )
    )

    ## the fits' "cycle" labels on the maps' (the same 12 months)
    check = check.assign_coords(cycle=fits["cycle"].values)

    return check


def compare_T3():
    """
    The EOF-rebuilt Niño 3 SST anomaly against ac1's T_3 (Th_anom.nc): their
    correlation, ratio of standard deviations and the relative rms difference,
    pooled over members and the whole record.

    Returns:
        - stats (dict): "corr", "std_ratio" (EOF / T_3) and "rel_rms"
          (rms difference / standard deviation of T_3)
    """

    ## Niño 3 SST from the EOFs, and T_3, dims (member, time), K
    T_eof = src.data.load_region_avg("sst", region="3")
    T_3 = src.utils.load_cesm_indices()["T_3"]

    ## on the same members and months, as plain arrays
    T_eof, T_3 = xr.align(T_eof, T_3, join="inner")
    a = T_eof.values.ravel()
    b = T_3.values.ravel()

    ## drop any missing month in either
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]

    ## pooled statistics
    stats = dict(
        corr=float(np.corrcoef(a, b)[0, 1]),
        std_ratio=float(a.std() / b.std()),
        rel_rms=float(np.sqrt(np.mean((a - b) ** 2)) / b.std()),
    )

    return stats


def plot_check(check, sources=("map", "fit")):
    """
    The change since 2010 of the maps' Niño 3 means (solid) and of the ac1 fits
    (dashed), for R, -α and R_o (one color each, in one panel per coefficient),
    in the CHECK_SET months. R = R_o + (-α), so the changes add up.

    Args:
        - check (xr.Dataset): from get_nino3_check ("R_<source>" and
          "alpha_<source>" for each source)
        - sources (tuple of str): "map" (solid), and "fit" (dashed) if the
          check has the fits

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## the month set's mean, in the windows from 2010 on
    sel = get_month_mean(check, MONTH_SETS[CHECK_SET]).sel(year=CHECK_YEARS)

    ## the plotted fields from the maps and from the fits: R, -alpha and
    ## R_o = R + alpha
    fields = {}
    for source in sources:
        R = sel[f"R_{source}"]
        alpha = sel[f"alpha_{source}"]
        fields[source] = dict(R=R, minus_alpha=-alpha, R_o=R + alpha)

    ## one panel per coefficient
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.8), sharex=True, layout="constrained")
    titles = dict(T1="T term", T2=r"T$^2$ term", T3=r"T$^3$ term")
    for j, param in enumerate(src.ro.R_PARAMS):
        ax = axs[j]

        ## each field: map (solid) and fit (dashed), as changes since 2010
        for var, color in FIELD_COLORS.items():
            for source in sources:

                ## the change since 2010; maps solid, fits dashed
                x = fields[source][var].sel(param=param)
                dx = x - x.sel(year=REF_YEAR)

                ## label only the maps' lines (the fits' lie under them)
                if source == "map":
                    label = PLOT_VARS[var]
                else:
                    label = None
                ax.plot(dx.year, dx, c=color, ls=LINESTYLES[source], label=label)

        ## zero line; title and axis labels
        ax.axhline(0, c="k", lw=0.8)
        ax.set_title(titles[param])
        ax.set_xlabel("window center")

    ## the quantity, and the legend once
    axs[0].set_ylabel(f"Niño 3, {CHECK_SET}: change since {REF_YEAR}")
    if "fit" in sources:
        axs[0].legend(fontsize=8, title="solid: map; dashed: fit", title_fontsize=7)
    else:
        axs[0].legend(fontsize=8)

    return fig


def load_window_mld(years):
    """
    CESM2's ensemble-mean mixed-layer depth at each grid point, averaged over
    each window (all months).

    Args:
        - years (array of int): window centers (as the maps' "year")

    Returns:
        - H (xr.DataArray): depth (m), dims (year, latitude, longitude)
    """

    ## EOF scores and patterns of the ensemble mean ("mld": CMIP6 mlotst)
    forced, _ = src.data.load_eofs(["mld"])

    ## each window's mean scores (the window mean commutes with the
    ## reconstruction, which is linear)
    scores = []
    for year in years:
        window = src.data.get_window(
            forced["mld"], year, window_size=src.ro.WINDOW_SIZE
        )
        scores.append(window.mean("time").expand_dims(year=[year]))
    scores = xr.concat(scores, dim="year")

    ## the maps
    eofs = xr.Dataset(dict(mld=scores, mld_comp=forced["mld_comp"]))
    H = src.data.reconstruct_field(eofs)["mld"]

    return H


def apply_mld(maps, H):
    """
    The maps with α for the local mixed-layer depth instead of H_ML: the flux's
    warming rate scales as 1 / H, and H is constant within each window, so
    α_H = α × H_ML / H exactly. Masked where H < MLD_MIN.

    Args:
        - maps (xr.Dataset): "R" and "alpha", dims (year, cycle, param,
          latitude, longitude) (from compute_maps)
        - H (xr.DataArray): depth (m), dims (year, latitude, longitude)

    Returns:
        - maps_H (xr.Dataset): the same, with alpha rescaled
    """

    ## rescale alpha, where the mixed layer is deep enough
    maps_H = maps.copy()
    alpha = maps["alpha"] * H_ML / H
    maps_H["alpha"] = alpha.where(H >= MLD_MIN)

    return maps_H


def add_plot_fields(maps):
    """
    Prepare the maps for the figures: alpha masked over land (the flux's
    patterns are 0 there, SST's are missing), R_o, and -alpha.

    Args:
        - maps (xr.Dataset): "R" and "alpha" (any dims with latitude and
          longitude)

    Returns:
        - maps (xr.Dataset): with "R_o" and "minus_alpha" added
    """

    ## alpha where SST exists
    maps = maps.copy()
    maps["alpha"] = maps["alpha"].where(maps["R"].notnull())

    ## R_o, and -alpha for the figures (R's sign: negative damps T)
    maps["R_o"] = maps["R"] + maps["alpha"]
    maps["minus_alpha"] = -maps["alpha"]

    return maps


def plot_all_sets(maps, warming, suffix="", tag=""):
    """
    The maps and profiles of every month set (MONTH_SETS), saved.

    Args:
        - maps (xr.Dataset): from add_plot_fields
        - warming (dict): tropical warming (K) for each change in CHANGES
        - suffix (str): appended to the file names (e.g. "_mld")
        - tag (str): appended to the profiles' titles

    Returns:
        - None
    """

    ## one set of figures per month set
    for set_name, months in MONTH_SETS.items():

        ## mean over the months, in the shown windows
        maps_set = get_month_mean(maps, months).sel(year=YEARS)

        ## maps of the quadratic and linear coefficients
        for param in ["T2", "T1"]:
            fig = plot_maps(maps_set, param, set_name, warming, suffix=suffix)
            plt.close(fig)

        ## equatorial profiles
        fig = plot_profiles(maps_set, set_name, tag=tag)

        ## saved, with the suffix
        name = f"R_profiles_{set_name}{suffix}"
        src.plot.save_fig(fig, name, subdir=SUBDIR, png=True)
        plt.close(fig)

    return None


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

        ## the maps (alpha for a 50 m mixed layer, as ac1)
        maps = xr.open_dataset(path).load()

        ## tropical warming between the windows of each change (K)
        warming = src.data.get_window_warming(
            src.data.load_trop_sst_forced(lat_bound=TROP_LAT),
            CHANGES,
            window_size=src.ro.WINDOW_SIZE,
            stride=src.ro.STRIDE,
        )

        ## figures with the 50 m mixed layer
        plot_all_sets(add_plot_fields(maps), warming)

        ## CESM2's mixed-layer depth in each window, dims (year, lat, lon), and
        ## its map (2010, and the change per K)
        H = load_window_mld(maps.year.values)
        fig = src.plot.plot_change_maps(
            xr.Dataset(dict(H=H)),
            dict(H="H"),
            MLD_LEVELS,
            "cmo.amp",
            "Mixed-layer depth (m)",
            "mld_maps",
            ref_year=REF_YEAR,
            changes=CHANGES,
            warming=warming,
            subdir=SUBDIR,
            max_lat=MAX_LAT,
            lon_range=LON_RANGE,
        )
        plt.close(fig)

        ## the figures again, with alpha for that depth
        maps_mld = apply_mld(maps, H)
        plot_all_sets(add_plot_fields(maps_mld), warming, "_mld", ", local MLD")

        ## the Niño 3 changes with that depth (no fit to compare with)
        nino3 = src.utils.get_nino3(maps_mld).sel(param=src.ro.R_PARAMS)
        nino3 = nino3.rename(R="R_map", alpha="alpha_map")
        fig = plot_check(nino3, sources=("map",))
        src.plot.save_fig(fig, "R_nino3_change_mld", subdir=SUBDIR, png=True)
        plt.close(fig)

    elif step == "check":

        ## the maps' Niño 3 means next to the fits
        maps = xr.open_dataset(path).load()
        check = get_nino3_check(maps)

        ## largest differences over windows, months (per coefficient), and the
        ## coefficients' typical size for scale
        for var in ["R", "alpha"]:
            diff = np.abs(check[f"{var}_map"] - check[f"{var}_fit"])
            size = np.abs(check[f"{var}_fit"]).mean(["year", "cycle"])
            for param in src.ro.R_PARAMS:
                d = float(diff.sel(param=param).max())
                m = float(size.sel(param=param))
                print(f"{var} {param}: max |map - fit| {d:.3g}, mean |fit| {m:.3g}")

        ## the EOF-rebuilt Niño 3 SST against T_3
        print("EOF Niño 3 SST vs T_3:", compare_T3())

        ## figure
        fig = plot_check(check)
        src.plot.save_fig(fig, "R_maps_check", subdir=SUBDIR, png=True)
        plt.close(fig)

    else:
        raise ValueError(f"step must be 'compute', 'plot' or 'check', not {step!r}")
