"""
Warm and cold "caps" on Nino 3 SST in CESM2 (historical + SSP3-7.0, 100 members),
with Tuckman & Yang (2026)'s diagnostic (#14).

Tuckman & Yang (arXiv:2603.03458, Extended Data Fig. 2a) show that 20-year maxima
of East Pacific SST (strong El Nino events) warm as soon as warming begins, while
20-year minima (strong La Nina events) warm two to three decades later, held back
by upwelled subsurface water. This script repeats that diagnostic for CESM2 and
adds the Nino 3 subsurface, to see whether the cold side follows it.

For each member, from Nino 3 SST (5S-5N, 210-270E) averaged over
November-January (NDJ; CESM2's ENSO events peak then; labelled by December's
year):
    - max, min: the warmest and coldest NDJ in the 20 years ending in each year
      (a causal window, as in tuckman_yang_checks.py), i.e. the strongest El Nino
      and La Nina of the window;
    - mean: the mean NDJ over the same 20 years.
These are averaged over members. Their figure uses single months of total
temperature; NDJ means remove the seasonal cycle's part in the max and min.

The subsurface is the Nino 3 mean over 50-80 m, NDJ, over the same windows
(ensemble mean), for two latitude bands: 5S-5N (Th_3D.nc, computed from the
model output) and 1.5S-1.5N (the consolidated equatorial section, EOF-compressed;
closer to the narrow strip where the mean upwelling is positive).

Figure (SAVE_FP/tuckman_yang/nino3_caps.png/pdf):
    (a) change of max, mean, min and the subsurface since 1960-1980 (K);
    (b) distances (K): max - mean (warm side), mean - min (cold side), and mean
        minus subsurface (the vertical temperature difference the cold side might
        follow); also the 1.5S-1.5N difference times w / w(first window), where w
        is the mean upwelling at 50 m (1.5S-1.5N, Nino 3, NDJ, ensemble mean,
        20-year causal mean). The idea: a La Nina's cooling scales with the
        vertical temperature difference times the upwelling rate, so a weakening
        upwelling could offset rising stratification;
    (c) w / w(first window).

Inputs: DATA_FP/cesm/{Th_emean.nc, Th_anom.nc, Th_3D.nc} and the consolidated
equatorial temperature section (src.data.load_eofs).

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    MPLBACKEND=Agg python explore/nino3_caps.py
"""

import os
import pathlib

import matplotlib.pyplot as plt
import xarray as xr

import src.data
import src.plot

## window length (years)
WINDOW_YEARS = 20

## reference period (window end years) for the changes in panel (a)
REF_YEARS = slice(1960, 1980)

## Nino 3 longitudes (deg E), for the subsurface
NINO3_LONS = slice(210, 270)

## output folder under SAVE_FP
SUBDIR = "tuckman_yang"


def get_ndj(x):
    """
    November-January means of a monthly series, labelled by December's year.

    Args:
        - x (xr.DataArray): monthly series, dim "time" (cftime)

    Returns:
        - x_ndj (xr.DataArray): one value per year, dim "year" (the last year is
          NaN: its January is outside the record)
    """

    ## centred 3-month mean: the value in December averages Nov, Dec and Jan
    x_3mo = x.rolling(time=3, center=True).mean()

    ## December months only, labelled by calendar year
    x_dec = x_3mo.sel(time=x_3mo["time"].dt.month == 12)
    x_ndj = x_dec.assign_coords(year=x_dec["time"].dt.year).swap_dims(time="year")
    x_ndj = x_ndj.drop_vars("time")

    return x_ndj


def get_nino3_extremes(T3_ndj):
    """
    20-year causal maximum, minimum and mean of NDJ Nino 3 SST, per member, then
    averaged over members.

    Args:
        - T3_ndj (xr.DataArray): NDJ Nino 3 SST (deg C), dims (member, year)

    Returns:
        - ext (xr.Dataset): "max", "min" and "mean" (deg C), dim "year" (the
          window's last year; NaN for the first 19 years)
    """

    ## trailing 20-year windows; right-aligned when center=False
    roll = T3_ndj.rolling(year=WINDOW_YEARS, center=False)

    ## each statistic per member, then the mean over members
    ext = xr.Dataset()

    ## warmest NDJ (strongest El Nino) and coldest NDJ (strongest La Nina)
    ext["max"] = roll.max().mean("member")
    ext["min"] = roll.min().mean("member")

    ## mean over the window
    ext["mean"] = roll.mean().mean("member")

    return ext


def get_subsurface_wide():
    """
    Nino 3 temperature over 50-80 m, 5S-5N (Th_3D.nc), ensemble mean, NDJ.

    Returns:
        - T_sub (xr.DataArray): temperature (deg C), dim "year"
    """

    ## mean temperature over the top 50 m and 80 m (deg C), Nino 3 longitudes,
    ## ensemble mean
    th = xr.open_dataset(pathlib.Path(os.environ["DATA_FP"], "cesm", "Th_3D.nc"))
    th = th[["T_50", "T_80"]].sel(longitude=NINO3_LONS).mean(["longitude", "member"])

    ## mean over 50-80 m from the two layer means (10 m levels)
    T_sub = (80 * th["T_80"] - 50 * th["T_50"]) / 30

    ## NDJ means
    T_sub = get_ndj(T_sub)

    return T_sub


def get_subsurface_narrow():
    """
    Nino 3 temperature over 50-80 m, 1.5S-1.5N (the consolidated equatorial
    section), ensemble mean, NDJ.

    Returns:
        - T_sub (xr.DataArray): temperature (deg C), dim "year"
    """

    ## ensemble-mean scores (time, mode) and patterns (mode, z_t, longitude)
    forced, _ = src.data.load_eofs(["T"])

    ## average the patterns over 50-80 m (levels centred at 55, 65 and 75 m)
    ## and Nino 3 longitudes; the reconstruction is linear, so this equals
    ## averaging the reconstructed section
    comp = forced["T_comp"].sel(z_t=slice(50, 80), longitude=NINO3_LONS)
    comp = comp.mean(["z_t", "longitude"])

    ## reconstruct: sum over modes of scores times patterns (deg C)
    T_sub = xr.dot(forced["T"], comp, dim="mode")

    ## NDJ means
    T_sub = get_ndj(T_sub)

    return T_sub


def get_upwelling_narrow():
    """
    Mean vertical velocity at 50 m in Nino 3, 1.5S-1.5N (the consolidated
    equatorial section), ensemble mean, NDJ.

    Returns:
        - w (xr.DataArray): vertical velocity (CESM's units; positive upward),
          dim "year"
    """

    ## ensemble-mean scores (time, mode) and patterns (mode, z_t, longitude)
    forced, _ = src.data.load_eofs(["w"])

    ## average the patterns over the levels either side of 50 m (45 and 55 m)
    ## and Nino 3 longitudes; the reconstruction is linear
    comp = forced["w_comp"].sel(z_t=slice(40, 60), longitude=NINO3_LONS)
    comp = comp.mean(["z_t", "longitude"])

    ## reconstruct: sum over modes of scores times patterns
    w = xr.dot(forced["w"], comp, dim="mode")

    ## NDJ means
    w = get_ndj(w)

    return w


def get_window_mean(x):
    """
    20-year causal mean of an annual series.

    Args:
        - x (xr.DataArray): annual series, dim "year"

    Returns:
        - xm (xr.DataArray): smoothed series (NaN for the first 19 years)
    """

    ## trailing window, as in get_nino3_extremes
    xm = x.rolling(year=WINDOW_YEARS, center=False).mean()

    return xm


if __name__ == "__main__":

    ## ---- data ----
    data_fp = pathlib.Path(os.environ["DATA_FP"], "cesm")

    ## Nino 3 SST: the ensemble mean plus each member's anomaly from it (deg C),
    ## dims (member, time); then NDJ means
    emean = xr.open_dataset(data_fp / "Th_emean.nc")
    anom = xr.open_dataset(data_fp / "Th_anom.nc")
    T3 = (emean["T_3"] + anom["T_3"]).load()
    T3_ndj = get_ndj(T3)

    ## ---- the caps ----
    ## 20-year max, min and mean of NDJ SST, and the subsurface (two bands) over
    ## the same windows (deg C)
    ext = get_nino3_extremes(T3_ndj)
    ext["sub_wide"] = get_window_mean(get_subsurface_wide())
    ext["sub_narrow"] = get_window_mean(get_subsurface_narrow())

    ## upwelling at 50 m over the same windows, relative to the first window
    w_bar = get_window_mean(get_upwelling_narrow())
    w_rel = w_bar / w_bar.dropna("year").isel(year=0)

    ## changes since the reference period (K)
    dext = ext - ext.sel(year=REF_YEARS).mean()

    ## distances (K): warm side, cold side, and surface minus subsurface
    warm_side = ext["max"] - ext["mean"]
    cold_side = ext["mean"] - ext["min"]
    vert_wide = ext["mean"] - ext["sub_wide"]
    vert_narrow = ext["mean"] - ext["sub_narrow"]

    ## the narrow difference scaled by the relative upwelling (K)
    vert_w = vert_narrow * w_rel

    ## ---- key numbers ----
    ## distances every 20 years, and the year of each side's largest value
    for year in range(1880, 2100, 20):
        print(
            f"  {year}: max - mean {float(warm_side.sel(year=year)):.2f} K, "
            f"mean - min {float(cold_side.sel(year=year)):.2f} K, "
            f"mean - sub (5S-5N) {float(vert_wide.sel(year=year)):.2f} K, "
            f"mean - sub (1.5S-1.5N) {float(vert_narrow.sel(year=year)):.2f} K, "
            f"x w/w0 {float(vert_w.sel(year=year)):.2f} K "
            f"(w/w0 {float(w_rel.sel(year=year)):.2f})"
        )
    print(f"warm side largest in {int(warm_side.idxmax())}")
    print(f"cold side largest in {int(cold_side.idxmax())}")

    ## ---- figure ----
    fig, axs = plt.subplots(
        3, 1, figsize=(6.5, 7.5), sharex=True, height_ratios=[1, 1, 0.6]
    )

    ## (a) changes of the four curves
    ax = axs[0]
    ax.plot(dext["year"], dext["max"], c="C3", label="20-yr max (SST)")
    ax.plot(dext["year"], dext["mean"], c="k", label="20-yr mean (SST)")
    ax.plot(dext["year"], dext["min"], c="C0", label="20-yr min (SST)")
    ax.plot(dext["year"], dext["sub_wide"], c="gray", ls="--", label="50-80 m, 5S-5N")
    ax.plot(
        dext["year"], dext["sub_narrow"], c="gray", ls=":", label="50-80 m, 1.5S-1.5N"
    )
    ax.axhline(0, c="k", lw=0.5)
    ax.set_ylabel("change since 1960-80 (K)")
    ax.set_title("(a) Niño 3 temperature, NDJ", loc="left", fontsize=10)

    ## (b) distances
    ax = axs[1]
    ax.plot(warm_side["year"], warm_side, c="C3", label="max $-$ mean")
    ax.plot(cold_side["year"], cold_side, c="C0", label="mean $-$ min")
    ax.plot(
        vert_wide["year"], vert_wide, c="gray", ls="--", label="mean $-$ 50-80 m, 5S-5N"
    )
    ax.plot(
        vert_narrow["year"],
        vert_narrow,
        c="gray",
        ls=":",
        label="mean $-$ 50-80 m, 1.5S-1.5N",
    )
    ax.plot(
        vert_w["year"],
        vert_w,
        c="k",
        ls=":",
        label=r"mean $-$ 50-80 m, 1.5S-1.5N, $\times\ \bar w / \bar w_0$",
    )
    ax.set_ylabel("distance (K)")
    ax.set_title("(b) Distances", loc="left", fontsize=10)

    ## (c) relative upwelling
    ax = axs[2]
    ax.plot(w_rel["year"], w_rel, c="k", label=r"$\bar w / \bar w_0$ at 50 m")
    ax.set_ylabel("ratio")
    ax.set_title("(c) Upwelling, relative to the first window", loc="left", fontsize=10)
    ax.set_xlabel("year (end of the 20-yr causal window)")
    ax.set_xlim(1870, 2100)

    ## legends
    for ax in axs:
        ax.legend(fontsize=7, loc="upper left")

    ## save
    fig.tight_layout()
    src.plot.save_fig(fig, "nino3_caps", subdir=SUBDIR, png=True)
