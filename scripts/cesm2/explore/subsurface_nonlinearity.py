"""
Is subsurface temperature in Niño 3 a nonlinear function of thermocline depth,
and does that nonlinearity reach the mixed layer more as the thermocline shoals
(#13)?

The idea: at a fixed depth above the thermocline, the mean temperature profile
is concave (the vertical gradient grows with depth toward the thermocline). An
upward displacement of the thermocline then brings water from where the
gradient is steeper than a downward displacement of the same size does, so the
temperature at that depth responds more to shoaling than to deepening: a
negative quadratic term, and negative skewness. Below the thermocline's
inflection the profile is convex and the sign flips. Whether the mixed-layer
base sits above or below the inflection, and how that changes under warming,
decides what the mixed layer feels.

For each season (DJF, MAM, JJA, SON) and 40-year window (centred on 1870, 2010
and 2080), with seasonal means pooled over the 100 members and the years of
the window:
    - the mean temperature profile in Niño 3 (ensemble mean, from the
      equatorial section "T" averaged over 5S-5N (consolidated_05), 5-305 m,
      averaged over 150W-90W),
      its vertical gradient, and the depth of the steepest gradient (the
      thermocline); the mean mixed-layer depth (CESM2 mlotst, Niño 3)
    - the skewness of the temperature anomalies (ensemble mean removed) at
      each depth
    - a quadratic fit of the temperature anomaly at each depth on the Niño 3
      SST anomaly (the RO's T, Th_anom.nc) standardized in each season and
      window, x: T'(z) = c0 + c1 x + c2 x^2. c2 (K) is the asymmetry of the
      response: T'(+1 sd) + T'(-1 sd) = 2 (c0 + c2), and c0 is small.
      Negative c2: at that depth, La Niña is colder than El Niño is warm, for
      SST anomalies of the same size. Near the surface T' ~ SST', so c2 ~ 0
      there by construction
    - the temperature anomaly at the mean mixed-layer base (interpolated in
      depth) against the SST anomaly, as a scatter

The Niño 3 SSH anomaly is also cached, for a fit on a thermocline proxy.

Figures, one column per season, the three windows overlaid (depth down):
    - subsurface_profiles: rows are the mean temperature, its vertical
      gradient (-dT/dz), the skewness of the anomalies, and c2; dots mark the
      mean mixed-layer depth, crosses the thermocline
    - subsurface_scatter: the temperature anomaly at the mixed-layer base
      against the standardized SST anomaly, 4 seasons x 3 windows, with the
      quadratic fit (red), means in 0.5 sd bins (black), and c1, c2 printed

Cache: Niño 3 monthly series (temperature anomaly profile, forced
temperature profile, mixed-layer depth, SST and SSH anomalies) in
CACHE_FP/structure/subsurface_nino3.nc (set RECOMPUTE = True to rebuild).

Outputs, in SAVE_FP/structure/: subsurface_profiles.png/pdf and
subsurface_scatter.png/pdf.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set; on a
compute node):
    python explore/subsurface_nonlinearity.py
"""

import pathlib
import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.data
import src.utils

## window centres (years) and window length (months), as in the RO analysis
YEARS = [1870, 2010, 2080]
WINDOW_SIZE = 480

## seasons: name -> first month (src.data.get_season)
SEASONS = dict(DJF=12, MAM=3, JJA=6, SON=9)

## Niño 3 longitudes (degrees east) for the temperature section
NINO3_LONS = slice(210, 270)

## bins of the standardized SST anomaly for the binned means, and the fewest
## samples a bin needs to be plotted
BIN_EDGES = np.arange(-4, 4.01, 0.5)
MIN_BIN_COUNT = 20

## colors of the windows (as in eof_by_window.py)
COLORS = {1870: "tab:blue", 2010: "tab:orange", 2080: "tab:red"}

## output folder (under SAVE_FP) and cache subfolder (under CACHE_FP)
SUBDIR = "structure"
RECOMPUTE = False


def compute_series():
    """
    Niño 3 monthly series for the whole record: the temperature anomaly
    profile, the ensemble-mean temperature profile, the ensemble-mean
    mixed-layer depth, and the SST and SSH anomalies.

    Returns:
        - ds (xr.Dataset):
            - "T_anom" (K): temperature anomaly (ensemble mean removed),
              dims (member, time, z_t)
            - "T_forced" (degC): ensemble-mean temperature, dims (time, z_t)
            - "mld" (m): ensemble-mean mixed-layer depth, dims (time,)
            - "sst_anom" (K): Niño 3 SST anomaly (the RO's T), dims
              (member, time)
            - "ssh_anom" (cm): SSH anomaly, dims (member, time)
    """

    ## EOF scores and patterns of the equatorial temperature section averaged
    ## over 5S-5N (consolidated_05; the default consolidated section covers
    ## only 1.5S-1.5N); the patterns have dims (mode, z_t, longitude), with no
    ## latitude weighting
    forced, anom = src.utils.load_consolidated_05()

    ## average the patterns over Niño 3 longitudes first (the reconstruction
    ## is linear, so this equals averaging the reconstructed section)
    comp_anom = anom["T_comp"].sel(longitude=NINO3_LONS).mean("longitude")
    comp_forced = forced["T_comp"].sel(longitude=NINO3_LONS).mean("longitude")

    ## temperature profiles: sum over modes of scores times patterns
    T_anom = xr.dot(anom["T"], comp_anom, dim="mode")
    T_forced = xr.dot(forced["T"], comp_forced, dim="mode")

    ## ensemble-mean mixed-layer depth in Niño 3 (m)
    mld = src.data.load_mld(region="3")

    ## Niño 3 SST anomaly, the RO's T (ensemble mean removed; K)
    sst_anom = src.data.load_nino_anom("sst")["T_3"]

    ## Niño 3 SSH anomaly (ensemble mean removed; cm)
    ssh_anom = src.data.load_region_avg("ssh", region="3")

    ## one dataset, transposed for readability
    ds = xr.Dataset(
        dict(
            T_anom=T_anom.transpose("member", "time", "z_t"),
            T_forced=T_forced.transpose("time", "z_t"),
            mld=mld,
            sst_anom=sst_anom.transpose("member", "time"),
            ssh_anom=ssh_anom.transpose("member", "time"),
        )
    )

    return ds


def get_skewness(x, dims):
    """
    Sample skewness (third central moment over the cube of the standard
    deviation).

    Args:
        - x (xr.DataArray): data
        - dims (list of str): sample dimensions

    Returns:
        - skew (xr.DataArray): skewness, dims (x's other dims)
    """

    ## departures from the sample mean
    dev = x - x.mean(dims)

    ## second and third central moments
    m2 = (dev**2).mean(dims)
    m3 = (dev**3).mean(dims)

    ## skewness
    skew = m3 / m2**1.5

    return skew


def fit_quadratic(y, h, dims):
    """
    Least-squares fit y = c0 + c1 h + c2 h^2, separately for each value of y's
    other dims.

    Args:
        - y (xr.DataArray): response, dims include `dims` (e.g. (member,
          time, z_t))
        - h (xr.DataArray): predictor, dims `dims` (e.g. (member, time))
        - dims (list of str): sample dimensions

    Returns:
        - coefs (xr.DataArray): dims (coef, y's other dims), coef = c0, c1, c2
    """

    ## stack the samples: h as a vector, y as (sample, other)
    h_flat = h.stack(sample=dims).values
    y_stacked = y.stack(sample=dims).transpose("sample", ...)
    y_flat = y_stacked.values.reshape(len(h_flat), -1)

    ## design matrix with columns 1, h, h^2
    X = np.stack([np.ones_like(h_flat), h_flat, h_flat**2], axis=1)

    ## least-squares coefficients, shape (3, number of other points)
    coefs_flat, _, _, _ = np.linalg.lstsq(X, y_flat, rcond=None)

    ## back to a DataArray over y's other dims
    other = y_stacked.isel(sample=0, drop=True)
    coefs = xr.DataArray(
        coefs_flat.reshape((3,) + other.shape),
        dims=("coef",) + other.dims,
        coords=dict(coef=["c0", "c1", "c2"], **other.coords),
    )

    return coefs


def get_diagnostics(series):
    """
    Profiles, skewness and quadratic fits for each season and window.

    Args:
        - series (xr.Dataset): output of compute_series

    Returns:
        - diag (xr.Dataset): dims (season, year, ...):
            - "T_mean" (degC), "dTdz" (-dT/dz, K/m), "skew", "c2" (K): dims
              (season, year, z_t)
            - "mld_mean", "z_thermocline" (m): dims (season, year)
            - "c1_mld", "c2_mld" (K): quadratic fit at the mixed-layer base,
              dims (season, year)
        - samples (dict): (season, year) -> (h, T at the mixed-layer base),
          each a 1-D numpy array of the pooled samples, for the scatter
    """

    ## one dataset per (season, year), then combined
    diag_list = []
    samples = dict()
    for season, start_month in SEASONS.items():
        year_list = []
        for year in YEARS:

            ## seasonal means in the window, full seasons only
            x = src.data.get_season(
                src.data.get_window(series, year, WINDOW_SIZE), start_month
            )

            ## mean profile over the window (degC) and -dT/dz (K/m; z_t is
            ## positive down, so -dT/dz is positive in the thermocline)
            T_mean = x["T_forced"].mean("time")
            dTdz = -T_mean.differentiate("z_t")

            ## thermocline: depth of the steepest gradient
            z_thermocline = dTdz["z_t"][dTdz.argmax("z_t")]

            ## mean mixed-layer depth (m)
            mld_mean = x["mld"].mean("time")

            ## skewness of the anomalies at each depth, pooled over members and
            ## years
            skew = get_skewness(x["T_anom"], ["member", "time"])

            ## Niño 3 SST anomaly standardized in this season and window
            sst = x["sst_anom"]
            h = (sst - sst.mean()) / sst.std()

            ## quadratic fit at each depth
            coefs = fit_quadratic(x["T_anom"], h, ["member", "time"])

            ## temperature anomaly at the mean mixed-layer base (linear
            ## interpolation in depth), and its quadratic fit
            T_mld = x["T_anom"].interp(z_t=float(mld_mean))
            coefs_mld = fit_quadratic(T_mld, h, ["member", "time"])

            ## keep the pooled samples for the scatter
            samples[(season, year)] = (h.values.ravel(), T_mld.values.ravel())

            ## this window's diagnostics
            year_list.append(
                xr.Dataset(
                    dict(
                        T_mean=T_mean,
                        dTdz=dTdz,
                        skew=skew,
                        c2=coefs.sel(coef="c2", drop=True),
                        mld_mean=mld_mean,
                        z_thermocline=z_thermocline.drop_vars("z_t"),
                        c1_mld=coefs_mld.sel(coef="c1", drop=True),
                        c2_mld=coefs_mld.sel(coef="c2", drop=True),
                    )
                ).expand_dims(year=[year])
            )

        ## stack the windows for this season
        diag_list.append(xr.concat(year_list, dim="year").expand_dims(season=[season]))

    ## stack the seasons
    diag = xr.concat(diag_list, dim="season")

    return diag, samples


def plot_profiles(diag):
    """
    Profiles against depth: mean temperature, -dT/dz, skewness of the
    anomalies, and the quadratic coefficient c2; one column per season, the
    windows overlaid. Saved under SAVE_FP/structure/subsurface_profiles.

    Args:
        - diag (xr.Dataset): output of get_diagnostics

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows: variable name and axis label
    rows = [
        ("T_mean", "mean T (°C)"),
        ("dTdz", "−dT/dz (K/m)"),
        ("skew", "skewness of T′"),
        ("c2", "c₂ (K)"),
    ]

    ## one column per season, depth shared down each column
    fig, axs = plt.subplots(
        len(rows), len(SEASONS), figsize=(9, 9), sharey=True, sharex="row"
    )

    ## draw each panel
    for i, (name, label) in enumerate(rows):
        for j, season in enumerate(SEASONS):
            ax = axs[i, j]
            for year in YEARS:
                d = diag.sel(season=season, year=year)

                ## the profile against depth
                ax.plot(d[name], d["z_t"], c=COLORS[year], label=str(year))

                ## the profile's value at the mean mixed-layer depth
                ## (interpolated) and at the thermocline
                x_mld = d[name].interp(z_t=float(d["mld_mean"]))
                x_tc = d[name].sel(z_t=float(d["z_thermocline"]))

                ## mark them: dot for the mixed-layer base, cross for the
                ## thermocline
                ax.plot(x_mld, d["mld_mean"], "o", c=COLORS[year], ms=4)
                ax.plot(x_tc, d["z_thermocline"], "x", c=COLORS[year], ms=5)

            ## zero line for the signed rows
            if name in ["skew", "c2"]:
                ax.axvline(0, c="k", lw=0.5)

            ## labels
            if i == 0:
                ax.set_title(season)
            if j == 0:
                ax.set_ylabel("depth (m)")
            ax.set_xlabel(label)

    ## depth down, top 200 m (the thermocline and above)
    axs[0, 0].set_ylim(200, 0)

    ## legend in the first panel
    axs[0, 0].legend(fontsize=7, frameon=False)

    ## save
    fig.tight_layout()
    save_figure(fig, "subsurface_profiles")

    return fig


def plot_scatter(diag, samples):
    """
    Temperature anomaly at the mean mixed-layer base against the standardized
    Niño 3 SST anomaly, 4 seasons x 3 windows, with the quadratic fit and
    binned means. Saved under SAVE_FP/structure/subsurface_scatter.

    Args:
        - diag (xr.Dataset): output of get_diagnostics
        - samples (dict): output of get_diagnostics

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## rows are seasons, columns windows
    fig, axs = plt.subplots(
        len(SEASONS), len(YEARS), figsize=(8, 9), sharex=True, sharey=True
    )

    ## h values for the fitted curve
    h_line = np.linspace(-3.5, 3.5, 100)

    ## draw each panel
    for i, season in enumerate(SEASONS):
        for j, year in enumerate(YEARS):
            ax = axs[i, j]
            h, T = samples[(season, year)]
            d = diag.sel(season=season, year=year)

            ## all samples
            ax.scatter(h, T, s=1, c="0.7", alpha=0.3, rasterized=True)

            ## means in bins of h with enough samples
            centers = []
            means = []
            for k in range(len(BIN_EDGES) - 1):

                ## samples in this bin; skip sparse bins
                in_bin = (h >= BIN_EDGES[k]) & (h < BIN_EDGES[k + 1])
                if in_bin.sum() >= MIN_BIN_COUNT:
                    centers.append(0.5 * (BIN_EDGES[k] + BIN_EDGES[k + 1]))
                    means.append(T[in_bin].mean())
            ax.plot(centers, means, "o", c="k", ms=3)

            ## quadratic fit (c0 recomputed here from the samples' means: c0 =
            ## mean(T) - c1 mean(h) - c2 mean(h^2), with mean(h) = 0)
            c1 = float(d["c1_mld"])
            c2 = float(d["c2_mld"])
            c0 = T.mean() - c2 * (h**2).mean()

            ## the fitted curve
            ax.plot(h_line, c0 + c1 * h_line + c2 * h_line**2, c="tab:red", lw=1)

            ## coefficients and the depth of the layer base
            text = f"c₁ = {c1:.2f} K\nc₂ = {c2:.3f} K\nz = {float(d['mld_mean']):.0f} m"
            ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=7)

            ## zero lines
            ax.axhline(0, c="k", lw=0.5)
            ax.axvline(0, c="k", lw=0.5)

            ## labels
            if i == 0:
                ax.set_title(str(year))
            if j == 0:
                ax.set_ylabel(f"{season}\nT′ at MLD base (K)")
            if i == len(SEASONS) - 1:
                ax.set_xlabel("Niño 3 SST′ (sd)")

    ## save
    fig.tight_layout()
    save_figure(fig, "subsurface_scatter")

    return fig


def save_figure(fig, name):
    """
    Save a figure as PNG and PDF under SAVE_FP/structure/.

    Args:
        - fig (matplotlib.figure.Figure): the figure
        - name (str): file name without extension

    Returns:
        - None
    """

    ## output folder, created if needed
    out_dir = pathlib.Path(os.environ["SAVE_FP"], SUBDIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    ## both formats
    fig.savefig(out_dir / f"{name}.png", dpi=150)
    fig.savefig(out_dir / f"{name}.pdf")


if __name__ == "__main__":

    ## Niño 3 monthly series (cached)
    fp = src.data.get_cache_fp(SUBDIR, "subsurface_nino3.nc")
    series = src.data.load_or_compute(fp, compute_series, recompute=RECOMPUTE)

    ## diagnostics by season and window
    diag, samples = get_diagnostics(series)

    ## the numbers behind the figures, for the record
    print(
        diag[["mld_mean", "z_thermocline", "c1_mld", "c2_mld"]].to_dataframe().round(3)
    )

    ## figures
    plot_profiles(diag)
    plot_scatter(diag, samples)
