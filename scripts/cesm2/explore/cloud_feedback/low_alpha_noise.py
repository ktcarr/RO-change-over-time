import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    ## arrays and labelled arrays
    import numpy as np
    import xarray as xr

    ## plotting and map projections
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    ## registers cmocean's colormaps with matplotlib ("cmo.balance")
    import cmocean

    ## this project's modules: data loading, plotting, RO fits
    import src.data
    import src.plot
    import src.ro

    ## older general utilities (map setup, boxes)
    import src.utils

    return ccrs, mo, np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Why is the low-cloud $\alpha_1^*$ change map noisy? (CESM2)

    Issue #10, step 1. In `cloud_level_maps_alpha1` (`cloud_level_maps.py`), the
    change 1870 → 2010 of low cloud's part of the local $\alpha_\text{cloud}$,
    $\alpha_1^*$, is patchy: blobs inside Niño 3 and a band to its south. Its Niño 3
    mean is the drop that the story attributes to $k$ (section 5 of
    `cloud_feedback_story.md`).

    - **Definitions** (as `alpha_cloud_local.py`, "local" variant, model
      "linear, L M High\*"): at each grid point, in each window and calendar
      month, the cloud shortwave effect (a warming rate of a 50 m mixed layer)
      is regressed on the three cloud fractions, $Q^* = -\sum_i k_i C_i + r$, and
      each part $-k_i C_i$ is fitted on the Niño 3 $T$ (non-dimensional) as
      $-(\alpha_1 T + \alpha_2 T^2 + \alpha_3 T^3)$. The low-cloud fraction's own
      cubic fit on $T$ is $C = \beta_1 T + \beta_2 T^2 + \beta_3 T^3$
      (`cloud_response_maps.py`; fraction per unit of non-dimensional $T$).
    - **Split:** by month, $\alpha_1^* = 100\,k\,\beta_1$ (k per % of cloud,
      $\beta$ per fraction), so the change splits exactly into
      $\Delta k\,\beta + k\,\Delta\beta + \Delta k\,\Delta\beta$ (1870 values
      without $\Delta$). Each piece is averaged over June-December, like the map.
    - **Noise or signal:** $\beta_1$ is refitted on two halves of the ensemble
      (even and odd members; interleaved, because members 1-50 and 51-100 have
      different biomass-burning forcing), and $k\,\Delta\beta$ is mapped for each
      half with the full ensemble's 1870 $k$.
    - **Windows:** 1870 is 1850-1889, 2010 is 1990-2029. The changes here are raw
      (not per K of tropical warming, unlike `cloud_level_maps.py`'s 0.68 K).

    **Inputs:** the caches `CACHE_FP/cloud_feedback/alpha_cloud_local.nc`
    (`alpha_cloud_local.py`) and `cloud_response_maps_coef.nc`
    (`cloud_response_maps.py`), and the consolidated low-cloud field for the
    halves (cached as `low_beta_halves.nc`).

    **Outputs** (`SAVE_FP/cloud_feedback/figs/`): `low_alpha_noise_split`,
    `low_alpha_noise_halves`.
    """)
    return


@app.cell
def _():
    ## the windows compared (earlier, later)
    YEARS = [1870, 2010]

    ## calendar months averaged: June-December
    SEASON = [6, 7, 8, 9, 10, 11, 12]

    ## the local model and part (alpha_cloud_local.py's labels)
    MODEL = "lin_mid"
    PART = "low"

    ## the two halves of the ensemble: even and odd members
    HALVES = dict(even=list(range(0, 100, 2)), odd=list(range(1, 100, 2)))

    ## set True to refit the halves' beta maps (otherwise read the cache)
    RECOMPUTE = False

    ## Niño 3 box (degrees east, degrees north)
    NINO3_LONS = slice(210, 270)
    NINO3_LATS = slice(-5, 5)

    ## the band over which maps are compared (degrees north)
    COMPARE_LATS = slice(-15, 15)

    ## contour levels (yr^-1; an odd number of bins, so zero is white)
    LEVELS = [
        -0.33,
        -0.27,
        -0.21,
        -0.15,
        -0.09,
        -0.03,
        0.03,
        0.09,
        0.15,
        0.21,
        0.27,
        0.33,
    ]

    ## map extent (degrees east, degrees north)
    LON_RANGE = (101, 299)
    MAX_LAT = 29
    return (
        COMPARE_LATS,
        HALVES,
        LEVELS,
        LON_RANGE,
        MAX_LAT,
        MODEL,
        NINO3_LATS,
        NINO3_LONS,
        PART,
        RECOMPUTE,
        SEASON,
        YEARS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The split of the change into $k$ and $\beta$
    """)
    return


@app.cell
def _(MODEL, PART, SEASON, YEARS, src, xr):
    def load_cache(name, script):
        """
        Open another script's cache, or stop with a message naming that script.

        Args:
            - name (str): file name under CACHE_FP/cloud_feedback
            - script (str): the script that writes it

        Returns:
            - ds (xr.Dataset): the cached results
        """

        ## path of the cache
        fp = src.data.get_cache_fp("cloud_feedback", name)

        ## if it's missing, say which script makes it
        if fp.is_file():
            ds = xr.open_dataset(fp)
        else:
            raise FileNotFoundError(f"{fp} is missing: run {script} first")

        return ds

    ## low cloud's part alpha* and its k, by month, dims (year, month, latitude,
    ## longitude); k per % of cloud fraction
    _local = load_cache("alpha_cloud_local.nc", "alpha_cloud_local.py")
    alpha_low = _local["alpha_map"].sel(model=MODEL, part=PART, param="T1").load()
    k_low = _local["k_map"].sel(model=MODEL, predictor="L").load()

    ## low cloud's response beta_1 (fraction per unit of non-dimensional T), by
    ## month, same dims
    _coef = load_cache("cloud_response_maps_coef.nc", "cloud_response_maps.py")
    beta_low = _coef["cldlow"].sel(param="T1").rename(cycle="month").load()

    ## check the identity alpha* = 100 k beta (k per %, beta per fraction): the
    ## largest difference over all windows, months and points
    _gap = float(abs(alpha_low - 100 * k_low * beta_low).max())
    print(f"max |alpha* - 100 k beta| = {_gap:.1e} yr^-1")

    ## the two windows' values
    k0, k1 = k_low.sel(year=YEARS[0]), k_low.sel(year=YEARS[1])
    beta0, beta1 = beta_low.sel(year=YEARS[0]), beta_low.sel(year=YEARS[1])

    ## the change and its three pieces, each averaged over the season (yr^-1)
    _pieces = dict(
        change=alpha_low.sel(year=YEARS[1]) - alpha_low.sel(year=YEARS[0]),
        dk_beta=100 * (k1 - k0) * beta0,
        k_dbeta=100 * k0 * (beta1 - beta0),
        dk_dbeta=100 * (k1 - k0) * (beta1 - beta0),
    )
    split = xr.Dataset(_pieces).sel(month=SEASON).mean("month")
    return k0, split


@app.cell
def _(COMPARE_LATS, NINO3_LATS, NINO3_LONS, np, split):
    ## Niño 3 mean and RMS over the comparison band of each piece (yr^-1)
    for _name in split.data_vars:
        _n3 = float(split[_name].sel(latitude=NINO3_LATS, longitude=NINO3_LONS).mean())
        _rms = float(np.sqrt((split[_name].sel(latitude=COMPARE_LATS) ** 2).mean()))
        print(f"{_name:>9}: Nino 3 mean {_n3:+.3f}, RMS over 15S-15N {_rms:.3f} yr^-1")
    return


@app.cell
def _(LEVELS, LON_RANGE, MAX_LAT, NINO3_LATS, NINO3_LONS, ccrs, plt, src):
    def plot_maps(fields, titles, name, ncols=2):
        """
        Maps of several fields on one shared diverging color scale, with the
        Niño 3 box, and save the figure.

        Args:
            - fields (list of xr.DataArray): fields, dims (latitude, longitude)
            - titles (list of str): one per field
            - name (str): figure file name
            - ncols (int): maps per row

        Returns:
            - fig (matplotlib Figure): the figure
        """

        ## grid of map axes, centered on the Pacific
        nrows = int(-(-len(fields) // ncols))
        fig, axs = plt.subplots(
            nrows,
            ncols,
            figsize=(4.2 * ncols, 1.45 * nrows + 0.7),
            subplot_kw=dict(projection=ccrs.PlateCarree(central_longitude=190)),
            squeeze=False,
        )

        ## one map per field
        for ax, field, title in zip(axs.flat, fields, titles):
            src.utils.plot_setup_pac(ax, max_lat=MAX_LAT, lon_range=LON_RANGE)
            cp = src.plot.plot_field_map(ax, field, LEVELS)

            ## Niño 3 box
            src.utils.plot_box(
                ax,
                lons=[NINO3_LONS.start, NINO3_LONS.stop],
                lats=[NINO3_LATS.start, NINO3_LATS.stop],
                c="m",
                lw=1,
            )
            ax.set_title(title, fontsize=9)

        ## one colorbar for all maps, added after the panels
        fig.colorbar(
            cp,
            ax=axs,
            orientation="horizontal",
            shrink=0.5,
            pad=0.06,
            label=r"$\alpha_1^*$ change, Jun-Dec (yr$^{-1}$)",
        )

        ## save (PDF and PNG)
        src.plot.save_fig(fig, name, subdir="cloud_feedback/figs", png=True)

        return fig

    return (plot_maps,)


@app.cell
def _(plot_maps, split):
    ## the change and its three pieces
    plot_maps(
        [split["change"], split["dk_beta"], split["k_dbeta"], split["dk_dbeta"]],
        [
            r"(a) $\Delta\alpha_1^*$, low cloud, 1870 → 2010",
            r"(b) $\Delta k\,\beta$",
            r"(c) $k\,\Delta\beta$",
            r"(d) $\Delta k\,\Delta\beta$",
        ],
        "low_alpha_noise_split",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Is $k\,\Delta\beta$ noise? Two halves of the ensemble
    """)
    return


@app.cell
def _(HALVES, RECOMPUTE, YEARS, np, src, xr):
    def _compute_halves():
        """
        Low cloud's beta_1 at each grid point, refitted on each half of the
        ensemble, in each compared window and calendar month (as
        cloud_response_maps.py, but for a subset of members).

        Returns:
            - beta (xr.Dataset): "beta1", beta_1 (fraction per unit of
              non-dimensional T), dims (half, year, month, latitude, longitude)
        """

        ## windowed, non-dimensional Niño 3 T, dims (member, year, time); each
        ## window and month centered on its mean, as cloud_response_maps.py
        data, _ = src.ro.load_ro_data(t_var="T_3", remove_median=False)

        ## label the 12 fits by calendar month
        cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

        ## each half, then each window (one window's field in memory at a time)
        by_half = []
        for members in HALVES.values():
            by_year = []
            for year in YEARS:

                ## the half's low-cloud anomalies (fraction), dims (year, member,
                ## time, latitude, longitude)
                cloud = src.data.load_window_field(["cldlow"], year, members=members)
                cloud = cloud["cldlow"].load()

                ## remove the half's mean for each calendar month and point
                center = cloud.groupby("time.month").mean(["time", "member"])
                cloud = cloud.groupby("time.month") - center

                ## the same members' T in this window
                T = data["T_3"].sel(year=[year], member=members)

                ## cubic fit; fit_alpha returns minus the coefficients
                coef = -src.ro.fit_alpha(T, cloud, cycle=cycle)
                by_year.append(coef.sel(param="T1", drop=True))
            by_half.append(xr.concat(by_year, dim="year"))

        ## stack the halves, and name the month dimension as the other caches'
        beta = xr.concat(by_half, dim=xr.DataArray(list(HALVES), dims="half"))
        beta = beta.rename(cycle="month").to_dataset(name="beta1")

        return beta

    ## read the cache, or compute and cache
    beta_halves = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "low_beta_halves.nc"),
        _compute_halves,
        recompute=RECOMPUTE,
    )["beta1"]
    return (beta_halves,)


@app.cell
def _(
    COMPARE_LATS,
    HALVES,
    NINO3_LATS,
    NINO3_LONS,
    SEASON,
    YEARS,
    beta_halves,
    k0,
    np,
    split,
    xr,
):
    ## k Delta beta for each half, with the full ensemble's 1870 k (yr^-1), Jun-Dec
    _dbeta = beta_halves.sel(year=YEARS[1]) - beta_halves.sel(year=YEARS[0])
    k_dbeta_halves = (100 * k0 * _dbeta).sel(month=SEASON).mean("month")

    ## compare the halves over the band: pattern correlation, and the RMS of
    ## half the difference (an estimate of the full ensemble's noise) against
    ## the RMS of the full ensemble's field
    _a = k_dbeta_halves.sel(half="even", latitude=COMPARE_LATS)
    _b = k_dbeta_halves.sel(half="odd", latitude=COMPARE_LATS)
    _full = split["k_dbeta"].sel(latitude=COMPARE_LATS)

    ## pattern correlation of the two halves' maps
    _corr = float(xr.corr(_a, _b))

    ## noise: half the difference between the halves; signal: the full map
    _noise = float(np.sqrt((((_a - _b) / 2) ** 2).mean()))
    _signal = float(np.sqrt((_full**2).mean()))

    ## report both
    print(f"k dbeta, halves over 15S-15N: pattern correlation {_corr:.2f}")
    print(
        f"  RMS of (even - odd)/2: {_noise:.3f} yr^-1; RMS of the full field: {_signal:.3f}"
    )

    ## Niño 3 means of each half
    for _h in HALVES:
        _n3 = float(
            k_dbeta_halves.sel(
                half=_h, latitude=NINO3_LATS, longitude=NINO3_LONS
            ).mean()
        )
        print(f"  {_h}: Nino 3 mean {_n3:+.3f} yr^-1")
    return (k_dbeta_halves,)


@app.cell
def _(k_dbeta_halves, plot_maps, split):
    ## the two halves, the full ensemble, and half their difference
    plot_maps(
        [
            k_dbeta_halves.sel(half="even"),
            k_dbeta_halves.sel(half="odd"),
            split["k_dbeta"],
            (k_dbeta_halves.sel(half="even") - k_dbeta_halves.sel(half="odd")) / 2,
        ],
        [
            r"(a) $k\,\Delta\beta$, even members",
            r"(b) $k\,\Delta\beta$, odd members",
            r"(c) $k\,\Delta\beta$, all members",
            "(d) (even − odd) / 2",
        ],
        "low_alpha_noise_halves",
    )
    return


if __name__ == "__main__":
    app.run()
