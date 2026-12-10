import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    ## arrays and labelled arrays
    import numpy as np
    import xarray as xr

    ## plotting
    import matplotlib.pyplot as plt

    ## registers cmocean's colormaps with matplotlib ("cmo.dense_r")
    import cmocean

    ## environment variables (SAVE_FP)
    import os

    ## this project's modules: data loading and plotting
    import src.data
    import src.plot

    ## RO fits, and statistics (regressions by month)
    import src.ro
    import src.stats

    ## older general utilities (windowing)
    import src.utils

    return mo, os, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cloud feedback with the RO's own fit (CESM2)

    Issue #10, steps 2-3. Do the results of `cloud_feedback_story.md` (sections
    1-6) hold when the shortwave feedback and its cloud parts are fitted the way
    the RO case `ac1` fits α?

    - **By month** (the story's fit, the reference): in each 40-year window and
      calendar month, a flux's warming rate $Q$ (50 m mixed layer) is fitted on
      the Niño 3 $T$ alone, $Q = -(\alpha_1 T + \alpha_2 T^2 + \alpha_3 T^3)$,
      pooling members and years (`src.ro.fit_alpha`).
    - **XRO** (as `ac1`'s α): XRO's fit of $Q$ in place of $dT/dt$, with the RO's
      predictors ($T$, $T^2$, $T^3$, $\hat h$, a constant), one seasonal
      harmonic, centred differences and a lag-2 instrument
      (`src.ro.fit_flux_feedback`, `ac1`'s model and fit settings). The figures
      show its $T$ terms; its $\hat h$ term is printed, not plotted.
    - **Feedback α** (yr⁻¹, K⁻¹ yr⁻¹): minus the coefficients, per K of $T$
      ($\alpha_n$ divided by $T_\text{scale}^{n-1}$). **Positive α damps $T$.**
      $\alpha_2 > 0$: warm anomalies damped more than cold ones.
    - **Fluxes:** all-sky net shortwave `fsns`, clear-sky `fsnsc`, and the cloud
      effect `swcre` = `fsns` − `fsnsc`, giving $\alpha_\text{SW}$,
      $\alpha_\text{clear}$, $\alpha_\text{cloud}$.
    - **Cloud parts** (as `alpha_cloud_decomposition.py`): in each window and
      calendar month, swcre $= -(k_\text{low} C_\text{low} + k_\text{mid}
      C_\text{mid} + k_\text{high*}\,\text{High*}) + r$, with High* = high cloud
      minus its regression on mid cloud. $k$ stays this by-month regression in
      both methods (a same-month radiative relation). Each part $-k_i C_i$ and
      the residual $r$ is fitted on $T$ by both methods; both are linear in
      $Q$, so the parts add up to $\alpha_\text{cloud}$ exactly in each.
    - **Cloud response β** (% K⁻¹, % K⁻²): the same fits of the cloud fraction
      (with the sign of a response: positive is more cloud over warm water).
      By month, α* = k·β/(ρc_pH) exactly; with the XRO fit only approximately.
    - **Jun-Dec**: the mean of the June-December values; **annual**: of all 12.
    - **Member spread** (XRO α_cloud only): 10th-90th percentiles of the fit to
      each member alone.

    **Outputs** (`SAVE_FP/cloud_feedback/figs/`): `xro_sw_over_time`,
    `xro_parts_by_month`, `xro_recon_over_time`, `xro_parts_over_time`,
    `xro_level_low`, `xro_level_mid`, `xro_h_term_over_time`. Fits cached in
    `CACHE_FP/cloud_feedback/xro_fit_robustness.nc`.
    """)
    return


@app.cell
def _(src):
    ## the RO case whose α settings are used
    CASE = "ac1"

    ## mixed-layer depth (m), as ac1
    H_ML = 50

    ## set True to refit (otherwise read the cache)
    RECOMPUTE = False

    ## seasons: all months, and June-December
    SEASONS = {"Annual": list(range(1, 13)), "Jun-Dec": [6, 7, 8, 9, 10, 11, 12]}

    ## windows in the by-month figure; the first is the reference of the changes
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## the fluxes of section 1
    FLUX_TYPES = ["fsns", "fsnsc", "swcre"]
    FLUX_LABELS = dict(fsns="All-sky SW", fsnsc="Clear-sky SW", swcre="Cloud SW effect")

    ## the parts of alpha_cloud, and their labels
    PARTS = ["total", "cldlow", "cldmed", "cldhgh", "resid"]
    PART_LABELS = dict(
        total=r"$\alpha_\text{cloud}$",
        cldlow="Low",
        cldmed="Mid",
        cldhgh="High*",
        resid="Residual",
        recon="Low + mid + High*",
    )

    ## the two methods: name -> (label, line style)
    METHODS = dict(month=("By month (story)", "--"), xro=("XRO (ac1)", "-"))

    ## colors of the parts (as alpha_cloud_decomposition.py)
    COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )

    ## alpha_cloud, the residual and the reconstruction
    COLORS["total"] = "magenta"
    COLORS["resid"] = "0.6"
    COLORS["recon"] = "darkorange"

    ## quantiles of the spread over single-member fits
    QUANTILES = [0.1, 0.9]
    return (
        CASE,
        COLORS,
        FLUX_LABELS,
        FLUX_TYPES,
        H_ML,
        METHODS,
        PARTS,
        PART_LABELS,
        QUANTILES,
        RECOMPUTE,
        REF_YEAR,
        SEASONS,
        YEARS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data: T, ĥ, the fluxes, the cloud fractions and the parts
    """)
    return


@app.cell
def _(CASE, FLUX_TYPES, H_ML, src):
    ## ac1's RO data (non-dimensional T and h_hat, dims (member, year, time)),
    ## T's scale (K), model and fit settings
    data, T_scale, model, fit_kwargs = src.ro.load_case(CASE)

    ## the shortwave fluxes as non-dimensional warming rates, centred like T
    ## (each window and calendar month's mean removed, as ac1: remove_median False)
    Q = src.ro.load_ro_flux_data(
        T_scale, flux_types=FLUX_TYPES, H=H_ML, remove_median=False
    ).load()
    return Q, T_scale, data, fit_kwargs, model


@app.cell
def _(H_ML, Q, T_scale, src, xr):
    ## cloud shortwave effect (W m^-2) and cloud fractions (%) over Niño 3,
    ## dims (member, time)
    _obs = xr.Dataset()
    _obs["swcre"] = src.data.load_F("swcre", region="3")
    for _v in src.data.CLOUD_VARNAMES:
        _obs[_v] = 100 * src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); full windows only
    _obs = src.utils.get_windowed(
        _obs, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    _obs = _obs.sel(year=slice(None, src.ro.LAST_YEAR))

    ## remove each window and calendar month's mean (over members and years)
    _center = _obs.groupby("time.month").mean(["time", "member"])
    _obs = (_obs.groupby("time.month") - _center).load()

    ## High*: high cloud minus its regression on mid cloud (by window and month)
    clouds = _obs[src.data.CLOUD_VARNAMES].copy()
    clouds["cldhgh"], _ = src.stats.remove_regression_by_month(
        _obs["cldhgh"], _obs["cldmed"]
    )

    ## k (W m^-2 %^-1), dims (year, month, predictor), from -swcre so k > 0
    _X = clouds.to_dataarray(dim="predictor").transpose(
        "member", "year", "time", "predictor"
    )
    k, _ = src.stats.regress_by_month(_X, -_obs["swcre"])

    ## parts of swcre (W m^-2): -k_i C_i with the sample's window and month's k
    _parts_F = dict()
    for _v in src.data.CLOUD_VARNAMES:
        _C = clouds[_v].groupby("time.month")
        _parts_F[_v] = -(_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

    ## the residual and the total
    _parts_F["resid"] = _obs["swcre"].copy()
    for _v in src.data.CLOUD_VARNAMES:
        _parts_F["resid"] = _parts_F["resid"] - _parts_F[_v]
    _parts_F["total"] = _obs["swcre"]

    ## as non-dimensional warming rates of the mixed layer, aligned with T's
    ## coordinates
    Q_parts = xr.Dataset()
    for _name, _F in _parts_F.items():
        Q_parts[_name] = src.data.flux_to_tendency(_F, H=H_ML) / T_scale
    Q_parts = Q_parts.transpose("member", "year", "time")

    ## check: the total part is the same series as load_ro_flux_data's swcre
    _gap = float(abs(Q_parts["total"] - Q["swcre"]).max())
    print(f"max |swcre part - load_ro_flux_data swcre| = {_gap:.1e}")
    return Q_parts, clouds, k


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The fits
    """)
    return


@app.cell
def _(
    Q,
    Q_parts,
    RECOMPUTE,
    T_scale,
    clouds,
    data,
    fit_kwargs,
    model,
    src,
    xr,
):
    def fit_xro(Q_one, data_one):
        """
        XRO's fit of one series in place of dT/dt, with ac1's model and settings.

        Args:
            - Q_one (xr.DataArray): the series, dims (member, year, time)
            - data_one (xr.Dataset): the RO data on the same members

        Returns:
            - alpha (xr.DataArray): minus the coefficients, dims (year, cycle,
              param), param T1, T2, T3, h (non-dimensional T)
        """

        ## the fit, then minus its coefficients
        flux_fits = src.ro.fit_flux_feedback(data_one, Q_one, model, fit_kwargs)
        alpha = src.ro.get_alpha(flux_fits)

        return alpha

    def fit_both(Q_one, cycle):
        """
        One series fitted both ways: by month on T alone, and XRO's fit.

        Args:
            - Q_one (xr.DataArray): the series, dims (member, year, time)
            - cycle (xr.DataArray): the XRO fits' cycle coordinate (12 values)

        Returns:
            - alpha (xr.DataArray): minus the coefficients, dims (fit, year,
              cycle, param), method "month" and "xro", param T1, T2, T3, h
              (h is NaN for "month"; non-dimensional T)
        """

        ## XRO's fit
        alpha_xro = fit_xro(Q_one, data)

        ## by month on T alone, labelled with the same cycle; no h term
        alpha_month = src.ro.fit_alpha(data["T_3"], Q_one, cycle=cycle)
        alpha_month = alpha_month.reindex(param=alpha_xro["param"])

        ## stack the methods
        alpha = xr.concat(
            [alpha_month, alpha_xro], dim=xr.DataArray(["month", "xro"], dims="fit")
        )

        return alpha

    def _compute():
        """
        All the fits of this script.

        Returns:
            - fits (xr.Dataset): for each flux ("flux_<name>"), part
              ("part_<name>") and cloud fraction ("beta_<name>"), the fits of
              fit_both; "member_total": XRO's fit of alpha_cloud for each member
              alone, dims (member, year, cycle, param)
        """

        ## the cycle coordinate of XRO's fits, from one fit
        cycle = fit_xro(Q["fsns"], data)["cycle"]

        ## the fluxes, the parts and the cloud fractions (% as the "flux"; the
        ## sign is flipped below, so beta is a response)
        fits = xr.Dataset()
        for _name in Q.data_vars:
            fits[f"flux_{_name}"] = fit_both(Q[_name], cycle)

        ## the parts of the cloud effect
        for _name in Q_parts.data_vars:
            fits[f"part_{_name}"] = fit_both(Q_parts[_name], cycle)

        ## the cloud fractions, with the sign of a response
        for _name in clouds.data_vars:
            fits[f"beta_{_name}"] = -fit_both(clouds[_name], cycle)

        ## XRO's alpha_cloud for each member alone
        by_member = []
        for _m in data["member"].values:
            by_member.append(
                fit_xro(Q_parts["total"].sel(member=[_m]), data.sel(member=[_m]))
            )
        fits["member_total"] = xr.concat(by_member, dim=data["member"])

        return fits

    ## read the cache, or compute and cache
    fits = src.data.load_or_compute(
        src.data.get_cache_fp("cloud_feedback", "xro_fit_robustness.nc"),
        _compute,
        recompute=RECOMPUTE,
    )

    ## per kelvin: the n-th power's coefficient divided by T_scale^(n-1); h's
    ## coefficient is per unit of non-dimensional h_hat
    PER_K = xr.DataArray(
        [1.0, T_scale, T_scale**2, 1.0], coords=dict(param=["T1", "T2", "T3", "h"])
    )
    fits_k = fits / PER_K

    ## the cloud responses are in % (not scaled by T_scale like the warming
    ## rates), so per kelvin they need one more factor of T_scale: % K^-n
    for _name in fits_k.data_vars:
        if _name.startswith("beta_"):
            fits_k[_name] = fits_k[_name] / T_scale
        else:
            pass
    return (fits_k,)


@app.cell
def _(SEASONS, fits_k, src):
    ## checks (largest gaps over windows, months and terms): the parts add up to
    ## alpha_cloud, and clear-sky plus cloud is all-sky, for each method
    _parts = fits_k[["part_cldlow", "part_cldmed", "part_cldhgh", "part_resid"]]
    _sum = sum(_parts[_v] for _v in _parts.data_vars)
    _gap_parts = float(abs(_sum - fits_k["part_total"]).max())

    ## clear-sky plus cloud minus all-sky
    _gap_sw = float(
        abs(fits_k["flux_fsnsc"] + fits_k["flux_swcre"] - fits_k["flux_fsns"]).max()
    )
    print(f"max |sum of parts - alpha_cloud| = {_gap_parts:.1e}")
    print(f"max |alpha_clear + alpha_cloud - alpha_SW| = {_gap_sw:.1e}")

    ## the XRO fits' h term, Jun-Dec mean over windows (yr^-1 per unit h_hat)
    for _v in ["flux_fsns", "flux_swcre", "part_cldlow", "part_cldmed"]:
        _h = src.ro.get_month_mean(
            fits_k[_v].sel(fit="xro", param="h"), SEASONS["Jun-Dec"]
        )
        print(f"{_v} h term, Jun-Dec: {float(_h.min()):+.2f} to {float(_h.max()):+.2f}")
    return


@app.cell
def _(CASE, T_scale, fits_k, os, xr):
    ## check: XRO's alpha_SW is ac1's (alpha.nc's fsns, the same fit), per K
    _ac1 = xr.open_dataset(f"{os.environ['SAVE_FP']}/ro_sensitivity/{CASE}/alpha.nc")
    _ac1 = _ac1["fsns"] / xr.DataArray(
        [1.0, T_scale, T_scale**2, 1.0], coords=dict(param=["T1", "T2", "T3", "h"])
    )

    ## largest gap over windows, months and terms
    _gap = float(abs(fits_k["flux_fsns"].sel(fit="xro") - _ac1).max())
    print(f"max |XRO alpha_SW - ac1's alpha.nc fsns| = {_gap:.1e}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Helpers: seasonal means and line styles
    """)
    return


@app.cell
def _(METHODS, REF_YEAR, src):
    def season_mean(x, months):
        """
        Mean of a fitted seasonal cycle over some calendar months.

        Args:
            - x (xr.DataArray): dims include "cycle" (12 values, January first)
            - months (list of int): calendar months (1-12)

        Returns:
            - mean (xr.DataArray): the same without "cycle"
        """

        ## positions on "cycle" (src.ro.get_month_mean)
        mean = src.ro.get_month_mean(x, months)

        return mean

    def change(x):
        """
        Change since the reference window.

        Args:
            - x (xr.DataArray): dims include "year"

        Returns:
            - dx (xr.DataArray): x minus its value in REF_YEAR
        """

        ## subtract the reference window's value
        dx = x - x.sel(year=REF_YEAR)

        return dx

    def plot_methods(ax, x, color, label=None):
        """
        One quantity's two methods on one axis: by month dashed, XRO solid.

        Args:
            - ax (matplotlib Axes): axis
            - x (xr.DataArray): dims (fit, year) or (fit, cycle)
            - color (str or tuple): line color
            - label (str or None): legend label of the XRO line

        Returns:
            - None
        """

        ## the x axis: windows, or calendar months 1-12
        if "year" in x.dims:
            xs = x["year"].values
        else:
            xs = range(1, 13)

        ## one line per method
        for method, (_, ls) in METHODS.items():
            if method == "xro":
                line_label = label
            else:
                line_label = None
            ax.plot(xs, x.sel(fit=method).values, c=color, ls=ls, label=line_label)

        return

    return change, plot_methods, season_mean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The cloud effect carries the change
    """)
    return


@app.cell
def _(
    COLORS,
    FLUX_LABELS,
    FLUX_TYPES,
    METHODS,
    SEASONS,
    fits_k,
    plot_methods,
    plt,
    season_mean,
    src,
):
    ## alpha_1 and alpha_2 over time (Jun-Dec) of each flux, both methods
    _fig, _axs = plt.subplots(2, 3, figsize=(8, 4.2), sharex=True, sharey="row")
    for _j, _f in enumerate(FLUX_TYPES):
        for _i, _p in enumerate(["T1", "T2"]):
            _x = season_mean(fits_k[f"flux_{_f}"].sel(param=_p), SEASONS["Jun-Dec"])
            plot_methods(_axs[_i, _j], _x, COLORS["total"])
            _axs[_i, _j].axhline(0, c="k", lw=0.5)
        _axs[0, _j].set_title(FLUX_LABELS[_f], fontsize=10)

    ## labels, and a legend for the two line styles
    _axs[0, 0].set_ylabel(r"$\alpha_1$ (yr$^{-1}$)")
    _axs[1, 0].set_ylabel(r"$\alpha_2$ (K$^{-1}$ yr$^{-1}$)")

    ## empty lines give the line-style legend
    for _method, (_label, _ls) in METHODS.items():
        _axs[0, 0].plot([], [], c="k", ls=_ls, label=_label)
    _axs[0, 0].legend(fontsize=7)
    _fig.suptitle("Shortwave feedback over Niño 3, Jun-Dec", fontsize=10)

    ## save
    _fig.tight_layout()
    src.plot.save_fig(_fig, "xro_sw_over_time", subdir="cloud_feedback/figs", png=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Which clouds, in which season
    """)
    return


@app.cell
def _(
    COLORS,
    METHODS,
    PARTS,
    PART_LABELS,
    YEARS,
    fits_k,
    plot_methods,
    plt,
    src,
):
    ## alpha_1 and alpha_2 by calendar month of alpha_cloud and its parts, in
    ## each shown window, both methods
    _fig, _axs = plt.subplots(2, 3, figsize=(9, 4.5), sharex=True, sharey="row")
    for _j, _year in enumerate(YEARS):
        for _i, _p in enumerate(["T1", "T2"]):
            for _part in PARTS:
                _x = fits_k[f"part_{_part}"].sel(year=_year, param=_p)
                plot_methods(_axs[_i, _j], _x, COLORS[_part], PART_LABELS[_part])
            _axs[_i, _j].axhline(0, c="k", lw=0.5)
        _axs[0, _j].set_title(str(_year), fontsize=10)

    ## axes: months, units, and the legends (parts; line styles)
    for _ax in _axs[1]:
        _ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
    _axs[0, 0].set_ylabel(r"$\alpha_1$ (yr$^{-1}$)")
    _axs[1, 0].set_ylabel(r"$\alpha_2$ (K$^{-1}$ yr$^{-1}$)")

    ## legends outside the right column: the parts, then the line styles
    _axs[0, 2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    for _method, (_label, _ls) in METHODS.items():
        _axs[1, 2].plot([], [], c="k", ls=_ls, label=_label)
    _axs[1, 2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))

    ## save
    _fig.tight_layout()
    src.plot.save_fig(
        _fig, "xro_parts_by_month", subdir="cloud_feedback/figs", png=True
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Three cloud fractions reconstruct α_cloud
    """)
    return


@app.cell
def _(
    COLORS,
    METHODS,
    PART_LABELS,
    QUANTILES,
    REF_YEAR,
    SEASONS,
    change,
    fits_k,
    plot_methods,
    plt,
    season_mean,
    src,
):
    ## the reconstruction: the sum of the three levels' parts
    _recon = fits_k["part_cldlow"] + fits_k["part_cldmed"] + fits_k["part_cldhgh"]
    _series = dict(total=fits_k["part_total"], recon=_recon, resid=fits_k["part_resid"])

    ## change since 1870 of each, annual and Jun-Dec, both methods
    _fig, _axs = plt.subplots(2, 2, figsize=(7, 4.5), sharex=True, sharey="row")
    for _j, (_season, _months) in enumerate(SEASONS.items()):
        for _i, _p in enumerate(["T1", "T2"]):
            for _name, _x in _series.items():
                _dx = change(season_mean(_x.sel(param=_p), _months))
                plot_methods(_axs[_i, _j], _dx, COLORS[_name], PART_LABELS[_name])

            ## member spread of XRO's alpha_cloud, minus the ensemble's 1870
            _m = season_mean(fits_k["member_total"].sel(param=_p), _months)
            _ref = season_mean(
                fits_k["part_total"].sel(fit="xro", param=_p, year=REF_YEAR), _months
            )

            ## draw the 10th-90th percentiles, and the zero line
            src.plot.plot_member_range(
                _axs[_i, _j], _m - _ref, COLORS["total"], QUANTILES
            )
            _axs[_i, _j].axhline(0, c="k", lw=0.5)
        _axs[0, _j].set_title(_season, fontsize=10)

    ## labels and legends
    _axs[0, 0].set_ylabel(r"$\Delta\alpha_1$ (yr$^{-1}$)")
    _axs[1, 0].set_ylabel(r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)")

    ## legends outside the right column: the series, then the line styles
    _axs[0, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    for _method, (_label, _ls) in METHODS.items():
        _axs[1, 1].plot([], [], c="k", ls=_ls, label=_label)
    _axs[1, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))

    ## save
    _fig.tight_layout()
    src.plot.save_fig(
        _fig, "xro_recon_over_time", subdir="cloud_feedback/figs", png=True
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Low cloud before 2010, mid cloud after
    """)
    return


@app.cell
def _(
    COLORS,
    METHODS,
    PART_LABELS,
    SEASONS,
    change,
    fits_k,
    plot_methods,
    plt,
    season_mean,
    src,
):
    ## change since 1870 (Jun-Dec) of alpha_cloud and each level's part
    _names = ["total", "cldlow", "cldmed", "cldhgh"]
    _fig, _axs = plt.subplots(2, 4, figsize=(10, 4.2), sharex=True, sharey="row")
    for _j, _name in enumerate(_names):
        for _i, _p in enumerate(["T1", "T2"]):
            _x = fits_k[f"part_{_name}"].sel(param=_p)
            plot_methods(
                _axs[_i, _j], change(season_mean(_x, SEASONS["Jun-Dec"])), COLORS[_name]
            )
            _axs[_i, _j].axhline(0, c="k", lw=0.5)
        _axs[0, _j].set_title(PART_LABELS[_name], fontsize=10)

    ## labels, and a legend for the line styles
    _axs[0, 0].set_ylabel(r"$\Delta\alpha_1$ (yr$^{-1}$)")
    _axs[1, 0].set_ylabel(r"$\Delta\alpha_2$ (K$^{-1}$ yr$^{-1}$)")

    ## empty lines give the line-style legend
    for _method, (_label, _ls) in METHODS.items():
        _axs[0, 0].plot([], [], c="k", ls=_ls, label=_label)
    _axs[0, 0].legend(fontsize=7)
    _fig.suptitle("Change since 1870, Jun-Dec", fontsize=10)

    ## save
    _fig.tight_layout()
    src.plot.save_fig(
        _fig, "xro_parts_over_time", subdir="cloud_feedback/figs", png=True
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5-6. Low and mid cloud: α*, k and β
    """)
    return


@app.cell
def _(
    COLORS,
    METHODS,
    REF_YEAR,
    SEASONS,
    fits_k,
    k,
    plot_methods,
    plt,
    season_mean,
    src,
    xr,
):
    def plot_level(v, name):
        """
        Fractional change since 1870 (Jun-Dec) of a level's part alpha*, its k
        and its response beta, both methods (k is the same in both), and save.

        Args:
            - v (str): cloud fraction ("cldlow" or "cldmed")
            - name (str): figure file name

        Returns:
            - None
        """

        def frac(x):
            """
            Fractional change since the reference window.

            Args:
                - x (xr.DataArray): dims include "year"

            Returns:
                - dx (xr.DataArray): x / x(REF_YEAR) - 1
            """

            ## ratio to the reference window, minus one
            dx = x / x.sel(year=REF_YEAR) - 1

            return dx

        ## k's Jun-Dec mean, the same for both methods
        _months = SEASONS["Jun-Dec"]
        _k = k.sel(predictor=v, month=_months).mean("month")
        _k = xr.concat([_k, _k], dim=xr.DataArray(["month", "xro"], dims="fit"))

        ## rows: alpha_1 with beta_1, alpha_2 with beta_2; columns: alpha*, k, beta
        fig, axs = plt.subplots(2, 3, figsize=(8, 4.2), sharex=True, sharey="row")
        for i, p in enumerate(["T1", "T2"]):
            _a = season_mean(fits_k[f"part_{v}"].sel(param=p), _months)
            _b = season_mean(fits_k[f"beta_{v}"].sel(param=p), _months)

            ## their fractional changes, both methods, and the zero line
            plot_methods(axs[i, 0], frac(_a), COLORS[v])
            plot_methods(axs[i, 1], frac(_k), "0.4")
            plot_methods(axs[i, 2], frac(_b), COLORS[v])

            ## zero lines
            for ax in axs[i]:
                ax.axhline(0, c="k", lw=0.5)

        ## titles, labels and the line-style legend
        for ax, title in zip(axs[0], [r"$\alpha^*$", r"$k$", r"$\beta$"]):
            ax.set_title(title, fontsize=10)

        ## row labels
        axs[0, 0].set_ylabel("fractional change\n" + r"($\alpha_1$, $\beta_1$)")
        axs[1, 0].set_ylabel("fractional change\n" + r"($\alpha_2$, $\beta_2$)")

        ## empty lines give the line-style legend
        for method, (label, ls) in METHODS.items():
            axs[0, 0].plot([], [], c="k", ls=ls, label=label)
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{v}: change since {REF_YEAR}, Jun-Dec", fontsize=10)

        ## save
        fig.tight_layout()
        src.plot.save_fig(fig, name, subdir="cloud_feedback/figs", png=True)

        return

    ## low and mid cloud
    plot_level("cldlow", "xro_level_low")
    plot_level("cldmed", "xro_level_mid")
    return


@app.cell
def _(H_ML, SEASONS, fits_k, k, season_mean, src):
    ## check: alpha* = k beta times the warming rate of 1 W m^-2 (K yr^-1),
    ## exact for the by-month fit, approximate for XRO's; Jun-Dec alpha_1
    _conv = src.data.flux_to_tendency(1.0, H=H_ML)
    for _v in ["cldlow", "cldmed"]:
        ## k by calendar month, relabelled with the fits' cycle coordinate
        _k = k.sel(predictor=_v, drop=True).rename(month="cycle")
        _k = _k.assign_coords(cycle=fits_k["cycle"].values)

        ## k beta (yr^-1) and the part's alpha*, Jun-Dec, by window
        _kb = season_mean(
            _k * _conv * fits_k[f"beta_{_v}"].sel(param="T1"), SEASONS["Jun-Dec"]
        )
        _a = season_mean(fits_k[f"part_{_v}"].sel(param="T1"), SEASONS["Jun-Dec"])

        ## largest gap over windows, for each fit
        for _fit in ["month", "xro"]:
            _gap = float(abs(_kb - _a).sel(fit=_fit).max())
            _size = float(abs(_a).sel(fit=_fit).max())
            print(
                f"{_v} {_fit}: max |k beta - alpha*_1| = {_gap:.3f} (max |alpha*_1| {_size:.3f}) yr^-1"
            )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The ĥ term of each part (XRO only)

    $\alpha_h$: minus the XRO fit's coefficient of $\hat h$, times $T_\text{scale}$, so in K yr⁻¹
    per unit $\hat h$ ($\hat h$ is the thermocline depth over its western-Pacific standard
    deviation, with its dependence on $T$ removed). Positive: a deeper thermocline ($\hat h > 0$)
    goes with less shortwave warming of the mixed layer.
    """)
    return


@app.cell
def _(
    COLORS,
    PARTS,
    PART_LABELS,
    SEASONS,
    T_scale,
    fits_k,
    plt,
    season_mean,
    src,
):
    ## alpha_h of alpha_cloud and each part over time, annual and Jun-Dec, in
    ## K yr^-1 per unit h_hat
    _fig, _axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for _j, (_season, _months) in enumerate(SEASONS.items()):
        for _part in PARTS:
            _x = fits_k[f"part_{_part}"].sel(fit="xro", param="h") * T_scale
            _x = season_mean(_x, _months)
            _axs[_j].plot(_x["year"], _x, c=COLORS[_part], label=PART_LABELS[_part])

        ## zero line and title
        _axs[_j].axhline(0, c="k", lw=0.5)
        _axs[_j].set_title(_season, fontsize=10)

    ## labels and legend
    _axs[0].set_ylabel(r"$\alpha_h$ (K yr$^{-1}$ per unit $\hat h$)")
    _axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))

    ## save
    _fig.tight_layout()
    src.plot.save_fig(
        _fig, "xro_h_term_over_time", subdir="cloud_feedback/figs", png=True
    )
    return


@app.cell
def _(REF_YEAR, SEASONS, change, fits_k, season_mean):
    ## key numbers: Jun-Dec alpha_1 and alpha_2 of each series, both methods, in
    ## 1870 and its changes to 2010 and 2080
    for _v in [
        "flux_fsns",
        "flux_fsnsc",
        "part_total",
        "part_cldlow",
        "part_cldmed",
        "part_cldhgh",
        "part_resid",
        "beta_cldlow",
        "beta_cldmed",
    ]:
        for _p in ["T1", "T2"]:
            _x = season_mean(fits_k[_v].sel(param=_p), SEASONS["Jun-Dec"])
            _dx = change(_x)

            ## one entry per method: 1870 value, changes to 2010 and 2080
            _cells = []
            for _m in ["month", "xro"]:
                _cells.append(
                    f"{_m} {float(_x.sel(fit=_m, year=REF_YEAR)):+.3f}"
                    f" d2010 {float(_dx.sel(fit=_m, year=2010)):+.3f}"
                    f" d2080 {float(_dx.sel(fit=_m, year=2080)):+.3f}"
                )
            print(f"{_v:>12} {_p}: " + " | ".join(_cells))
    return


if __name__ == "__main__":
    app.run()
