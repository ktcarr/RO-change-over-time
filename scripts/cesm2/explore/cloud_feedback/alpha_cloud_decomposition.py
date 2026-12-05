import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # α_cloud split into low, mid and high cloud contributions (CESM2)

    Issue #3 (cloud feedback analysis). The cloud part of ENSO's shortwave feedback
    over Niño 3, $\alpha_\text{cloud}$ (from `sw_clearsky_cloud.py`), split into the
    contributions of the low, mid and high cloud fractions, using the regression of
    `swcre_regression.py`.

    - **Regression** (as in `swcre_regression.py`): in each window and calendar
      month, pooling members and years, $\text{swcre} = -\sum_i k_i C_i + r$, with
      $C_i$ the cloud fractions over Niño 3 (%), $k_i$ (W m$^{-2}$ %$^{-1}$, positive:
      the shortwave blocked per % of cloud) fixed
      within each window and month, and $r$ the residual (what the three fractions
      don't explain: e.g. cloud thickness, overlap between bands).
    - **High\***: high cloud enters as $C_\text{high} - b'\,C_\text{mid}$, with
      $b'$ the slope of high on mid cloud in each window and month, so that mid
      cloud is credited with the deep convective cloud the two bands share (mid
      cloud fits the shortwave cloud effect better than high cloud:
      `alpha_cloud_convective.py`). Earlier versions used Mid\*
      ($C_\text{mid} - b\,C_\text{high}$, high cloud credited instead;
      `alpha_cloud_decomposition_high_first.py`). This changes only the credit
      between mid and high cloud: the fit, the residual, $R^2$ and low cloud's
      part are the same as with $C_\text{mid}$, $C_\text{high}$ as they are.
    - **Contributions**: each part ($-k_i C_i$ for each level, and $r$) converted to
      the warming rate of a 50 m mixed layer and fitted on $T$ exactly as
      $\alpha_\text{cloud}$ is (`src.ro.fit_alpha`, cubic, each window and calendar
      month). The fit is linear in the response, so the contributions add up to
      $\alpha_\text{cloud}$ exactly, for each coefficient. Since $k_i$ is fixed
      within each fit, the contribution of level $i$ is $k_i c_i$ (times the unit
      conversion), with $c_i$ the cloud response of `cloud_response.py`.
    - **Signs**: positive damps $T$ (as $\alpha$). Low cloud decreases over warm
      water ($c < 0$) and $k > 0$, so its linear contribution is negative
      (amplifying).
    - **Fixed $k$**: the same contributions with $k_i$ held at its 1870 value (for
      each calendar month), so that only the cloud response $c_i$ changes over time
      (High\* still uses each window's $b'$).
      The gap between the two shows how much of a level's change comes from the
      shortwave blocked per % of its cloud changing.
    - **Units**: linear coefficients $\alpha_1$ in yr$^{-1}$, quadratic $\alpha_2$
      in K$^{-1}$ yr$^{-1}$, as in the other cloud feedback figures.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Output**: `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_over_time.pdf`,
    `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_over_time_levels.pdf`,
    `SAVE_FP/cloud_feedback/figs/alpha_cloud_decomposition_by_month.pdf` (and
    `.png`).
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Imports
    """
    )
    return


@app.cell
def _():
    ## arrays and labelled arrays
    import numpy as np
    import xarray as xr

    ## plotting and plotting style
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## this project's modules: data loading, plotting, RO data and feedback fits
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month
    import src.stats

    ## older general utilities (windows, axis limits, vertical lines)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Settings
    """
    )
    return


@app.cell
def _(src):
    ## mixed-layer depth (m) for converting fluxes to warming rates
    H_ML = 50

    ## center each window and calendar month on its mean, as in cloud_response.py
    REMOVE_MEDIAN = False

    ## seasons of the over-time figure: all months, and June-December
    SEASONS = {"Annual": list(range(1, 13)), "Jun-Dec": [6, 7, 8, 9, 10, 11, 12]}

    ## windows shown in the by-month figure; the first is the reference for fixed k
    YEARS = [1870, 2010, 2080]
    REF_YEAR = YEARS[0]

    ## display names of the parts
    LABELS = dict(
        total=r"$\alpha_\text{cloud}$",
        cldlow="Low",
        cldmed="Mid",
        cldhgh="High*",
        resid="Residual",
        recon="Low + mid + high",
    )

    ## parts in the by-month figure
    PARTS_BY_MONTH = ["total", "cldlow", "cldmed", "cldhgh", "resid"]

    ## colors: magenta for the total, so it stands out from the near-black low
    ## cloud ("magenta", not "m": seaborn's palette remaps "m" to pink);
    ## cmocean's dense_r for the levels (as in cloud_climatology.py); grey for
    ## the residual
    COLORS = dict(
        zip(src.data.CLOUD_VARNAMES, src.plot.sample_cmap("cmo.dense_r", 3, 0.0, 0.85))
    )
    COLORS["total"] = "magenta"
    COLORS["resid"] = "0.6"

    ## black for the reconstruction (the sum of the three levels)
    COLORS["recon"] = "k"

    ## years marked on the time axis, and the year marked with a line
    XTICKS = [1870, 2010, 2080]
    XLINES = [2010]

    ## quantiles of the spread over single-member fits (as in sw_clearsky_cloud.py)
    QUANTILES = [0.1, 0.9]
    return (
        COLORS,
        H_ML,
        LABELS,
        PARTS_BY_MONTH,
        QUANTILES,
        REF_YEAR,
        REMOVE_MEDIAN,
        SEASONS,
        XLINES,
        XTICKS,
        YEARS,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Load and prepare the data
    """
    )
    return


@app.cell
def _(REMOVE_MEDIAN, src):
    ## windowed, non-dimensional T (Niño 3), dims (member, year, time)
    data, T_scale = src.ro.load_ro_data(t_var="T_3", remove_median=REMOVE_MEDIAN)
    return T_scale, data


@app.cell
def _(REMOVE_MEDIAN, src, xr):
    ## cloud shortwave effect over Niño 3 (W m^-2), dims (member, time)
    obs = xr.Dataset()
    obs["swcre"] = src.data.load_F("swcre", region="3")

    ## cloud fractions over Niño 3, in % (0-100)
    for _v in src.data.CLOUD_VARNAMES:
        obs[_v] = 100 * src.data.load_region_avg(_v, region="3")

    ## cut into the RO windows, dims (member, year, time); keep full windows
    obs = src.utils.get_windowed(
        obs, window_size=src.ro.WINDOW_SIZE, stride=src.ro.STRIDE
    )
    obs = obs.sel(year=slice(None, src.ro.LAST_YEAR))

    ## each window's mean (or median) for each calendar month (over members, years)
    if REMOVE_MEDIAN:
        _center = obs.groupby("time.month").median(["time", "member"])
    else:
        _center = obs.groupby("time.month").mean(["time", "member"])

    ## remove it
    obs = (obs.groupby("time.month") - _center).load()
    return (obs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Regression and the parts of swcre
    """
    )
    return


@app.cell
def _(REF_YEAR, obs, src):
    ## High*: high cloud minus the part that follows mid cloud (%), in place of
    ## high (b': slope of high on mid cloud in each window and calendar month)
    _clouds = obs[src.data.CLOUD_VARNAMES].copy()
    _clouds["cldhgh"], _ = src.stats.remove_regression_by_month(
        obs["cldhgh"], obs["cldmed"]
    )

    ## predictors along one dim, dims (member, year, time, predictor)
    _X = _clouds.to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")

    ## coefficients k (W m^-2 %^-1), dims (year, month, predictor); fitted on
    ## -swcre so that k > 0 is the shortwave blocked per % of cloud
    k, _ = src.stats.regress_by_month(_X, -obs["swcre"])

    ## the same held at the reference window, dims (month, predictor)
    k_ref = k.sel(year=REF_YEAR, drop=True)

    ## parts of swcre (W m^-2), dims (member, year, time): -k_i C_i for each level,
    ## with k for the sample's window and calendar month
    parts = dict()
    parts_ref = dict()
    for _v in src.data.CLOUD_VARNAMES:
        _C = _clouds[_v].groupby("time.month")
        parts[_v] = -(_C * k.sel(predictor=_v)).drop_vars(["month", "predictor"])

        ## the same with k at the reference window (same k in every window)
        parts_ref[_v] = -(_C * k_ref.sel(predictor=_v)).drop_vars(
            ["month", "predictor"]
        )

    ## residual: what the three levels don't explain
    parts["resid"] = obs["swcre"]
    for _v in src.data.CLOUD_VARNAMES:
        parts["resid"] = parts["resid"] - parts[_v]

    ## and the total
    parts["total"] = obs["swcre"]
    return parts, parts_ref


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Fit each part on T

    As for $\alpha_\text{cloud}$: the warming rate of the mixed layer,
    non-dimensional (divided by $T_\text{scale}$), fitted with `fit_alpha` (positive
    damps $T$). The sum of the parts should equal the total to rounding error.
    """
    )
    return


@app.cell
def _(H_ML, T_scale, data, np, parts, parts_ref, src, xr):
    ## label the 12 fits by calendar month (1-12)
    cycle = xr.DataArray(np.arange(1, 13), dims="cycle")

    def fit_part(F, by_member=False):
        """
        Feedback coefficients of one part of the cloud shortwave effect, as for
        alpha_cloud.

        Args:
            - F (xr.DataArray): flux (W m^-2, positive into the ocean), dims
              (member, year, time)
            - by_member (bool): if True, fit each member alone (40 years per
              window) instead of pooling the members

        Returns:
            - alpha (xr.DataArray): alpha_1 (yr^-1), alpha_2 (K^-1 yr^-1), alpha_3
              (K^-2 yr^-1), dims (year, cycle, param), with a leading member dim
              if by_member
        """

        ## non-dimensional warming rate of the mixed layer, as in load_ro_flux_data
        Q = src.data.flux_to_tendency(F, H=H_ML) / T_scale

        ## cubic fit on non-dimensional T (minus the coefficients), pooled or per
        ## member
        if by_member:
            alpha = src.ro.fit_alpha_by_member(data["T_3"], Q.load(), cycle=cycle)
        else:
            alpha = src.ro.fit_alpha(data["T_3"], Q, cycle=cycle)

        ## per kelvin: divide the n-th power's coefficient by T_scale^(n-1)
        scale = xr.DataArray(
            [1.0, T_scale, T_scale**2], coords=dict(param=alpha.param.values)
        )
        return alpha / scale

    ## each part (levels, residual, total), and the levels with k at the reference
    alpha = xr.Dataset()
    for _name, _F in parts.items():
        alpha[_name] = fit_part(_F)

    ## the levels with k held at the reference window
    alpha_ref = xr.Dataset()
    for _name, _F in parts_ref.items():
        alpha_ref[_name] = fit_part(_F)

    ## reconstruction: the sum of the three levels' parts (also with k fixed)
    alpha["recon"] = alpha["cldlow"] + alpha["cldmed"] + alpha["cldhgh"]
    alpha_ref["recon"] = alpha_ref["cldlow"] + alpha_ref["cldmed"] + alpha_ref["cldhgh"]

    ## check: reconstruction plus residual is the total
    _err = abs(alpha["recon"] + alpha["resid"] - alpha["total"]).max()
    print("max |reconstruction + residual - total|:", float(_err))
    return alpha, alpha_ref, fit_part


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Over time

    Two figures: the total, the reconstruction (low + mid + high) and the residual;
    then the three levels. Linear (top) and quadratic (bottom) coefficients,
    averaged over the calendar months of each season (columns), as the **change
    since the 1870 window**. Solid: the parts; dashed: with $k$ held at 1870 (which
    start from the same value, so also from 0).
    """
    )
    return


@app.cell
def _(
    COLORS,
    LABELS,
    QUANTILES,
    REF_YEAR,
    SEASONS,
    XLINES,
    XTICKS,
    alpha,
    alpha_ref,
    plt,
    src,
):
    def plot_change(names, names_ref, alpha_member=None):
        """
        Change since the reference window of some parts of alpha_cloud, over time,
        for each season.

        Args:
            - names (list of str): parts to draw solid (keys of alpha)
            - names_ref (list of str): parts to also draw dashed, with k held at
              the reference window (keys of alpha_ref)
            - alpha_member (xr.Dataset or None): fits to each member alone of
              some parts, dims (member, year, cycle, param); each is drawn as
              thin dashed quantile lines (QUANTILES) in its part's color, minus
              the ensemble fit's reference value. None: no member ranges

        Returns:
            - fig (matplotlib Figure): 2 rows (linear, quadratic) x 1 column per
              season
        """

        ## change since the reference window of one part, averaged over months
        def get_change(x, param, months):
            """
            Seasonal mean of one coefficient, minus its value in REF_YEAR.

            Args:
                - x (xr.DataArray): coefficients, dims (year, cycle, param)
                - param (str): coefficient ("T1" or "T2")
                - months (list of int): calendar months (1-12) to average over

            Returns:
                - dx (xr.DataArray): change, dims (year,)
            """

            ## seasonal mean of the coefficient, dims (year,)
            x_mean = x.sel(param=param, cycle=months).mean("cycle")

            ## minus the reference window's value
            return x_mean - x_mean.sel(year=REF_YEAR)

        ## one row per coefficient, one column per season
        fig, axs = plt.subplots(
            2, 2, figsize=(6, 5.5), sharex=True, sharey="row", layout="constrained"
        )

        ## row labels
        ylabels = dict(
            T1=r"$\Delta$ lin. $\alpha$ (yr$^{-1}$)",
            T2=r"$\Delta$ quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)",
        )

        ## loop over rows (coefficients) and columns (seasons)
        for i, param in enumerate(["T1", "T2"]):
            for j, (season, months) in enumerate(SEASONS.items()):
                ax = axs[i, j]

                ## each part (solid)
                for name in names:
                    dx = get_change(alpha[name], param, months)
                    ax.plot(dx.year, dx, c=COLORS[name], label=LABELS[name])

                ## the same with k held at the reference window (dashed)
                for name in names_ref:
                    dx = get_change(alpha_ref[name], param, months)
                    ax.plot(dx.year, dx, c=COLORS[name], ls="--", lw=1)

                ## spread over single-member fits, minus the ensemble fit's value
                ## in the reference window, so it is centered like the solid line
                if alpha_member is None:
                    pass
                else:
                    for name in alpha_member:
                        ## the ensemble fit's seasonal mean in the reference window
                        x_ref = alpha[name].sel(param=param, cycle=months)
                        x_ref = x_ref.mean("cycle").sel(year=REF_YEAR)

                        ## each member's seasonal mean, dims (member, year), minus it
                        x_member = alpha_member[name].sel(param=param, cycle=months)
                        src.plot.plot_member_range(
                            ax, x_member.mean("cycle") - x_ref, COLORS[name], QUANTILES
                        )

                ## zero line; season as the column title
                ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
                if i == 0:
                    ax.set_title(season)

            ## row label
            axs[i, 0].set_ylabel(ylabels[param])

        ## year ticks
        src.utils.add_vticks(axs.ravel(), xticks=XTICKS)

        ## the 2010 line: thin, solid, gray and behind the curves, so it isn't
        ## confused with the dashed (fixed-k) curves
        for ax in axs.ravel():
            for x0 in XLINES:
                ax.axvline(x0, ls="-", c="gray", lw=0.5, zorder=0.1)

        ## legend below the panels, in one row, so the panels have the same size
        ## whatever the label lengths (a legend at the side would shrink them by
        ## its width)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncols=len(labels),
            fontsize="small",
            frameon=False,
        )

        return fig

    return (plot_change,)


@app.cell
def _(plot_change, src):
    ## total, reconstruction and residual; reconstruction also with k fixed
    _fig = plot_change(["total", "recon", "resid"], ["recon"])

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_over_time",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell
def _(plot_change, src):
    ## the three levels, also with k fixed
    _levels = src.data.CLOUD_VARNAMES
    _fig = plot_change(_levels, _levels)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_over_time_levels",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Over time, with the spread over members

    The first figure again, without the fixed-$k$ curve, and with the spread of
    $\alpha_\text{cloud}$ over single-member fits (thin dashed: 10th-90th
    percentiles of the same fit to each member alone, 40 years per window, minus
    the ensemble fit's 1870 value). This compares the residual with the sampling
    noise of a single 40-year record.
    """
    )
    return


@app.cell
def _(fit_part, parts, xr):
    ## alpha_cloud fitted to each member alone, dims (member, year, cycle, param)
    alpha_member = xr.Dataset(dict(total=fit_part(parts["total"], by_member=True)))
    return (alpha_member,)


@app.cell
def _(alpha_member, plot_change, src):
    ## total, reconstruction and residual, with alpha_cloud's member spread
    _fig = plot_change(["total", "recon", "resid"], [], alpha_member=alpha_member)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_over_time_members",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## By calendar month

    Linear (top) and quadratic (bottom) coefficients by calendar month, in three
    windows (columns).
    """
    )
    return


@app.cell
def _(COLORS, LABELS, PARTS_BY_MONTH, YEARS, alpha, plt, src):
    ## one row per coefficient, one column per window
    _fig, _axs = plt.subplots(
        2, 3, figsize=(8.5, 5), sharex=True, sharey="row", layout="constrained"
    )

    ## row labels
    _ylabels = dict(
        T1=r"Lin. $\alpha$ (yr$^{-1}$)", T2=r"Quad. $\alpha$ (K$^{-1}$ yr$^{-1}$)"
    )

    ## loop over rows (coefficients) and columns (windows)
    for _i, _param in enumerate(["T1", "T2"]):
        for _j, _y in enumerate(YEARS):
            _ax = _axs[_i, _j]

            ## each part by calendar month
            for _name in PARTS_BY_MONTH:
                _x = alpha[_name].sel(param=_param, year=_y)
                _ax.plot(_x.cycle, _x, c=COLORS[_name], label=LABELS[_name])

            ## zero line; window as the column title
            _ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
            if _i == 0:
                _ax.set_title(_y)

        ## row label
        _axs[_i, 0].set_ylabel(_ylabels[_param])

    ## month ticks and labels on the bottom row
    for _ax in _axs[1]:
        _ax.set_xticks([1, 4, 7, 10])
        _ax.set_xlabel("Month")

    ## legend outside, to the right of the top row
    _axs[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")

    ## save
    src.plot.save_fig(
        _fig,
        "alpha_cloud_decomposition_by_month",
        subdir="cloud_feedback/figs",
        png=True,
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
