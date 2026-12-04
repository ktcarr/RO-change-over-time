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
    # Cloud shortwave effect against its reconstruction from the cloud fractions (CESM2)

    Issue #3 (cloud feedback analysis). How well the three cloud fractions reproduce
    the surface shortwave cloud effect over Niño 3, beyond $R^2$: is the
    reconstruction biased for large anomalies, or for warm against cold $T$?

    - **Cloud effect** $Q^* = $ swcre $= Q_\text{sw} - Q_\text{sw,cs}$ (`fsns -
      fsnsc`, W m$^{-2}$, positive into the ocean), over Niño 3 (5°S-5°N,
      150°W-90°W), anomalies from the ensemble mean, centered on each window's mean
      for each calendar month (over members and years), as in the other cloud
      feedback scripts.
    - **Reconstruction**: $Q^*_\text{lo} + Q^*_{\text{mid}^\perp} + Q^*_\text{hi}$,
      with $Q^*_i = -k_i C_i$, $C_i$ the cloud fraction anomaly (%; mid cloud as
      Mid\*, $C_\text{mid} - b\,C_\text{high}$), and $k_i$ (W m$^{-2}$ %$^{-1}$,
      positive) fitted in each window and calendar month, as in
      `alpha_cloud_decomposition.py`. Using Mid\* or mid cloud as is gives the same
      reconstruction (only the credit between mid and high cloud changes).
    - **Residual** $r = Q^* - $ reconstruction. Its mean is near zero by
      construction (least squares on centered data), so the checks are on how it
      depends on the size of the anomaly: binned by the reconstruction (is the
      relation curved?) and by $T$ (the Niño 3 SST anomaly, K; this is what the
      residual's feedback $\alpha^*_r$ picks up).
    - **Samples**: all members, years and calendar months of a window pooled
      (100 members x 40 years x 12 months = 48,000), in the 1870, 2010 and 2080
      windows.

    **Inputs** (under `DATA_FP/cesm`): `Th_anom.nc` (Niño 3 index),
    `consolidated/cldfrac_anom.nc` (cloud fractions),
    `consolidated/flux_anom_with_clearsky.nc` (`fsns`, `fsnsc`).

    **Outputs** (under `SAVE_FP/cloud_feedback/figs`, PDF and PNG):
    `swcre_reconstruction_scatter` ($Q^*$ against the reconstruction) and
    `swcre_reconstruction_residual` (the residual binned by the reconstruction and
    by $T$).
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

    ## plotting, plotting style, and log color scale for the sample counts
    import matplotlib.colors
    import matplotlib.pyplot as plt
    import seaborn as sns

    ## this project's modules: data loading, plotting, RO data
    import src.data
    import src.plot
    import src.ro

    ## regressions by window and calendar month
    import src.stats

    ## older general utilities (windows)
    import src.utils

    ## plotting style used for the paper figures
    sns.set(rc={"axes.facecolor": "white", "axes.grid": False}, palette="colorblind")
    return matplotlib, np, plt, src, xr


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Settings
    """
    )
    return


@app.cell
def _(np, src):
    ## center each window and calendar month on its mean, as in the other scripts
    REMOVE_MEDIAN = False

    ## windows shown, and their colors (as in alpha_cloud_decomposition_high_first.py)
    YEARS = [1870, 2010, 2080]
    YEAR_COLORS = dict(zip(YEARS, src.plot.sample_cmap("cmo.thermal", 3, 0.1, 0.8)))

    ## bin edges for the residual: reconstruction (W m^-2) and T (K)
    BINS_RECON = np.arange(-60, 61, 5)
    BINS_T = np.arange(-3.5, 3.6, 0.5)

    ## bins with fewer samples than this are not drawn (noisy means)
    MIN_COUNT = 50
    return BINS_RECON, BINS_T, MIN_COUNT, REMOVE_MEDIAN, YEARS, YEAR_COLORS


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Load and prepare the data

    As in `alpha_cloud_decomposition.py`.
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
    ## Reconstruction and residual
    """
    )
    return


@app.cell
def _(T_scale, data, obs, src, xr):
    ## Mid*: mid cloud minus the part that follows high cloud (%), in place of mid
    _clouds = obs[src.data.CLOUD_VARNAMES].copy()
    _clouds["cldmed"], _ = src.stats.remove_regression_by_month(
        obs["cldmed"], obs["cldhgh"]
    )

    ## predictors along one dim, dims (member, year, time, predictor)
    _X = _clouds.to_dataarray(dim="predictor")
    _X = _X.transpose("member", "year", "time", "predictor")

    ## coefficients k (W m^-2 %^-1, positive: shortwave blocked per % of cloud),
    ## dims (year, month, predictor)
    _k, _ = src.stats.regress_by_month(_X, -obs["swcre"])

    ## reconstruction: -sum_i k_i C_i, with k for each sample's window and calendar
    ## month (W m^-2), dims (member, year, time)
    _recon = xr.zeros_like(obs["swcre"])
    for _v in src.data.CLOUD_VARNAMES:
        _C = _clouds[_v].groupby("time.month")
        _recon = _recon - (_C * _k.sel(predictor=_v)).drop_vars(["month", "predictor"])

    ## T in kelvin, on the same samples (fails if the time axes differ)
    _T = data["T_3"] * T_scale
    _T, _swcre = xr.align(_T, obs["swcre"], join="exact")

    ## everything on one Dataset: Q*, reconstruction, residual, T
    rec = xr.Dataset(dict(swcre=_swcre, recon=_recon, T=_T))
    rec["resid"] = rec["swcre"] - rec["recon"]
    return (rec,)


@app.cell
def _(YEARS, np, rec):
    ## numbers for the captions, per window: R^2 of the reconstruction, the
    ## slope of Q* on the reconstruction (pooled over months; 1 if unbiased in
    ## scale), and the residual's mean and standard deviation (W m^-2)
    for _y in YEARS:
        _r = rec.sel(year=_y)
        _y_obs = _r["swcre"].values.ravel()
        _y_fit = _r["recon"].values.ravel()

        ## R^2 (centered data, so no mean removed) and the slope through the origin
        _r2 = 1 - np.sum((_y_obs - _y_fit) ** 2) / np.sum(_y_obs**2)
        _slope = np.sum(_y_obs * _y_fit) / np.sum(_y_fit**2)

        ## print
        print(
            f"{_y}: R^2 {_r2:.3f}, slope {_slope:.3f}, "
            f"resid mean {float(_r['resid'].mean()):+.3f}, "
            f"std {float(_r['resid'].std()):.2f} W m^-2"
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Q* against the reconstruction

    One panel per window, all calendar months pooled: number of samples in each
    hexagon (log scale), and the 1:1 line.
    """
    )
    return


@app.cell
def _(YEARS, matplotlib, plt, rec, src):
    ## one panel per window, shared axes
    _fig, _axs = plt.subplots(
        1, 3, figsize=(8, 2.9), sharex=True, sharey=True, layout="constrained"
    )

    ## same limits for x and y, so the 1:1 line is the diagonal
    _lim = float(abs(rec["swcre"].sel(year=YEARS)).max())
    _lims = (-_lim, _lim)

    ## loop over windows
    for _ax, _y in zip(_axs, YEARS):
        _r = rec.sel(year=_y)

        ## sample density, log color scale (W m^-2 on both axes)
        _hb = _ax.hexbin(
            _r["recon"].values.ravel(),
            _r["swcre"].values.ravel(),
            gridsize=40,
            extent=(*_lims, *_lims),
            norm=matplotlib.colors.LogNorm(vmin=1, vmax=2000),
            cmap="cmo.amp",
            mincnt=1,
        )

        ## 1:1 line and zero lines, behind the samples
        _ax.plot(_lims, _lims, c="k", lw=0.8)
        _ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
        _ax.axvline(0, ls="-", c="gray", lw=0.5, zorder=0.1)

        ## window as the title, equal axes
        _ax.set_title(_y)
        _ax.set_aspect("equal")

    ## one x-label for all panels, y-label and colorbar (after all panels)
    _fig.supxlabel(r"Low + mid* + high (W m$^{-2}$)", fontsize="medium")
    _axs[0].set_ylabel(r"$Q^*$ (W m$^{-2}$)")
    _fig.colorbar(_hb, ax=_axs, label="Samples", shrink=0.8)

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "swcre_reconstruction_scatter", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## The residual binned by the reconstruction and by T

    Mean residual $r$ (W m$^{-2}$) in each bin, all calendar months pooled, in three
    windows (colors). Bins with fewer than `MIN_COUNT` samples are not drawn. A flat
    line at zero: no bias. Left: a curve means $Q^*$ is not linear in the cloud
    fractions (e.g. too little shading reconstructed for large anomalies). Right: a
    curve means the residual depends on $T$, as its feedback $\alpha^*_r$ does
    (a U shape gives $\alpha^*_r$'s quadratic coefficient).
    """
    )
    return


@app.cell
def _(np):
    def binned_mean(x, y, bins, min_count):
        """
        Mean of y in bins of x, with bins of too few samples set to NaN.

        Args:
            - x (np.ndarray): binned variable, 1D
            - y (np.ndarray): averaged variable, same shape as x
            - bins (np.ndarray): bin edges, 1D
            - min_count (int): bins with fewer samples are set to NaN

        Returns:
            - centers (np.ndarray): bin centers, dims (bin,)
            - mean (np.ndarray): mean of y in each bin, dims (bin,)
        """

        ## sample count and sum of y in each bin
        count, _ = np.histogram(x, bins=bins)
        total, _ = np.histogram(x, bins=bins, weights=y)

        ## mean, with sparse bins left out (NaN)
        mean = np.full(len(count), np.nan)
        enough = count >= min_count
        mean[enough] = total[enough] / count[enough]

        ## bin centers
        centers = 0.5 * (bins[:-1] + bins[1:])

        return centers, mean

    return (binned_mean,)


@app.cell
def _(
    BINS_RECON,
    BINS_T,
    MIN_COUNT,
    YEARS,
    YEAR_COLORS,
    binned_mean,
    plt,
    rec,
    src,
):
    ## two panels: residual binned by the reconstruction, and by T
    _fig, _axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")

    ## binned variable and bins of each panel, with x-labels
    _panels = [
        ("recon", BINS_RECON, r"Low + mid* + high (W m$^{-2}$)"),
        ("T", BINS_T, r"$T$ (K)"),
    ]

    ## loop over panels and windows
    for _ax, (_x_name, _bins, _xlabel) in zip(_axs, _panels):
        for _y in YEARS:
            _r = rec.sel(year=_y)

            ## mean residual in each bin, dims (bin,)
            _centers, _mean = binned_mean(
                _r[_x_name].values.ravel(),
                _r["resid"].values.ravel(),
                _bins,
                MIN_COUNT,
            )
            _ax.plot(_centers, _mean, c=YEAR_COLORS[_y], marker=".", label=_y)

        ## zero lines, behind the curves; x-label
        _ax.axhline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
        _ax.axvline(0, ls="-", c="gray", lw=0.5, zorder=0.1)
        _ax.set_xlabel(_xlabel)

    ## y-label and legend
    _axs[0].set_ylabel(r"Mean residual $r$ (W m$^{-2}$)")
    _axs[1].legend(fontsize="small")

    ## save PDF and PNG
    src.plot.save_fig(
        _fig, "swcre_reconstruction_residual", subdir="cloud_feedback/figs", png=True
    )
    _fig
    return


if __name__ == "__main__":
    app.run()
