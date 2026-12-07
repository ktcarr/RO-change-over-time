"""
Summary for #12: which RO results hold across the leading fit settings, and how
large the RO's errors against CESM2 are compared with the changes we want to
explain. Reads the caches of simulate_case.py (nothing is refitted or
resimulated).

Cases (cases.CASES), with labels:
    - published: the paper drafts' settings (lag 1 with centered differences,
      ac_order 3, alpha one fit per month, hand-tuned noise)
    - ac3, ac1: centered differences, lag 2, ac_order 3 or 1, alpha from XRO's
      fit (round 2); ac1 is round 3's choice
    - ac1_alphaT: as ac1, alpha fitted on T alone at lag 0 (round 3)
    - fwd_ac3, fwd_ac1: forward differences, lag 1, ac_order 3 or 1 (round 2)
    - ac1_cseas: as ac1, with a seasonal constant (one harmonic)

Statistics (CESM2: mean over the 100 members; RO: mean over the 500 simulated
copies, leaving out any that diverged, src.ro.get_diverged), in each 40-year
window:
    - sigma: standard deviation of DJF T_3 (K)
    - skew: skewness of DJF T_3
    - warm, cold: contributions of DJF anomalies above / below the window's
      median to the variance (K^2; src.ro.get_contributions)
    - asymmetry: warm minus cold (K^2)
    - sigma and skewness by calendar month (monthly T_3, pooled over members
      and times; K)
    - lagged correlations of monthly T_3 and h_hat (pooled over members): the
      autocorrelations of T and of h_hat, and corr(T(t), h_hat(t + lag)). CESM2's
      h_hat depends on the case's h_hat method (one regression on T, or one per
      calendar month as in "published"), so both are shown
Effects: control minus experiment (mean over copies, leaving out those that
diverged in either, K^2), where each
experiment fixes one part of the RO at its 1870 value (simulate_case.py).

Outputs, in SAVE_FP/ro_sensitivity/:
    - robustness_control.png/pdf: sigma, skewness, warm, cold and asymmetry
      over time,
      CESM2 and each case (top), and RO minus CESM2 (bottom)
    - robustness_control_change.png/pdf: the same, minus each curve's 1870
      value (the change since 1870, and the error in that change)
    - robustness_effects.png/pdf: each experiment's effect on warm (top) and
      cold (bottom) over time, one line per case
    - robustness_effects_var_skew.png/pdf: the same, on the total variance
      (top) and the skewness of DJF T (bottom; control minus experiment, mean
      over copies of each copy's skewness)
    - robustness_decomp.png/pdf, robustness_decomp_var_skew.png/pdf: as in the
      paper's RO-experiments figure, the effects of the noise, R, F1, and F2
      and eps, their sum, and the sum minus the control's change since 1870
      (the interactions' part, with the opposite sign), on warm and cold
      (or on the total variance and skewness), one line per case
    - robustness_seasonal.png/pdf: sigma (top) and skewness (bottom) by
      calendar month in 1870 and 2080, CESM2 and each case
    - robustness_lagcorr.png/pdf: the lagged correlations in 1870 (top) and
      2080 (bottom), CESM2 and each case
    - tables_robustness.txt: the key numbers (changes, errors, effects)

Cache: the statistics, lagged correlations and effects of each case (and of
CESM2) are saved to CACHE_FP/ro_sensitivity/robustness/<name>.nc on the first
run, so later runs only plot. After rerunning simulate_case.py or changing a
statistic, set RECOMPUTE = True once (or delete the files).

Usage (from scripts/cesm2, with SAVE_FP and CACHE_FP set):
    python ro_sensitivity/robustness.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import xarray as xr

import src.data
import src.plot
import src.ro


## where the cases' caches are
OUT_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity"

## where this script's statistics are cached, and whether to recompute them
## (needed after rerunning simulate_case.py or changing a statistic)
CACHE_SUBDIR = "ro_sensitivity/robustness"
RECOMPUTE = False

## the cases, with labels and colors (centered: blues/greens; forward: reds)
CASES = dict(
    published=("published (lag 1, centered, ac 3)", "k"),
    ac3=("centered, lag 2, ac 3", "tab:cyan"),
    ac1=("centered, lag 2, ac 1", "tab:blue"),
    ac1_alphaT=("centered, lag 2, ac 1, alpha on T", "tab:green"),
    fwd_ac3=("forward, lag 1, ac 3", "tab:orange"),
    fwd_ac1=("forward, lag 1, ac 1", "tab:red"),
    ac1_cseas=("centered, lag 2, ac 1, seasonal constant", "tab:purple"),
)

## cases with the same control as another case (their alpha differs only), left
## out of the control's figures: ac1_alphaT's control is ac1's
SAME_CONTROL = ["ac1_alphaT"]

## the experiments shown, with labels
EXPERIMENTS = dict(
    R="R",
    Ro="$R_o$",
    alpha_nhf=r"$\alpha$ net",
    alpha_fsns=r"$\alpha$ SW",
    alpha_lhflx=r"$\alpha$ LH",
    alpha_flns=r"$\alpha$ LW",
    noise="noise",
    F1="$F_1$",
)

## experiments computed but not in EXPERIMENTS' columns: F2 and eps together
EXTRA_EXPERIMENTS = ["F2_eps"]

## panels of the decomposition figure (as in the paper's RO-experiments
## figure): experiments whose effects add up to about the control's change,
## their sum, and the sum minus the control's change since the first window
DECOMP_PARTS = dict(
    noise="noise",
    R="$R$",
    F1="$F_1$",
    F2_eps=r"$F_2$, $\varepsilon$",
)
DECOMP_PANELS = dict(
    DECOMP_PARTS, sum="sum of effects", residual="sum $-$ control change"
)

## the statistics over time, with labels
STATS = dict(
    sigma=r"$\sigma$ (K)",
    skew="skewness",
    warm="warm contribution (K$^2$)",
    cold="cold contribution (K$^2$)",
    asym="warm $-$ cold (K$^2$)",
)

## windows of the table: start, the peak of El Nino (2010), the end
YEARS = [1870, 2010, 2080]

## lags of the lagged correlations (months)
LAGS = np.arange(-24, 25)

## the lagged correlations, with labels: (first variable, second variable)
LAG_PAIRS = dict(
    TT=("T_3", "T_3", "autocorrelation of $T$"),
    hh=("h_hat", "h_hat", r"autocorrelation of $\hat{h}$"),
    Th=("T_3", "h_hat", r"corr($T(t)$, $\hat{h}(t+$lag$)$)"),
)

## the case whose CESM2 data are the reference (centering doesn't affect the
## statistics, which use each window's own median or standard deviation)
REF_CASE = "ac1"


def get_stats(x, T_scale):
    """
    Statistics of DJF T in each window, mean over members (or copies),
    leaving out copies that diverged.

    Args:
        - x (xr.Dataset): CESM2 data or RO simulations with T_3, dims
          (member, year, time) in any order
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - stats (xr.Dataset): "sigma" (K), "skew", "warm", "cold", "asym"
          (K^2), dims (year,)
    """

    ## DJF means in K
    T_djf = T_scale * src.data.get_djf(x["T_3"])

    ## their std over time, for each member
    stats = xr.Dataset()
    stats["sigma"] = T_djf.std("time")

    ## and their skewness over time, for each member
    stats["skew"] = xr.apply_ufunc(
        scipy.stats.skew, T_djf, input_core_dims=[["time"]], kwargs={"axis": -1}
    )

    ## warm and cold contributions (about each window's median)
    contrib = src.ro.get_contributions(x, T_scale)
    stats["warm"] = contrib["warm"]
    stats["cold"] = contrib["cold"]

    ## the asymmetry: their difference
    stats["asym"] = contrib["warm"] - contrib["cold"]

    ## mean over members, without the diverged ones
    stats = src.ro.mean_over_copies(stats, src.ro.get_diverged(x))

    return stats


def get_monthly_stats(x, T_scale, year):
    """
    Standard deviation and skewness of monthly T in each calendar month, in
    one window, pooling members and times.

    Args:
        - x (xr.Dataset): CESM2 data or RO simulations with T_3
        - T_scale (float): standard deviation of T_3 (K)
        - year (int): the window's year label

    Returns:
        - monthly (dict of np.ndarray): "sigma" (K) and "skew" for months 1-12,
          each shape (12,)
    """

    ## the window, without diverged copies
    x_year = x.sel(year=year)
    x_year = x_year.isel(member=~src.ro.get_diverged(x_year).values)

    ## its T in K, shape (member, time), and each time's month
    T_year = T_scale * x_year["T_3"].transpose("member", "time")
    T = T_year.values
    months = T_year["time"].dt.month.values

    ## std and skewness of each calendar month, pooling members and times
    sigma = []
    skew = []
    for month in range(1, 13):
        ## this month's values, all members and years
        values = T[:, months == month].ravel()
        sigma.append(values.std())
        skew.append(scipy.stats.skew(values))

    ## as arrays, by statistic
    monthly = dict(sigma=np.array(sigma), skew=np.array(skew))
    return monthly


def lag_corr(a, b, lags):
    """
    Correlation of a(t) with b(t + lag), pooling members.

    Args:
        - a, b (np.ndarray): values, shape (member, time)
        - lags (np.ndarray): lags (months)

    Returns:
        - corr (np.ndarray): one correlation per lag
    """

    ## line up a(t) and b(t + lag) for each lag
    n_time = a.shape[1]
    corr = []
    for lag in lags:
        if lag >= 0:
            x = a[:, : n_time - lag]
            y = b[:, lag:]
        else:
            x = a[:, -lag:]
            y = b[:, : n_time + lag]

        ## correlation over all members and times
        corr.append(np.corrcoef(x.ravel(), y.ravel())[0, 1])

    return np.array(corr)


def get_lag_corrs(x, year):
    """
    Lagged correlations of T and h_hat in one window (LAG_PAIRS, at LAGS).

    Args:
        - x (xr.Dataset): CESM2 data or RO simulations with T_3 and h_hat
        - year (int): the window's year label

    Returns:
        - corrs (dict of np.ndarray): by key of LAG_PAIRS, one correlation per
          lag
    """

    ## the window, without diverged copies, shape (member, time)
    x_year = x.sel(year=year)
    x_year = x_year.isel(member=~src.ro.get_diverged(x_year).values)
    x_year = x_year.transpose("member", "time")

    ## each pair's lagged correlation
    corrs = {}
    for key, (var_a, var_b, _) in LAG_PAIRS.items():
        corrs[key] = lag_corr(x_year[var_a].values, x_year[var_b].values, LAGS)

    return corrs


def get_skew(x, T_scale):
    """
    Skewness of DJF T for each member (or copy) in each window.

    Args:
        - x (xr.Dataset): CESM2 data or RO simulations with T_3
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - skew (xr.DataArray): skewness, dims (member, year)
    """

    ## DJF means in K, then their skewness over time
    T_djf = T_scale * src.data.get_djf(x["T_3"])
    skew = xr.apply_ufunc(
        scipy.stats.skew, T_djf, input_core_dims=[["time"]], kwargs={"axis": -1}
    )

    return skew


def plot_effects(effects, rows):
    """
    Each experiment's effect over time (one column per experiment), one row per
    statistic, one line per case.

    Args:
        - effects (dict of dict of xr.Dataset): effects (from get_effects), by
          case tag, then experiment
        - rows (dict): statistic (variable of the effects) -> y-axis label

    Returns:
        - fig (matplotlib Figure)
    """

    ## rows: statistics; columns: experiments; one y-axis per row
    fig, axs = plt.subplots(
        len(rows),
        len(EXPERIMENTS),
        figsize=(16, 4.5),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for j, (name, label) in enumerate(EXPERIMENTS.items()):
        for i, stat in enumerate(rows):
            ax = axs[i, j]

            ## one line per case
            for tag, (case_label, color) in CASES.items():
                e = effects[tag][name][stat]
                ax.plot(e["year"], e, c=color, label=case_label)

            ## zero line and 2010 marker
            ax.axhline(0, c="gray", lw=0.5)
            ax.axvline(2010, c="gray", lw=0.5, ls=":")

        ## titles
        axs[0, j].set_title(f"effect of {label}", fontsize=10)

    ## row labels and one legend
    for i, ylabel in enumerate(rows.values()):
        axs[i, 0].set_ylabel(ylabel)
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=6
    )

    return fig


def get_effects(case_dir, sims_ctrl, T_scale):
    """
    Effects of the experiments on the warm, cold and total contributions to
    the variance, and on the skewness of DJF T.

    Args:
        - case_dir (str): the case's cache folder
        - sims_ctrl (xr.Dataset): the control's simulations
        - T_scale (float): standard deviation of T_3 (K)

    Returns:
        - effects (dict of xr.Dataset): by experiment (EXPERIMENTS and
          EXTRA_EXPERIMENTS), "warm", "cold", "total" (K^2) and "skew",
          control minus experiment, mean over the copies that diverged in
          neither, dims (year,); and "ctrl": the control's change since the
          first window (mean over the copies that didn't diverge)
    """

    ## the control's contributions, skewness and diverged copies, dims
    ## (member, year)
    contrib_ctrl = src.ro.get_contributions(sims_ctrl, T_scale)
    contrib_ctrl["skew"] = get_skew(sims_ctrl, T_scale)
    diverged_ctrl = src.ro.get_diverged(sims_ctrl)

    ## each experiment: control minus experiment, mean over the copies that
    ## diverged in neither
    effects = {}
    for name in list(EXPERIMENTS) + EXTRA_EXPERIMENTS:
        ## the experiment's contributions and skewness
        sims = xr.open_dataset(f"{case_dir}/sims_{name}.nc")
        contrib = src.ro.get_contributions(sims, T_scale)
        contrib["skew"] = get_skew(sims, T_scale)

        ## the difference, averaged without copies diverged in either run
        diverged = diverged_ctrl | src.ro.get_diverged(sims)
        effect = src.ro.mean_over_copies(contrib_ctrl - contrib, diverged)
        effects[name] = effect[["warm", "cold", "total", "skew"]]

        ## report any diverged copies
        n_diverged = int(diverged.sum())
        if n_diverged > 0:
            print(f"  {name}: left out {n_diverged} diverged (copy, window) pairs")
        else:
            pass

    ## the control's change since the first window, for comparison with the
    ## sum of the effects
    ctrl = src.ro.mean_over_copies(contrib_ctrl, diverged_ctrl)
    ctrl = ctrl[["warm", "cold", "total", "skew"]]
    effects["ctrl"] = ctrl - ctrl.isel(year=0)

    return effects


def plot_decomp(effects, rows):
    """
    The effects of the parts of the RO (DECOMP_PARTS), their sum, and the
    sum minus the control's change since the first window (one column each),
    one row per statistic, one line per case; as in the paper's RO-experiments
    figure. The
    sum differs from the control's change by the interactions between parts,
    which the last column shows (with the opposite sign).

    Args:
        - effects (dict of dict of xr.Dataset): effects and control changes
          (from get_effects), by case tag, then experiment (or "ctrl")
        - rows (dict): statistic (variable of the effects) -> y-axis label

    Returns:
        - fig (matplotlib Figure)
    """

    ## rows: statistics; columns: parts, sum, control; one y-axis per row
    fig, axs = plt.subplots(
        len(rows),
        len(DECOMP_PANELS),
        figsize=(13, 4.5),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for tag, (case_label, color) in CASES.items():
        ## skip cases whose experiments in these panels match another case's
        ## (their alpha differs only, which these experiments don't split)
        if tag in SAME_CONTROL:
            continue
        else:
            pass

        ## the curves of each panel: the parts' effects, and their sum
        curves = {}
        curves["sum"] = 0
        for name in DECOMP_PARTS:
            curves[name] = effects[tag][name]
            curves["sum"] = curves["sum"] + effects[tag][name]

        ## and the sum minus the control's change since the first window
        curves["residual"] = curves["sum"] - effects[tag]["ctrl"]

        ## one line per case in each panel
        for j, name in enumerate(DECOMP_PANELS):
            for i, stat in enumerate(rows):
                e = curves[name][stat]
                axs[i, j].plot(e["year"], e, c=color, label=case_label)

    ## zero lines, 2010 markers, titles and row labels
    for j, label in enumerate(DECOMP_PANELS.values()):
        for i in range(len(rows)):
            axs[i, j].axhline(0, c="gray", lw=0.5)
            axs[i, j].axvline(2010, c="gray", lw=0.5, ls=":")
        if j < len(DECOMP_PARTS):
            axs[0, j].set_title(f"effect of {label}", fontsize=10)
        else:
            axs[0, j].set_title(label, fontsize=10)
    for i, ylabel in enumerate(rows.values()):
        axs[i, 0].set_ylabel(ylabel)

    ## one legend
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5
    )

    return fig


def plot_control(stats, from_start):
    """
    Statistics over time for CESM2 and each case (top row), and the RO minus
    CESM2 (bottom row), one column per statistic.

    Args:
        - stats (dict of xr.Dataset): statistics (from get_stats), by "CESM2"
          and case tag, dims (year,)
        - from_start (bool): if True, subtract each curve's value in the first
          window, so the curves show the change since then (and the bottom row
          the error in that change)

    Returns:
        - fig (matplotlib Figure)
    """

    ## the curves to plot: as they are, or minus their first-window value
    curves = {}
    for key, x in stats.items():
        if from_start:
            curves[key] = x - x.isel(year=0)
        else:
            curves[key] = x

    ## rows: values, RO minus CESM2; columns: statistics
    fig, axs = plt.subplots(
        2, len(STATS), figsize=(16, 5.5), sharex=True, layout="constrained"
    )
    for j, (name, label) in enumerate(STATS.items()):
        ## CESM2 thick gray
        cesm = curves["CESM2"][name]
        axs[0, j].plot(cesm["year"], cesm, c="k", lw=3, alpha=0.4, label="CESM2")

        ## each case in its color, and its error
        for tag, (case_label, color) in CASES.items():
            ## skip cases whose control is another case's
            if tag in SAME_CONTROL:
                continue
            else:
                pass

            ## the case, and its difference from CESM2
            x = curves[tag][name]
            axs[0, j].plot(x["year"], x, c=color, label=case_label)
            axs[1, j].plot(x["year"], x - cesm, c=color)

        ## titles and zero lines
        if from_start:
            axs[0, j].set_title(f"{label}, change since {YEARS[0]}", fontsize=10)
            axs[0, j].axhline(0, c="gray", lw=0.5)
        else:
            axs[0, j].set_title(label, fontsize=10)
        axs[1, j].axhline(0, c="gray", lw=0.5)
        axs[1, j].set_title("RO $-$ CESM2", fontsize=9)

    ## one legend
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4
    )

    return fig


def compute_summary(x, T_scale, case_dir=None):
    """
    Everything the figures and tables need from one case (or CESM2), as one
    dataset to cache: statistics over time, sigma and skewness by calendar
    month and lagged correlations in the first and last windows, and (for RO
    cases) the experiments' effects.

    Args:
        - x (xr.Dataset): CESM2 data or the control's RO simulations
        - T_scale (float): standard deviation of T_3 (K)
        - case_dir (str or None): the case's folder, to compute the effects;
          None for CESM2 (no effects)

    Returns:
        - summary (xr.Dataset): "stat_<name>" (dims year), "monthly_<name>"
          (dims window, month), "corr_<key>" (dims window, lag), and for RO
          cases "effect_<stat>" (dims experiment, year; experiment "ctrl" is
          the control's change since the first window)
    """

    ## statistics over time
    summary = xr.Dataset()
    stats = get_stats(x, T_scale)
    for name in STATS:
        summary[f"stat_{name}"] = stats[name]

    ## monthly statistics and lagged correlations in the first and last
    ## windows
    windows = [YEARS[0], YEARS[-1]]
    monthly = {}
    corrs = {}
    for year in windows:
        ## each window's statistics by month, and its correlations by lag
        monthly[year] = get_monthly_stats(x, T_scale, year)
        corrs[year] = get_lag_corrs(x, year)

    ## as arrays: monthly (window, month), correlations (window, lag)
    for name in ["sigma", "skew"]:
        values = np.stack([monthly[year][name] for year in windows])
        summary[f"monthly_{name}"] = xr.DataArray(
            values,
            dims=("window", "month"),
            coords=dict(window=windows, month=np.arange(1, 13)),
        )
    for key in LAG_PAIRS:
        values = np.stack([corrs[year][key] for year in windows])
        summary[f"corr_{key}"] = xr.DataArray(
            values, dims=("window", "lag"), coords=dict(window=windows, lag=LAGS)
        )

    ## the effects, one row per experiment (and "ctrl"), for RO cases only
    if case_dir is None:
        pass
    else:
        ## effects by experiment (and the control's change, "ctrl")
        effects = get_effects(case_dir, x, T_scale)
        names = list(effects)
        for stat in ["warm", "cold", "total", "skew"]:
            ## stack the experiments along a new dimension
            rows = []
            for name in names:
                rows.append(effects[name][stat])

            ## labeled by experiment name
            stacked = xr.concat(rows, dim="experiment")
            summary[f"effect_{stat}"] = stacked.assign_coords(experiment=names)

    return summary


def unpack_summary(summary):
    """
    The cached summary of one case (from compute_summary), in the forms the
    figures and tables use.

    Args:
        - summary (xr.Dataset): from compute_summary

    Returns:
        - stats (xr.Dataset): statistics over time (variables of STATS, dims
          year)
        - monthly (dict): by window year, dict of "sigma", "skew" arrays (12,)
        - corrs (dict): by window year, dict of LAG_PAIRS keys -> arrays
        - effects (dict or None): by experiment (and "ctrl"), xr.Dataset of
          "warm", "cold", "total", "skew" (dims year); None for CESM2
    """

    ## statistics over time
    stats = xr.Dataset()
    for name in STATS:
        stats[name] = summary[f"stat_{name}"]

    ## monthly statistics and correlations, by window
    monthly = {}
    corrs = {}
    for year in summary["window"].values:
        ## keyed by int year, as the figures index them
        year = int(year)
        monthly[year] = {}
        for name in ["sigma", "skew"]:
            monthly[year][name] = summary[f"monthly_{name}"].sel(window=year).values
        ## the correlations of each pair
        corrs[year] = {}
        for key in LAG_PAIRS:
            corrs[year][key] = summary[f"corr_{key}"].sel(window=year).values

    ## effects by experiment, if the summary has them
    if "experiment" in summary.dims:
        effects = {}
        for name in summary["experiment"].values:
            effect = xr.Dataset()
            for stat in ["warm", "cold", "total", "skew"]:
                effect[stat] = summary[f"effect_{stat}"].sel(experiment=name)
            effects[str(name)] = effect.drop_vars("experiment")
    else:
        effects = None

    return stats, monthly, corrs, effects


## each case's statistics, monthly statistics, lagged correlations and
## effects (cached); CESM2's from REF_CASE, and its lagged correlations also with the
## published case's h_hat (one regression per calendar month)
stats = {}
monthly = {}
corrs = {}
effects = {}
for tag in CASES:
    ## the case's CESM2 data, T scale and control simulations (opened lazily:
    ## read only if a summary is computed)
    case_dir = f"{OUT_DIR}/{tag}"
    data = xr.open_dataset(f"{case_dir}/data.nc")
    T_scale = data.attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

    ## CESM2's summary, once, from REF_CASE's data
    if tag == REF_CASE:
        fp = src.data.get_cache_fp(CACHE_SUBDIR, "CESM2.nc")
        summary = src.data.load_or_compute(
            fp, lambda: compute_summary(data, T_scale), recompute=RECOMPUTE
        )
        stats["CESM2"], monthly["CESM2"], corrs["CESM2"], _ = unpack_summary(summary)
    else:
        pass

    ## CESM2's lagged correlations with h_hat from monthly regressions
    if tag == "published":
        fp = src.data.get_cache_fp(CACHE_SUBDIR, "CESM2_hmonth.nc")
        summary = src.data.load_or_compute(
            fp, lambda: compute_summary(data, T_scale), recompute=RECOMPUTE
        )
        _, _, corrs["CESM2_hmonth"], _ = unpack_summary(summary)
    else:
        pass

    ## the RO's summary: statistics, monthly statistics, lagged correlations
    ## and experiment effects
    fp = src.data.get_cache_fp(CACHE_SUBDIR, f"{tag}.nc")
    summary = src.data.load_or_compute(
        fp,
        lambda: compute_summary(sims_ctrl, T_scale, case_dir=case_dir),
        recompute=RECOMPUTE,
    )
    stats[tag], monthly[tag], corrs[tag], effects[tag] = unpack_summary(summary)
    print(f"loaded {tag}", flush=True)

## table 1: each statistic in YEARS, its changes, and the RO's error
lines = [
    "Statistics of DJF T_3 (mean over CESM2 members or RO copies): sigma (K),",
    "skewness;",
    "warm, cold contributions to the variance and asymmetry = warm - cold (K^2).",
    f"Values in {YEARS}, changes between them, and the RO minus CESM2 error.",
]
for name in STATS:
    lines.append(f"\n{name}")
    header = f"{'case':36s}"
    for year in YEARS:
        header += f"{year:>8d}"
    header += f"{'chg1':>8s}{'chg2':>8s}{'err1':>8s}{'err2':>8s}{'err3':>8s}"
    lines.append(header)
    for tag in ["CESM2"] + list(CASES):
        ## values in YEARS and the changes 1870 -> 2010 -> 2080
        x = stats[tag][name]
        values = [float(x.sel(year=year)) for year in YEARS]
        row = f"{tag:36s}" + "".join(f"{v:8.2f}" for v in values)
        row += f"{values[1] - values[0]:8.2f}{values[2] - values[1]:8.2f}"

        ## the RO's error in each window (blank for CESM2)
        if tag == "CESM2":
            pass
        else:
            for year in YEARS:
                error = float((x - stats["CESM2"][name]).sel(year=year))
                row += f"{error:8.2f}"
        lines.append(row)
lines.append(
    "(chg1 = 1870 -> 2010, chg2 = 2010 -> 2080; err = RO - CESM2 in each year)"
)

## table 2: effects of the experiments in 2010 and 2080
lines.append("\nEffects (control minus experiment, mean over copies, K^2), warm / cold")
for year in [2010, 2080]:
    lines.append(f"\n{year}")
    header = f"{'case':36s}"
    for label in EXPERIMENTS:
        header += f"{label:>13s}"
    lines.append(header)
    for tag in CASES:
        row = f"{tag:36s}"
        for name in EXPERIMENTS:
            e = effects[tag][name].sel(year=year)
            row += f"  {float(e['warm']):5.2f}/{float(e['cold']):5.2f}"
        lines.append(row)

    ## the same for the total variance (K^2) and skewness
    lines.append(f"{year}, variance (K^2) / skewness")
    for tag in CASES:
        row = f"{tag:36s}"
        for name in EXPERIMENTS:
            e = effects[tag][name].sel(year=year)
            row += f"  {float(e['total']):5.2f}/{float(e['skew']):5.2f}"
        lines.append(row)

## print and save the tables
text = "\n".join(lines)
print(text)
with open(f"{OUT_DIR}/tables_robustness.txt", "w") as f:
    f.write(text + "\n")

## figure 1: statistics over time (top) and RO minus CESM2 (bottom); then the
## same with each curve's 1870 value removed, to compare the changes
fig = plot_control(stats, from_start=False)
src.plot.save_fig(fig, "robustness_control", subdir="ro_sensitivity", png=True)
fig = plot_control(stats, from_start=True)
src.plot.save_fig(fig, "robustness_control_change", subdir="ro_sensitivity", png=True)

## figure 2: effects over time, on the warm and cold contributions; then on the
## total variance and the skewness (which vary less between settings)
fig = plot_effects(effects, dict(warm="on warm (K$^2$)", cold="on cold (K$^2$)"))
src.plot.save_fig(fig, "robustness_effects", subdir="ro_sensitivity", png=True)
fig = plot_effects(effects, dict(total="on variance (K$^2$)", skew="on skewness"))
src.plot.save_fig(fig, "robustness_effects_var_skew", subdir="ro_sensitivity", png=True)

## figure 2b: the paper's decomposition (noise, R, F1, F2 and eps, their sum,
## the sum minus the control's change), on warm and cold, then on variance and skewness
fig = plot_decomp(effects, dict(warm="on warm (K$^2$)", cold="on cold (K$^2$)"))
src.plot.save_fig(fig, "robustness_decomp", subdir="ro_sensitivity", png=True)
fig = plot_decomp(effects, dict(total="on variance (K$^2$)", skew="on skewness"))
src.plot.save_fig(fig, "robustness_decomp_var_skew", subdir="ro_sensitivity", png=True)

## figure 3: sigma (top) and skewness (bottom) by calendar month, in the
## first and last windows
months = np.arange(1, 13)
MONTHLY = dict(sigma=r"$\sigma$ (K)", skew="skewness")
fig, axs = plt.subplots(
    2, 2, figsize=(9, 6), sharex=True, sharey="row", layout="constrained"
)
for i, (name, label) in enumerate(MONTHLY.items()):
    for j, year in enumerate([YEARS[0], YEARS[-1]]):
        ax = axs[i, j]

        ## CESM2 thick gray, each case in its color
        ax.plot(
            months, monthly["CESM2"][year][name], c="k", lw=3, alpha=0.4, label="CESM2"
        )
        for tag, (case_label, color) in CASES.items():
            ## skip cases whose control is another case's
            if tag in SAME_CONTROL:
                continue
            else:
                pass
            ax.plot(months, monthly[tag][year][name], c=color, label=case_label)

        ## zero line for skewness, titles
        if name == "skew":
            ax.axhline(0, c="gray", lw=0.5)
        else:
            ax.set_title(f"monthly $T$ by calendar month, {year}", fontsize=10)
    axs[i, 0].set_ylabel(label)
for ax in axs[1]:
    ax.set_xticks(months)
    ax.set_xlabel("month")
fig.legend(
    *axs[0, 0].get_legend_handles_labels(), loc="outside right center", fontsize=8
)
src.plot.save_fig(fig, "robustness_seasonal", subdir="ro_sensitivity", png=True)

## figure 4: lagged correlations of T and h_hat, in the first (top) and last
## (bottom) windows
fig, axs = plt.subplots(
    2, len(LAG_PAIRS), figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
)
for i, year in enumerate([YEARS[0], YEARS[-1]]):
    for j, (key, (_, _, label)) in enumerate(LAG_PAIRS.items()):
        ax = axs[i, j]

        ## CESM2 thick gray (h_hat from one regression), and thin dashed gray
        ## (h_hat by calendar month, the published case's)
        ax.plot(LAGS, corrs["CESM2"][year][key], c="k", lw=3, alpha=0.4, label="CESM2")
        ax.plot(
            LAGS,
            corrs["CESM2_hmonth"][year][key],
            c="k",
            lw=1,
            ls="--",
            alpha=0.6,
            label=r"CESM2, $\hat{h}$ by month",
        )

        ## each case in its color
        for tag, (case_label, color) in CASES.items():
            ## skip cases whose control is another case's
            if tag in SAME_CONTROL:
                continue
            else:
                pass
            ax.plot(LAGS, corrs[tag][year][key], c=color, label=case_label)

        ## zero lines and titles
        ax.axhline(0, c="gray", lw=0.5)
        ax.axvline(0, c="gray", lw=0.5)
        ax.set_title(f"{label}, {year}", fontsize=10)
for ax in axs[1]:
    ax.set_xlabel("lag (months)")
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
src.plot.save_fig(fig, "robustness_lagcorr", subdir="ro_sensitivity", png=True)
