"""
Summary for #12: which RO results hold across the leading fit settings, and how
large the RO's errors against CESM2 are compared with the changes we want to
explain. Reads the caches of simulate_case.py (nothing is refitted or
resimulated).

Cases (src.ro_cases.CASES), with labels:
    - published: the paper drafts' settings (lag 1 with centered differences,
      ac_order 3, alpha one fit per month, hand-tuned noise)
    - ac3, ac1: centered differences, lag 2, ac_order 3 or 1, alpha from XRO's
      fit (round 2); ac1 is round 3's choice
    - ac1_alphaT: as ac1, alpha fitted on T alone at lag 0 (round 3)
    - fwd_ac3, fwd_ac1: forward differences, lag 1, ac_order 3 or 1 (round 2)
    - ac1_cseas: as ac1, with a seasonal constant (one harmonic)
    - ac1_hwin, ac1_hwin_month: as ac1, with h regressed on T separately in each
      window (one coefficient, or one per calendar month), not pooled over windows
    - ac1_hmonth: as ac1, with h regressed on T for each calendar month (pooled
      over windows)
    - ac1_t50, ac1_rsst: as ac1, with T the Niño 3 temperature over the top 50 m,
      or relative SST (Niño 3 minus the 15S-15N mean SST)
    - ac1_noT3: as ac1, without the T^3 term in R (and alpha)

Case sets (CASE_SETS), chosen by the first command-line argument: "robustness"
(the leading schemes: published, ac3, ac1, ac1_alphaT, fwd_ac3, fwd_ac1; the
default), "cseas" (ac1 and the seasonal constant), "hhat" (ac1 and the three
h_hat tests), "tvar" (ac1 and the two other variables as T) or "noT3" (ac1
and ac1_noT3, without the T^3 term; #19). Each set's figures and table are named
after it (hhat_control.png, tables_hhat.txt, ...).

CESM2 reference: each case is compared with CESM2 in its own variable (the case
setting t_source, read from its config.json): one CESM2 curve per variable,
drawn thick gray (SST solid, 50 m temperature dashed, relative SST dotted).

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
diverged in either), on the variance of DJF T (mean square about each window's
median, K^2) and its skewness, where each experiment fixes one part of the RO
at its 1870 value (simulate_case.py).

Outputs, in SAVE_FP/ro_sensitivity/ (for the default set; another set's
names start with the set's name instead of robustness_):
    - robustness_control.png/pdf: sigma, skewness, warm, cold and asymmetry
      over time,
      CESM2 and each case (top), and RO minus CESM2 (bottom)
    - robustness_control_change.png/pdf: the same, minus each curve's 1870
      value (the change since 1870, and the error in that change)
    - robustness_effects_params.png/pdf: the effects of the RO's parts (R,
      F1, F2 and eps, the noise), the control's change since 1870 minus their
      sum (the interactions), and the control's change minus CESM2's (the RO's
      error), so the panels add up to CESM2's change since 1870
    - robustness_effects_Ro_alpha.png/pdf: the effects of R_o and of alpha
      (net flux), and R_o + alpha - R (the interaction of fixing R_o and alpha
      separately, against fixing R = R_o - alpha)
    - robustness_effects_alpha_parts.png/pdf: the effects of alpha's parts
      (shortwave, latent heat, longwave), and their sum minus the net flux's
      (sensible heat, which has no experiment, and the interactions)
    Each: variance (top) and skewness (bottom) over time, one line per case.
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
    python ro_sensitivity/robustness.py          # all cases
    python ro_sensitivity/robustness.py hhat     # the h_hat tests
    python ro_sensitivity/robustness.py tvar     # 50 m temperature, relative SST
    python ro_sensitivity/robustness.py noT3     # no T^3 term
"""

import json
import os
import sys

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
    ac1_hwin=("centered, lag 2, ac 1, h_hat per window", "tab:brown"),
    ac1_hwin_month=(
        "centered, lag 2, ac 1, h_hat per window and month",
        "tab:pink",
    ),
    ac1_hmonth=("centered, lag 2, ac 1, h_hat per month", "tab:olive"),
    ac1_t50=("centered, lag 2, ac 1, $T_{50}$", "tab:purple"),
    ac1_rsst=("centered, lag 2, ac 1, relative SST", "tab:orange"),
    ac1_noT3=("centered, lag 2, ac 1, no $T^3$", "tab:red"),
)


## sets of cases, each with its own figures and table (named after the set):
## the leading schemes (the report's cases), the seasonal constant, the h_hat
## tests (one regression of h on T, or one per calendar month, pooled over
## windows or per window), other variables as T, and no T^3 term (#19)
CASE_SETS = dict(
    robustness=["published", "ac3", "ac1", "ac1_alphaT", "fwd_ac3", "fwd_ac1"],
    cseas=["ac1", "ac1_cseas"],
    hhat=["ac1", "ac1_hmonth", "ac1_hwin", "ac1_hwin_month"],
    tvar=["ac1", "ac1_t50", "ac1_rsst"],
    noT3=["ac1", "ac1_noT3"],
)

## the set to plot: the first command-line argument, or all cases
if len(sys.argv) > 1:
    SET_NAME = sys.argv[1]
else:
    SET_NAME = "robustness"

## keep only that set's cases (labels and colors as above)
set_cases = dict()
for tag in CASE_SETS[SET_NAME]:
    set_cases[tag] = CASES[tag]
CASES = set_cases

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

## the RO's parts whose effects add up to about the control's change (as in
## the paper's RO-experiments figure)
PARAM_PARTS = dict(
    R="effect of $R$",
    F1="effect of $F_1$",
    F2_eps=r"effect of $F_2$, $\varepsilon$",
    noise="effect of noise",
)

## the heat flux feedback's parts (no sensible-heat experiment)
ALPHA_PARTS = dict(
    alpha_fsns=r"effect of $\alpha$ SW",
    alpha_lhflx=r"effect of $\alpha$ LH",
    alpha_flns=r"effect of $\alpha$ LW",
)

## rows of the effect figures: variance and skewness of DJF T
EFFECT_ROWS = dict(total="on variance (K$^2$)", skew="on skewness")

## CESM2's curve for each variable used as T: label and line style
CESM2_STYLES = dict(
    sst=("CESM2", "-"),
    ml50=("CESM2, $T_{50}$", "--"),
    rsst=("CESM2, relative SST", ":"),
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
        - stats (xr.Dataset): "sigma" (K), "skew", "warm", "cold", "asym",
          "total" (the mean square about the median, K^2), dims (year,)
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

    ## the variance as in the effects (mean square about the median), to
    ## compare CESM2's change with the control's
    stats["total"] = contrib["total"]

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


def plot_effect_panels(curves, titles, rows, skip=()):
    """
    Effects (or sums of them) over time, one column per panel, one row per
    statistic, one line per case.

    Args:
        - curves (dict of dict of xr.Dataset): by case tag, then panel name,
          datasets with the statistics of rows, dims (year,)
        - titles (dict): panel name -> title, in column order
        - rows (dict): statistic -> y-axis label
        - skip (sequence of str): case tags left out (e.g. those whose curves
          in these panels repeat another case's)

    Returns:
        - fig (matplotlib Figure)
    """

    ## rows: statistics; columns: panels; one y-axis per row
    fig, axs = plt.subplots(
        len(rows),
        len(titles),
        figsize=(2.3 * len(titles), 4.5),
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for tag, (case_label, color) in CASES.items():
        ## skip cases whose curves repeat another case's
        if tag in skip:
            continue
        else:
            pass

        ## one line per case in each panel
        for j, name in enumerate(titles):
            for i, stat in enumerate(rows):
                e = curves[tag][name][stat]
                axs[i, j].plot(e["year"], e, c=color, label=case_label)

    ## zero lines, 2010 markers, titles and row labels
    for j, title in enumerate(titles.values()):
        for i in range(len(rows)):
            axs[i, j].axhline(0, c="gray", lw=0.5)
            axs[i, j].axvline(2010, c="gray", lw=0.5, ls=":")
        axs[0, j].set_title(title, fontsize=10)
    for i, ylabel in enumerate(rows.values()):
        axs[i, 0].set_ylabel(ylabel)

    ## one legend: 4 columns, or 2 if the figure is narrow
    if len(titles) < 5:
        ncols = 2
    else:
        ncols = 4
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=ncols,
        fontsize=8,
    )

    return fig


def get_t_source(case_dir):
    """
    The variable a case uses as T (its t_source setting; "sst" for cases run
    before the setting existed).

    Args:
        - case_dir (str): the case's folder, with config.json

    Returns:
        - t_source (str): "sst", "ml50" or "rsst"
    """

    ## the case's settings
    with open(f"{case_dir}/config.json") as f:
        config = json.load(f)

    ## older cases have no t_source: they used SST
    if "t_source" in config:
        t_source = config["t_source"]
    else:
        t_source = "sst"

    return t_source


def plot_cesm2(ax, x, t_source):
    """
    One CESM2 curve, thick gray, with its variable's line style and label.

    Args:
        - ax (matplotlib Axes): where to plot
        - x (array-like or xr.DataArray): the values; an xr.DataArray with a
          "year" coordinate, or a tuple (x-values, y-values)
        - t_source (str): the variable used as T (key of CESM2_STYLES)

    Returns:
        - None
    """

    ## style of this variable's curve
    label, ls = CESM2_STYLES[t_source]

    ## a DataArray over years, or explicit x and y values
    if isinstance(x, tuple):
        ax.plot(x[0], x[1], c="k", lw=3, alpha=0.4, ls=ls, label=label)
    else:
        ax.plot(x["year"], x, c="k", lw=3, alpha=0.4, ls=ls, label=label)

    return None


def plot_control(stats, from_start):
    """
    Statistics over time for CESM2 and each case (top row), and the RO minus
    CESM2 (bottom row), one column per statistic.

    Args:
        - stats (dict of xr.Dataset): statistics (from get_stats), by
          "CESM2_<t_source>" and case tag, dims (year,)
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
        ## CESM2 in each variable used as T, thick gray
        for t_source in CESM2_SOURCES:
            plot_cesm2(axs[0, j], curves[f"CESM2_{t_source}"][name], t_source)

        ## each case in its color, and its error
        for tag, (case_label, color) in CASES.items():
            ## skip cases whose control is another case's
            if tag in SAME_CONTROL:
                continue
            else:
                pass

            ## the case, and its difference from CESM2 in its own variable
            x = curves[tag][name]
            cesm = curves[f"CESM2_{T_SOURCES[tag]}"][name]

            ## the case (top) and its error (bottom)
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
    for name in list(STATS) + ["total"]:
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
        ## effects by experiment (and the control's change, "ctrl"), stacked
        ## along an "experiment" dimension
        effects = src.ro.get_effects(
            case_dir, x, T_scale, list(EXPERIMENTS) + EXTRA_EXPERIMENTS
        )
        summary = summary.merge(src.ro.effects_to_dataset(effects))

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

    ## statistics over time (the variance "total" only in newer caches)
    stats = xr.Dataset()
    for name in list(STATS) + ["total"]:
        if f"stat_{name}" in summary:
            stats[name] = summary[f"stat_{name}"]
        else:
            pass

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
        effects = src.ro.effects_from_dataset(summary)
    else:
        effects = None

    return stats, monthly, corrs, effects


## each case's statistics, monthly statistics, lagged correlations and
## effects (cached); CESM2's in each variable used as T (SST from REF_CASE's
## data, the others from the case's own), and its lagged correlations also
## with the published case's h_hat (one regression per calendar month)
stats = {}
monthly = {}
corrs = {}
effects = {}

## CESM2's lagged correlations with h_hat from monthly regressions, from the
## published case's data (read even when that case isn't in the set)
data_hmonth = xr.open_dataset(f"{OUT_DIR}/published/data.nc")
fp = src.data.get_cache_fp(CACHE_SUBDIR, "CESM2_hmonth.nc")
summary = src.data.load_or_compute(
    fp,
    lambda: compute_summary(data_hmonth, data_hmonth.attrs["T_scale"]),
    recompute=RECOMPUTE,
)
_, _, corrs["CESM2_hmonth"], _ = unpack_summary(summary)

## the variable each case uses as T, and the variables present (in order)
T_SOURCES = {}
CESM2_SOURCES = []
for tag in CASES:
    T_SOURCES[tag] = get_t_source(f"{OUT_DIR}/{tag}")
    if T_SOURCES[tag] in CESM2_SOURCES:
        pass
    else:
        CESM2_SOURCES.append(T_SOURCES[tag])

## CESM2's summary in each variable: SST from REF_CASE's data (one h_hat
## regression), the others from the first case with that variable
for t_source in CESM2_SOURCES:
    ## the case whose CESM2 data to use
    if t_source == "sst":
        ref_tag = REF_CASE
    else:
        ref_tag = None
        for tag in CASES:
            if ref_tag is None and T_SOURCES[tag] == t_source:
                ref_tag = tag
            else:
                pass

    ## its data, and the cached summary
    ref_data = xr.open_dataset(f"{OUT_DIR}/{ref_tag}/data.nc")
    key = f"CESM2_{t_source}"
    fp = src.data.get_cache_fp(CACHE_SUBDIR, f"{key}.nc")
    summary = src.data.load_or_compute(
        fp,
        lambda: compute_summary(ref_data, ref_data.attrs["T_scale"]),
        recompute=RECOMPUTE,
    )
    stats[key], monthly[key], corrs[key], _ = unpack_summary(summary)

for tag in CASES:
    ## the case's T scale and control simulations (opened lazily: read only if
    ## a summary is computed)
    case_dir = f"{OUT_DIR}/{tag}"
    data = xr.open_dataset(f"{case_dir}/data.nc")
    T_scale = data.attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{case_dir}/sims_ctrl.nc")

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
    ## CESM2 in each variable, then the cases
    rows_tags = []
    for t_source in CESM2_SOURCES:
        rows_tags.append(f"CESM2_{t_source}")
    rows_tags = rows_tags + list(CASES)
    for tag in rows_tags:
        ## values in YEARS and the changes 1870 -> 2010 -> 2080
        x = stats[tag][name]
        values = [float(x.sel(year=year)) for year in YEARS]
        row = f"{tag:36s}" + "".join(f"{v:8.2f}" for v in values)
        row += f"{values[1] - values[0]:8.2f}{values[2] - values[1]:8.2f}"

        ## the RO's error in each window, against CESM2 in the same variable
        ## (blank for CESM2)
        if tag.startswith("CESM2"):
            pass
        else:
            cesm = stats[f"CESM2_{T_SOURCES[tag]}"][name]
            for year in YEARS:
                error = float((x - cesm).sel(year=year))
                row += f"{error:8.2f}"
        lines.append(row)
lines.append(
    "(chg1 = 1870 -> 2010, chg2 = 2010 -> 2080; err = RO - CESM2 in each year,"
    " CESM2 in the case's own variable)"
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
with open(f"{OUT_DIR}/tables_{SET_NAME}.txt", "w") as f:
    f.write(text + "\n")

## figure 1: statistics over time (top) and RO minus CESM2 (bottom); then the
## same with each curve's 1870 value removed, to compare the changes
fig = plot_control(stats, from_start=False)
src.plot.save_fig(fig, f"{SET_NAME}_control", subdir="ro_sensitivity", png=True)
fig = plot_control(stats, from_start=True)
src.plot.save_fig(fig, f"{SET_NAME}_control_change", subdir="ro_sensitivity", png=True)

## figures 2a-c: effects on variance and skewness over time. The curves of
## each panel, by case: the effects, and the sums the panels compare
curves = {}
for tag in CASES:
    e = effects[tag]
    curves[tag] = {}

    ## the RO's parts, and their sum
    param_sum = 0
    for name in PARAM_PARTS:
        curves[tag][name] = e[name]
        param_sum = param_sum + e[name]

    ## the interactions: the control's change since 1870 minus the parts' sum
    curves[tag]["ctrl_minus_sum"] = e["ctrl"] - param_sum

    ## the RO's error in the change since 1870: the control's change minus
    ## CESM2's (same variable, same statistics: variance as the mean square
    ## about the median, and skewness)
    cesm = stats[f"CESM2_{T_SOURCES[tag]}"]
    cesm_change = xr.Dataset()
    cesm_change["total"] = cesm["total"] - cesm["total"].isel(year=0)
    cesm_change["skew"] = cesm["skew"] - cesm["skew"].isel(year=0)
    curves[tag]["ctrl_minus_cesm2"] = e["ctrl"][list(EFFECT_ROWS)] - cesm_change

    ## R_o and alpha, and their interaction: R = R_o - alpha, so fixing R_o
    ## and alpha separately adds up to fixing R only without interactions
    curves[tag]["Ro"] = e["Ro"]
    curves[tag]["alpha_nhf"] = e["alpha_nhf"]
    curves[tag]["Ro_alpha_minus_R"] = e["Ro"] + e["alpha_nhf"] - e["R"]

    ## alpha's parts, and their sum minus the net flux's
    alpha_sum = 0
    for name in ALPHA_PARTS:
        curves[tag][name] = e[name]
        alpha_sum = alpha_sum + e[name]
    curves[tag]["alpha_sum_minus_net"] = alpha_sum - e["alpha_nhf"]

## figure 2a: the RO's parts, the interactions and the RO's error (cases with
## the same control as another case left out: these experiments don't
## involve alpha)
titles = dict(
    PARAM_PARTS,
    ctrl_minus_sum="control change\n$-$ sum of effects",
    ctrl_minus_cesm2="control change\n$-$ CESM2 change",
)
fig = plot_effect_panels(curves, titles, EFFECT_ROWS, skip=SAME_CONTROL)
src.plot.save_fig(fig, f"{SET_NAME}_effects_params", subdir="ro_sensitivity", png=True)

## figure 2b: R_o, alpha, and their interaction
titles = dict(
    Ro="effect of $R_o$",
    alpha_nhf=r"effect of $\alpha$ net",
    Ro_alpha_minus_R=r"$R_o$ + $\alpha$ net $-$ $R$",
)
fig = plot_effect_panels(curves, titles, EFFECT_ROWS)
src.plot.save_fig(
    fig, f"{SET_NAME}_effects_Ro_alpha", subdir="ro_sensitivity", png=True
)

## figure 2c: alpha's parts, and their sum minus the net flux's
titles = dict(ALPHA_PARTS, alpha_sum_minus_net=r"sum $-$ $\alpha$ net")
fig = plot_effect_panels(curves, titles, EFFECT_ROWS)
src.plot.save_fig(
    fig, f"{SET_NAME}_effects_alpha_parts", subdir="ro_sensitivity", png=True
)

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

        ## CESM2 in each variable thick gray, each case in its color
        for t_source in CESM2_SOURCES:
            plot_cesm2(ax, (months, monthly[f"CESM2_{t_source}"][year][name]), t_source)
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
src.plot.save_fig(fig, f"{SET_NAME}_seasonal", subdir="ro_sensitivity", png=True)

## figure 4: lagged correlations of T and h_hat, in the first (top) and last
## (bottom) windows
fig, axs = plt.subplots(
    2, len(LAG_PAIRS), figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
)
for i, year in enumerate([YEARS[0], YEARS[-1]]):
    for j, (key, (_, _, label)) in enumerate(LAG_PAIRS.items()):
        ax = axs[i, j]

        ## CESM2 in each variable thick gray (h_hat from one regression), and
        ## thin dashed gray (SST, h_hat by calendar month, the published case's)
        for t_source in CESM2_SOURCES:
            plot_cesm2(ax, (LAGS, corrs[f"CESM2_{t_source}"][year][key]), t_source)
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
src.plot.save_fig(fig, f"{SET_NAME}_lagcorr", subdir="ro_sensitivity", png=True)
