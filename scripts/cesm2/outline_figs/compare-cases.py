"""
Outline supporting figure: do the outline's claims about the RO hold for other
RO settings (#21, #12)?

One panel per claim, one row of panels per group of claims. In each panel: one
line per RO case (src.ro_cases.CASES), and one dot per quantity that the claim
compares. A claim holds in a case if its dots are on the expected sides of zero,
or in the expected order. Quantities:
    - changes over a period: early (1870 -> 2010) or late (2010 -> 2080)
    - variance (mean square about each window's median, K^2) and skewness of DJF
      T; "warm - cold" is the warm anomalies' contribution to the variance minus
      the cold ones' (El Niño weakening more than La Niña: negative). T is Niño 3
      SST, or the top 50 m's temperature in the case ac1_t50, for CESM2 too
    - effects of a part of the RO: control minus an experiment without that
      part's change since 1870 (src.ro_cases.get_case_effects). The late effect
      is the effect in 2080 minus that in 2010
    - alpha*_1 (yr^-1): linear feedback of the shortwave cloud effect, June-
      December mean, positive where it damps T; its low and mid cloud parts, and
      low cloud's change from k alone (sunlight blocked per % of cloud) and from
      beta alone (the clouds' response to T) (src.ro_cases.get_cloud_alpha)

Outputs, in SAVE_FP/outline/shared/: compare-cases.pdf/png, and
compare-cases.txt (all values).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 9
minutes, plus ~4 for each case that isn't saved:
    python outline_figs/compare-cases.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot

import src.plot
import src.ro
import src.ro_cases

## the cases, top to bottom: tag -> label. The reference is the default case,
## ac1_alphaTc (alpha on T alone, least squares, with a constant). ac1 differs
## from it only in alpha (XRO's fit: with h_hat, lag-2 instruments); the rows
## below ac1 differ from ac1 in one setting, so they keep ac1's alpha
CASES = dict(
    ac1_alphaTc=r"Reference ($\alpha$ on $T$)",
    ac1=r"$\alpha$ with $\hat{h}$, lag 2 (ac1)",
    ac3="ac1, 3 harmonics",
    fwd_ac1="ac1, forward differences",
    ac1_hmonth=r"ac1, $\hat{h}$ by month",
    ac1_hwin=r"ac1, $\hat{h}$ by window",
    ac1_t50="ac1, $T$: top 50 m",
    published="Published settings",
)

## the periods: name -> (first window, last window), by middle year
PERIODS = dict(early=(1870, 2010), late=(2010, 2080))

## the months of the cloud feedback, as in alpha-cloud.py
CLOUD_MONTHS = list(range(6, 13))

## the quantities: name -> (label, color). Names as in get_case_effects, and
## get_cloud_alpha. Colors as in ro-experiments.py and alpha-cloud.py (C0-C9:
## seaborn's colorblind palette, set by ro_tools.plot.set_plot_style)
QUANTITIES = dict(
    ctrl=("RO", "k"),
    cesm2=("CESM2", "0.65"),
    R=("$R$", "C4"),
    other_terms=("Other terms", "C9"),
    alpha_nhf=(r"$\alpha$", "C3"),
    Ro=("$R_o$", "C0"),
    alpha_fsns=("Shortwave", "C2"),
    other_fluxes=("Other fluxes", "C9"),
    cldlow=("Low", "C0"),
    cldmed=("Mid", "C1"),
    low_k=("$k$", "C3"),
    low_beta=(r"$\beta$", "C4"),
)

## the statistics: name -> x-axis label
STATS = dict(
    total="Variance (K$^2$)",
    skew="Skewness",
    warm_minus_cold="Warm $-$ cold (K$^2$)",
    alpha1=r"$\alpha^*_1$ (yr$^{-1}$)",
)

## the pairs that split R's and alpha's effects, for each change explained
SPLITS = [
    ("$R$ vs. other terms", ["R", "other_terms"]),
    (r"$\alpha$ vs. $R_o$", ["alpha_nhf", "Ro"]),
    ("Shortwave vs. other", ["alpha_fsns", "other_fluxes"]),
]

## the claims: row title -> panels, each (title, statistic, period, quantities)
CLAIMS = {
    "RO vs. CESM2": [
        ("Early variance", "total", "early", ["ctrl", "cesm2"]),
        ("Late variance", "total", "late", ["ctrl", "cesm2"]),
        ("Late skewness", "skew", "late", ["ctrl", "cesm2"]),
        ("Late asymmetry", "warm_minus_cold", "late", ["ctrl", "cesm2"]),
    ],
    "Early variance rise": [(title, "total", "early", names) for title, names in SPLITS]
    + [
        ("Low vs. mid cloud", "alpha1", "early", ["cldlow", "cldmed"]),
        (r"Low cloud: $k$ vs. $\beta$", "alpha1", "early", ["low_k", "low_beta"]),
    ],
    "Late variance drop": [(title, "total", "late", names) for title, names in SPLITS]
    + [("Low vs. mid cloud", "alpha1", "late", ["cldlow", "cldmed"])],
    "Late skewness drop": [(title, "skew", "late", names) for title, names in SPLITS],
}


def get_case_changes(tag):
    """
    Every quantity's change in both periods, for one case. Runs the case first if
    needed.

    Args:
        - tag (str): the case (a key of src.ro_cases.CASES)

    Returns:
        - changes (dict of float): (statistic, period, quantity) -> change, with
          the names of STATS, PERIODS and QUANTITIES
    """

    ## each quantity since 1870, dims (year,): first the RO's and CESM2's
    ## statistics, and the effects of the RO's parts
    since_ref = dict()
    for name, effect in src.ro_cases.get_case_effects(tag).items():
        since_ref["total", name] = effect["total"]
        since_ref["skew", name] = effect["skew"]
        since_ref["warm_minus_cold", name] = effect["warm"] - effect["cold"]

    ## then the cloud feedback's linear coefficient (not a change yet, but only
    ## differences between windows are used below)
    alpha = src.ro_cases.get_cloud_alpha(tag).sel(param="T1")
    alpha = src.ro.get_month_mean(alpha, CLOUD_MONTHS)
    for name in alpha.data_vars:
        since_ref["alpha1", name] = alpha[name]

    ## last window minus first window of each period
    changes = dict()
    for (stat, name), x in since_ref.items():
        for period, (first, last) in PERIODS.items():
            change = x.sel(year=last) - x.sel(year=first)
            changes[stat, period, name] = float(change)

    return changes


def plot_claim(ax, changes, stat, period, names):
    """
    One panel: the quantities of one claim (x) in every case (y).

    Args:
        - ax (matplotlib.axes.Axes): axis
        - changes (dict of dict): case -> output of get_case_changes
        - stat (str): key of STATS
        - period (str): key of PERIODS
        - names (list of str): keys of QUANTITIES

    Returns:
        - None
    """

    ## no change, and a faint line to follow each case across the row
    ax.axvline(0, c="k", lw=0.8)
    ys = np.arange(len(CASES))
    for y in ys:
        ax.axhline(y, c="0.9", lw=0.6, zorder=0)

    ## one set of dots per quantity, at the cases' heights
    for name in names:
        label, color = QUANTITIES[name]
        xs = [changes[tag][stat, period, name] for tag in CASES]
        ax.plot(xs, ys, "o", c=color, ms=4.5, label=label)

    ## the first case on top, and the quantity's name and unit below
    ax.set_ylim(len(CASES) - 0.5, -0.5)
    ax.set_xlabel(STATS[stat], fontsize=7, labelpad=1)

    ## small tick labels, and room for the outermost dots
    ax.tick_params(labelsize=6.5)
    ax.margins(x=0.12)

    ## the legend between the title and the panel
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.96),
        ncols=len(names),
        fontsize=6.5,
        frameon=False,
        handletextpad=0,
        columnspacing=0.8,
        borderpad=0.2,
    )

    return None


def plot_claims(changes):
    """
    The figure: one row per group of claims, one panel per claim.

    Args:
        - changes (dict of dict): case -> output of get_case_changes

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## as many columns as the longest row has claims
    n_cols = max(len(panels) for panels in CLAIMS.values())
    fig, axs = plt.subplots(
        len(CLAIMS), n_cols, figsize=(8, 7.6), sharey=True, layout="constrained"
    )

    ## loop over the groups
    for i, (group, panels) in enumerate(CLAIMS.items()):

        ## the group's claims, left to right
        for j, (title, stat, period, names) in enumerate(panels):
            plot_claim(axs[i, j], changes, stat, period, names)

            ## title above the legend (pad in points)
            axs[i, j].set_title(title, fontsize=7.5, pad=14)

        ## no axes where this group has no more claims
        for j in range(len(panels), n_cols):
            axs[i, j].axis("off")

        ## the cases' names, and the group's
        axs[i, 0].set_yticks(np.arange(len(CASES)), list(CASES.values()), fontsize=7)
        axs[i, 0].set_ylabel(group, fontsize=8.5, fontweight="bold")

    return fig


def write_table(changes, path):
    """
    Write every dot's value to a text file, and print them.

    Args:
        - changes (dict of dict): case -> output of get_case_changes
        - path (str): output file

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        "Changes over the early (1870-2010) or late (2010-2080) period, by RO case.",
        "total: variance of DJF T about the window's median (K^2); skew: skewness;",
        "warm_minus_cold: warm minus cold contributions to the variance (K^2);",
        "alpha1: alpha*_1, Jun-Dec mean (yr^-1). ctrl, cesm2: their own change;",
        "other names: effect of that part (control - experiment), or part of alpha*_1.",
    ]

    ## one block per group of claims, with the cases as columns
    for group, panels in CLAIMS.items():
        lines.append("")
        lines.append(f"{group:36s}" + "".join(f"{tag:>11s}" for tag in CASES))

        ## one row per quantity of each claim
        for _, stat, period, names in panels:
            for name in names:
                row = f"{stat:16s}{period:6s}{name:14s}"
                for tag in CASES:
                    row = row + f"{changes[tag][stat, period, name]:11.3f}"
                lines.append(row)

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## every case's changes (running the cases if needed)
    changes = dict()
    for tag in CASES:
        changes[tag] = get_case_changes(tag)

    ## the figure, with the figures that don't depend on the outline's case
    ro_tools.plot.set_plot_style()
    fig = plot_claims(changes)
    src.plot.save_fig(fig, "compare-cases", subdir="outline/shared", png=True)

    ## its numbers
    write_table(changes, f"{os.environ['SAVE_FP']}/outline/shared/compare-cases.txt")
