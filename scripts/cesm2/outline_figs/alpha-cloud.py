"""
Outline figures: which clouds set the shortwave cloud feedback alpha* over
Niño 3, and why low cloud's part changes, for one RO case (#21).

alpha* is the feedback of the shortwave cloud effect (all-sky minus clear-sky
surface shortwave): alpha*(T) = alpha*_1 + alpha*_2 T + alpha*_3 T^2, positive
where the flux damps T. Fitted as the case's alpha is, in 40-year windows, and
split into low, mid and high cloud (src.ro_cases.get_cloud_alpha).

alpha-cloud (paper figure): alpha*_1, the linear coefficient, in three panels
    - by calendar month in 1870
    - the change since 1870 over time, June-December mean (when low cloud
      amplifies T and the DJF events grow)
    - low cloud's change (June-December), and the part from k alone (sunlight
      blocked per % of cloud) and from beta alone (the clouds' response to T)
alpha-cloud-all (supporting figure): the same for alpha*_1 and alpha*_2 (positive:
warm anomalies damped more than cold ones), with a column for the change from
1870 to 2010 by calendar month.
Lines: alpha* and its low and mid cloud parts. alpha-cloud-all also has the small
rest: High* (high cloud minus its regression on mid cloud) and the residual (thin
gray), which make the parts add up to alpha*, and in low cloud's panels the
leftover (thin gray), k and beta changing together.

Outputs, in SAVE_FP/outline/<case>/: alpha-cloud and alpha-cloud-all (pdf/png),
and alpha-cloud.txt (June-December and annual means in 1870, and their changes).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 1
minute, plus ~4 to run the case if it isn't saved:
    python outline_figs/alpha-cloud.py [--case ac1_alphaTc]
"""

import argparse
import calendar
import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot

import src.plot
import src.ro
import src.ro_cases

## the rows: coefficient -> y label
PARAMS = dict(
    T1=r"$\alpha^*_1$ (yr$^{-1}$)",
    T2=r"$\alpha^*_2$ (K$^{-1}$ yr$^{-1}$)",
)

## leftovers: the residual of the cloud split, and of the k / beta split
THIN = dict(c="0.6", lw=1)

## alpha* and its parts: name in get_cloud_alpha -> (label, matplotlib line
## style). C0-C9 are the colors of seaborn's colorblind palette (set by
## ro_tools.plot.set_plot_style)
PARTS = dict(
    total=(r"$\alpha^*$", dict(c="k", lw=2)),
    cldlow=("Low", dict(c="C0", lw=1.5)),
    cldmed=("Mid", dict(c="C1", lw=1.5)),
    cldhgh=("High*", dict(c="C2", lw=1.5)),
    resid=("Residual", THIN),
)

## low cloud's change and its split
LOW_PARTS = dict(
    cldlow=("Low", dict(c="C0", lw=2)),
    low_k=("$k$", dict(c="C3", lw=1.5)),
    low_beta=(r"$\beta$", dict(c="C4", lw=1.5)),
    low_left=("Leftover", THIN),
)

## the lines of the paper figure: High*, the residual and the leftover are small,
## and only in the supporting figure (and the table)
PAPER_PARTS = {name: PARTS[name] for name in ["total", "cldlow", "cldmed"]}
PAPER_LOW_PARTS = {name: LOW_PARTS[name] for name in ["cldlow", "low_k", "low_beta"]}

## the windows of the second column's change, and the table's
REF_YEAR = src.ro_cases.REF_YEAR
MID_YEAR = 2010
END_YEAR = 2080

## the season of the changes over time (the table also has the annual mean)
SEASONS = {"Jun-Dec": list(range(6, 13)), "Annual": list(range(1, 13))}
SEASON = "Jun-Dec"


def get_changes(alpha):
    """
    Changes since REF_YEAR, with the leftover of low cloud's split.

    Args:
        - alpha (xr.Dataset): from src.ro_cases.get_cloud_alpha

    Returns:
        - change (xr.Dataset): the same variables minus their REF_YEAR values,
          and "low_left": low cloud's change minus those of k and beta alone
    """

    ## change since the reference window
    change = alpha - alpha.sel(year=REF_YEAR)

    ## both changing together
    change["low_left"] = change["cldlow"] - change["low_k"] - change["low_beta"]

    return change


def plot_lines(ax, x, lines, param):
    """
    Several quantities on one axis, against calendar month or year.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - x (xr.Dataset): dims ("cycle", "param") or ("year", "param")
        - lines (dict): name in x -> (label, line style)
        - param (str): the coefficient, "T1" or "T2"

    Returns:
        - None
    """

    ## the x axis: calendar months 1-12, or the windows' middle years
    if "year" in x.dims:
        xs = x["year"].values
    else:
        xs = np.arange(1, 13)

    ## one line per quantity, and zero
    for name, (label, style) in lines.items():
        ax.plot(xs, x[name].sel(param=param), label=label, **style)
    ax.axhline(0, c="k", lw=0.5)

    return None


def set_month_ticks(ax):
    """
    Label every third calendar month by name (all 12 don't fit).

    Args:
        - ax (matplotlib.axes.Axes): axis with calendar months 1-12 on x

    Returns:
        - None
    """

    ## January, April, July, October
    months = [1, 4, 7, 10]
    ax.set_xticks(months)
    ax.set_xticklabels([calendar.month_abbr[m] for m in months])

    return None


def set_year_ticks(ax):
    """
    Label two years (more don't fit), and mark the one that splits the periods.

    Args:
        - ax (matplotlib.axes.Axes): axis with the windows' middle years on x

    Returns:
        - None
    """

    ## ticks, and a dotted line at 2010
    ax.set_xticks([1900, 2000])
    ax.axvline(MID_YEAR, c="k", lw=0.5, ls=":")

    return None


def plot_paper_figure(alpha):
    """
    The paper figure: alpha*_1 only, three panels (see the top of this file).

    Args:
        - alpha (xr.Dataset): from src.ro_cases.get_cloud_alpha

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## changes since 1870, averaged over the season
    change_season = src.ro.get_month_mean(get_changes(alpha), SEASONS[SEASON])

    ## at a size that needs no shrinking on the page
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.25), layout="constrained")

    ## the seasonal cycle, the changes, and low cloud's change split
    plot_lines(axs[0], alpha.sel(year=REF_YEAR), PAPER_PARTS, "T1")
    plot_lines(axs[1], change_season, PAPER_PARTS, "T1")
    plot_lines(axs[2], change_season, PAPER_LOW_PARTS, "T1")

    ## the two change panels are compared: same y axis
    axs[2].sharey(axs[1])
    axs[2].tick_params(labelleft=False)

    ## x axes
    set_month_ticks(axs[0])
    set_year_ticks(axs[1])
    set_year_ticks(axs[2])

    ## titles and tick sizes
    titles = [f"{REF_YEAR}", f"Change, {SEASON}", f"Low cloud, {SEASON}"]
    for ax, title in zip(axs, titles):
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=9)

    ## the first panel is the value, the others are changes
    axs[0].set_ylabel(PARAMS["T1"], fontsize=10)
    axs[1].set_ylabel(r"$\Delta$" + PARAMS["T1"], fontsize=10)

    ## one legend: the clouds, then k and beta (low cloud is already there)
    handles = axs[0].get_lines()[: len(PAPER_PARTS)] + axs[2].get_lines()[1:3]
    fig.legend(
        handles=handles,
        loc="outside right center",
        fontsize=9,
        frameon=False,
        handlelength=1.2,
    )

    return fig


def plot_full_figure(alpha):
    """
    The supporting figure: a row per coefficient, four columns (see the top of
    this file).

    Args:
        - alpha (xr.Dataset): from src.ro_cases.get_cloud_alpha

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## changes since 1870, by month, and averaged over the season
    change = get_changes(alpha)
    change_season = src.ro.get_month_mean(change, SEASONS[SEASON])

    ## what each column shows: (title, data, lines)
    columns = [
        (f"{REF_YEAR}", alpha.sel(year=REF_YEAR), PARTS),
        (f"{REF_YEAR} to {MID_YEAR}", change.sel(year=MID_YEAR), PARTS),
        (f"Since {REF_YEAR},\n{SEASON}", change_season, PARTS),
        (f"Low cloud,\n{SEASON}", change_season, LOW_PARTS),
    ]

    ## one y axis per panel, except the last two columns, which are compared
    fig, axs = plt.subplots(2, 4, figsize=(7.5, 4), sharex="col", layout="constrained")
    for i, (param, label) in enumerate(PARAMS.items()):
        axs[i, 3].sharey(axs[i, 2])
        axs[i, 3].tick_params(labelleft=False)

        ## the panels of this row
        for j, (title, x, lines) in enumerate(columns):
            plot_lines(axs[i, j], x, lines, param)
            axs[i, j].tick_params(labelsize=9)

        ## the first column is the value, the others are changes
        axs[i, 0].set_ylabel(label, fontsize=10)
        axs[i, 1].set_ylabel(r"$\Delta$" + label, fontsize=10)

    ## column titles
    for ax, (title, _, _) in zip(axs[0], columns):
        ax.set_title(title, fontsize=10)

    ## x axes: months, then years
    for ax in axs[:, :2].flat:
        set_month_ticks(ax)
    for ax in axs[:, 2:].flat:
        set_year_ticks(ax)

    ## legends on the right: the clouds (top), low cloud's split (bottom)
    for i, (j, title) in enumerate([(0, "All clouds"), (3, "Low cloud")]):
        axs[i, 3].legend(
            handles=axs[0, j].get_lines()[: len(columns[j][2])],
            title=title,
            loc="upper left",
            bbox_to_anchor=(1, 1),
            fontsize=9,
            title_fontsize=9,
            frameon=False,
            handlelength=1.2,
        )

    return fig


def write_table(alpha, tag, path):
    """
    Write alpha* and its parts in REF_YEAR and their changes to a text file, and
    print them.

    Args:
        - alpha (xr.Dataset): from src.ro_cases.get_cloud_alpha
        - tag (str): the case
        - path (str): output file

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"RO case {tag}: feedback alpha* of the shortwave cloud effect over Nino 3 "
        "(positive damps T),",
        "as alpha*_1 (T1, yr^-1) and alpha*_2 (T2, K^-1 yr^-1), means over the "
        "season's months.",
        "total = cldlow + cldmed + cldhgh (High*) + resid. low_k, low_beta: low "
        "cloud's change",
        "from k alone and from beta alone; low_left: the rest of it.",
    ]

    ## values in REF_YEAR and changes since
    change = get_changes(alpha)
    for season, months in SEASONS.items():
        value = src.ro.get_month_mean(alpha, months).sel(year=REF_YEAR)
        dx = src.ro.get_month_mean(change, months)

        ## this season's header
        lines.append("")
        lines.append(
            f"{season:14s}{'':4s}{REF_YEAR:>10d}"
            f"{f'{REF_YEAR}-{MID_YEAR}':>12s}{f'{MID_YEAR}-{END_YEAR}':>12s}"
        )

        ## one row per quantity and coefficient
        for name in list(PARTS) + ["low_k", "low_beta", "low_left"]:
            for param in PARAMS:

                ## the REF_YEAR value, only for alpha* and its parts
                if name in PARTS:
                    first = f"{float(value[name].sel(param=param)):10.3f}"
                else:
                    first = f"{'':10s}"

                ## the changes in the two periods (both splits use 1870 as
                ## their reference; the second is a difference of the two)
                to_mid = float(dx[name].sel(param=param, year=MID_YEAR))
                to_end = float(dx[name].sel(param=param, year=END_YEAR)) - to_mid
                lines.append(f"{name:14s}{param:4s}{first}{to_mid:12.3f}{to_end:12.3f}")

    ## write, and echo
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## the case, from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", default="ac1_alphaTc", choices=list(src.ro_cases.CASES)
    )
    tag = parser.parse_args().case

    ## the fits (running the case if needed), in kelvin units
    alpha = src.ro_cases.get_cloud_alpha(tag)
    ro_tools.plot.set_plot_style()
    subdir = f"outline/{tag}"

    ## the paper figure, and the full one
    src.plot.save_fig(plot_paper_figure(alpha), "alpha-cloud", subdir=subdir, png=True)
    src.plot.save_fig(
        plot_full_figure(alpha), "alpha-cloud-all", subdir=subdir, png=True
    )

    ## their numbers
    out_dir = f"{os.environ['SAVE_FP']}/{subdir}"
    write_table(alpha, tag, f"{out_dir}/alpha-cloud.txt")
