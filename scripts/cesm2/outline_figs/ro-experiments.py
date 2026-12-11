"""
Outline figure: what drives the RO's change in ENSO since 1870, for one RO case
(#21).

Rows: variance (mean square about each window's median, K^2) and skewness of
DJF Niño 3 T, as changes since 1870, against the 40-year windows' middle year.
Columns, each splitting one line of the column before:
    - control vs CESM2: the RO simulated with every parameter changing, and
      CESM2 (mean over members)
    - R vs other terms: effect of the SST growth rate R, and the summed effects
      of the other terms (F_1; F_2 and eps; the noise); control for reference
    - alpha vs R_o: effects of the net heat flux feedback alpha and of the ocean
      part R_o = R + alpha; R for reference
    - shortwave vs other fluxes: effect of alpha's shortwave part, and the
      summed effects of latent heat and longwave; alpha for reference
Effect: control minus an experiment without that part's change since 1870. The
thin dashed line is what the split leaves out (reference minus the two effects):
interactions; with alpha, also the part of F_1 that its experiment removes (if
alpha has an h term); with the fluxes, also sensible heat, which has no
experiment. See src.ro_cases.get_case_effects.

Outputs, in SAVE_FP/outline/<case>/: ro-experiments.pdf/png, and
ro-experiments.txt (all lines in 2010 and 2080).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); fits and
simulates the case first if it has no saved results (~4 minutes):
    python outline_figs/ro-experiments.py [--case ac1_alphaTc]
"""

import argparse
import os

import matplotlib.pyplot as plt
import ro_tools.plot

import src.plot
import src.ro_cases

## the rows: name in src.ro.EFFECT_STATS -> y-axis label
ROWS = dict(total="Variance change (K$^2$)", skew="Skewness change")

## the lines: name in get_case_effects -> (label, matplotlib line style); each
## keeps its color in every column. C0-C9 are the colors of seaborn's colorblind
## palette, which ro_tools.plot.set_plot_style sets; both "other" lines share one
LINES = dict(
    cesm2=("CESM2", dict(c="0.65", lw=4)),
    ctrl=("RO control", dict(c="k", lw=1.8)),
    R=("$R$", dict(c="C4", lw=1.8)),
    other_terms=("Other terms", dict(c="C9", lw=1.8)),
    alpha_nhf=(r"$\alpha$", dict(c="C3", lw=1.8)),
    Ro=("$R_o$", dict(c="C0", lw=1.8)),
    alpha_fsns=("Shortwave", dict(c="C2", lw=1.8)),
    other_fluxes=("Other fluxes", dict(c="C9", lw=1.8)),
)

## the leftovers of the splits, all drawn the same way
for _name in ["left_terms", "left_R", "left_alpha"]:
    LINES[_name] = ("Leftover", dict(c="0.3", lw=0.8, ls="--"))

## the columns: title -> lines, the reference first
COLUMNS = {
    "Control vs. CESM2": ["cesm2", "ctrl"],
    "$R$ vs. other terms": ["ctrl", "R", "other_terms", "left_terms"],
    r"$\alpha$ vs. $R_o$": ["R", "alpha_nhf", "Ro", "left_R"],
    "Shortwave vs. other fluxes": [
        "alpha_nhf",
        "alpha_fsns",
        "other_fluxes",
        "left_alpha",
    ],
}

## the windows in the table
TABLE_YEARS = [2010, 2080]


def plot_effects(effects):
    """
    The figure: rows ROWS, columns COLUMNS, one y axis per row.

    Args:
        - effects (dict of xr.Dataset): from src.ro_cases.get_case_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## at the paper's text width, so fonts keep their size
    fig, axs = plt.subplots(
        len(ROWS),
        len(COLUMNS),
        figsize=(7.5, 4.2),
        sharex=True,
        sharey="row",
        layout="constrained",
    )

    ## loop over columns and rows
    for j, (title, names) in enumerate(COLUMNS.items()):
        for i, stat in enumerate(ROWS):
            ax = axs[i, j]

            ## this split's lines
            for name in names:
                label, style = LINES[name]
                x = effects[name][stat]
                ax.plot(x["year"], x, label=label, **style)

            ## no change, and the year that splits the two periods
            ax.axhline(0, c="k", lw=0.5)
            ax.axvline(2010, c="k", lw=0.5, ls=":")
            ax.tick_params(labelsize=7)

        ## column title, and its own legend below the panels
        axs[0, j].set_title(title, fontsize=8.5)
        axs[-1, j].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=7,
            frameon=False,
            handlelength=1.5,
        )

    ## row labels, and the first, middle and last windows on x
    for i, label in enumerate(ROWS.values()):
        axs[i, 0].set_ylabel(label, fontsize=8.5)
    axs[-1, 0].set_xticks([1870, 1940, 2010, 2080])

    return fig


def write_table(effects, tag, path):
    """
    Write every line's values in TABLE_YEARS to a text file, and print them.

    Args:
        - effects (dict of xr.Dataset): from src.ro_cases.get_case_effects
        - tag (str): the case
        - path (str): output file

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"RO case {tag}: changes since 1870 (cesm2, ctrl) and effects of removing "
        "each part's change (control - experiment).",
        "total: variance of DJF T about the window's median (K^2); skew: skewness.",
        f"{'':14s}{'':7s}" + "".join(f"{year:>8d}" for year in TABLE_YEARS),
    ]

    ## one row per line of the figure and statistic
    for name in effects:
        for stat in ROWS:
            row = f"{name:14s}{stat:7s}"
            for year in TABLE_YEARS:
                row = row + f"{float(effects[name][stat].sel(year=year)):8.3f}"
            lines.append(row)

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

    ## effects (running the case if needed), then the figure
    effects = src.ro_cases.get_case_effects(tag)
    ro_tools.plot.set_plot_style()
    fig = plot_effects(effects)

    ## save it with its numbers
    subdir = f"outline/{tag}"
    src.plot.save_fig(fig, "ro-experiments", subdir=subdir, png=True)
    out_dir = f"{os.environ['SAVE_FP']}/{subdir}"
    write_table(effects, tag, f"{out_dir}/ro-experiments.txt")
