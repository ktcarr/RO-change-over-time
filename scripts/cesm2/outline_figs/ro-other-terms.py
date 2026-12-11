"""
Outline supporting figure: how much the RO's terms other than the SST growth
rate R contribute to its change in ENSO since 1870, for one RO case (#21).

Panels: variance (mean square about each window's median, K^2) and skewness of
DJF Niño 3 T, against the 40-year windows' middle year. Lines:
    - RO control: its change since 1870, with every parameter changing
    - R: effect of the SST growth rate's change since 1870, for comparison
    - F_1 (h in the T equation), F_2 (T in the h equation), eps (damping of h)
      and the noise (its amplitude and covariance, in both equations): effect of
      each term's change since 1870, i.e. control minus an experiment without it
    - sum without R: F_1 + (F_2 and eps together) + noise, the "Other terms" line of
      ro-experiments.py. Not exactly the sum of the lines here, because F_2 and
      eps interact (ac1: by up to 0.002 K^2 before 2030, 0.07 K^2 in 2080)
See src.ro_cases.get_other_term_effects.

Outputs, in SAVE_FP/outline/<case>/: ro-other-terms.pdf/png, and
ro-other-terms.txt (all lines in 2010 and 2080).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); simulates
the F_2 and eps experiments first if they aren't saved (~1 minute), and the case
itself if needed (~4 minutes):
    python outline_figs/ro-other-terms.py [--case ac1_alphaTc]
"""

import argparse
import os

import matplotlib.pyplot as plt
import ro_tools.plot

import src.plot
import src.ro_cases

## the panels: name in src.ro.EFFECT_STATS -> title
PANELS = dict(total="DJF variance (K$^2$)", skew="DJF skewness")

## the lines: name in get_other_term_effects -> (label, matplotlib line style).
## C0-C9 are the colors of seaborn's colorblind palette (set by
## ro_tools.plot.set_plot_style); R as in ro-experiments.py
LINES = dict(
    ctrl=("RO control", dict(c="k", lw=2)),
    R=("$R$", dict(c="C4", lw=2)),
    noise=("Noise", dict(c="C0", lw=1.5)),
    F1=("$F_1$", dict(c="C1", lw=1.5)),
    F2=("$F_2$", dict(c="C2", lw=1.5)),
    eps=(r"$\varepsilon$", dict(c="C9", lw=1.5)),
    other_terms=("Sum without $R$", dict(c="0.4", lw=1.2, ls="--")),
)

## the rows of the table (F2_eps: the two together), and its windows
TABLE_NAMES = ["ctrl", "R", "other_terms", "noise", "F1", "F2", "eps", "F2_eps"]
TABLE_YEARS = [2010, 2080]


def plot_other_terms(effects):
    """
    The figure: one panel per statistic, all lines in each.

    Args:
        - effects (dict of xr.Dataset): from src.ro_cases.get_other_term_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## at a size that needs no shrinking on the page, as ro-seasonal.py
    fig, axs = plt.subplots(
        1, len(PANELS), figsize=(5.5, 2.5), sharex=True, layout="constrained"
    )

    ## loop over panels and lines
    for ax, (stat, title) in zip(axs, PANELS.items()):
        for name, (label, style) in LINES.items():
            x = effects[name][stat]
            ax.plot(x["year"], x, label=label, **style)

        ## no change, and the year that splits the two periods
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(2010, c="k", lw=0.5, ls=":")

        ## title, ticks
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=9)
        ax.set_xticks([1870, 1940, 2010, 2080])

    ## what the values are, and one legend beside the panels
    axs[0].set_ylabel("Change since 1870", fontsize=10)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside right center",
        fontsize=9,
        frameon=False,
        handlelength=1.2,
    )

    return fig


def write_table(effects, tag, path):
    """
    Write the terms' effects in TABLE_YEARS to a text file, and print them.

    Args:
        - effects (dict of xr.Dataset): from src.ro_cases.get_other_term_effects
        - tag (str): the case
        - path (str): output file

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"RO case {tag}: the control's change since 1870 (ctrl), and effects of "
        "removing each term's change (control - experiment).",
        "total: variance of DJF T about the window's median (K^2); skew: skewness.",
        "other_terms = noise + F1 + F2_eps (F2_eps: F2 and eps removed together).",
        f"{'':14s}{'':7s}" + "".join(f"{year:>8d}" for year in TABLE_YEARS),
    ]

    ## one row per term and statistic
    for name in TABLE_NAMES:
        for stat in PANELS:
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

    ## effects (running what's missing), then the figure
    effects = src.ro_cases.get_other_term_effects(tag)
    ro_tools.plot.set_plot_style()
    fig = plot_other_terms(effects)

    ## save it with its numbers
    subdir = f"outline/{tag}"
    src.plot.save_fig(fig, "ro-other-terms", subdir=subdir, png=True)
    out_dir = f"{os.environ['SAVE_FP']}/{subdir}"
    write_table(effects, tag, f"{out_dir}/ro-other-terms.txt")
