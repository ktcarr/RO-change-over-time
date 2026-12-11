"""
Outline figure: in which calendar months the changes in R, R_o and alpha change
the RO's DJF variance, for one RO case (#21).

Left pair of panels: 1870 -> 2010; right pair: 2010 -> 2080. In each pair:
    - curves: the effect on the variance of DJF Niño 3 T (mean square about the
      window's median, K^2) at the end of the period, of the change since its
      start in one running 3-month window, at the window's middle month. The
      windows overlap (each month is in three), so the curves don't add up to
      the bars
    - bars: the effect of the change in all calendar months
Each period has its own y axis: the effects after 2010 are ~4 times larger.
Effect: control minus an experiment without that change. R is the SST growth
rate, alpha the net heat flux feedback and R_o = R + alpha the ocean part, so
removing alpha's and R_o's changes gives about the effect of R's.
See src.ro_cases.get_season_effects.

With one seasonal harmonic, removing a change in 3 months gives a stepwise
seasonal cycle that the fit never produced.

Outputs, in SAVE_FP/outline/<case>/: ro-seasonal.pdf/png, and ro-seasonal.txt
(the numbers, with standard errors over the simulated copies).

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); simulates
the case's experiments first if they aren't saved (~4 minutes for the case, then
~10 minutes):
    python outline_figs/ro-seasonal.py [--case ac1_alphaTc]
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

## the statistic shown (src.ro.EFFECT_STATS): variance of DJF T
STAT = "total"

## the parts: name -> (label, color); C0 and C3 are the blue and the vermillion of
## seaborn's colorblind palette (set by ro_tools.plot.set_plot_style)
PARTS = dict(
    R=("$R$", "k"),
    Ro=("$R_o$", "C0"),
    alpha=(r"$\alpha$", "C3"),
)

## the periods (src.ro.PERIODS), left to right
PERIODS = ["early", "late"]


def get_running_sets():
    """
    The running 3-month windows, ordered by their middle month (DJF first).

    Returns:
        - names (list of str): the windows' names in src.ro_cases.MONTH_SETS;
          the k-th (from 0) is centered on calendar month k + 1
    """

    ## the middle month of each 3-month set
    middle = dict()
    for name, months in src.ro_cases.MONTH_SETS.items():
        if len(months) == 3:
            middle[name] = months[1]
        else:
            pass

    ## sorted by it: January (DJF) to December (NDJ)
    names = sorted(middle, key=middle.get)

    return names


def plot_season_effects(effects):
    """
    The figure: for each period, the curves and the bars, on the same y axis
    (a different one for each period).

    Args:
        - effects (dict of xr.Dataset): period -> effects from
          src.ro_cases.get_season_effects

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## curves and narrow bars for each period, at a size that needs no shrinking
    ## on the page, so the text prints at the sizes below
    fig, axs = plt.subplots(
        1,
        4,
        figsize=(5.5, 2.4),
        layout="constrained",
        gridspec_kw=dict(width_ratios=[2.6, 1, 2.6, 1]),
    )

    ## calendar months on x
    month = np.arange(1, 13)

    ## loop over periods: curves in one panel, bars in the next
    for p, period in enumerate(PERIODS):
        ax = axs[2 * p]
        ax_bar = axs[2 * p + 1]

        ## the bars use the curves' y axis, so they need no tick labels
        ax_bar.sharey(ax)
        ax_bar.tick_params(labelleft=False)

        ## loop over parts
        for k, (part_name, (label, color)) in enumerate(PARTS.items()):
            x = effects[period][STAT].sel(part=part_name)

            ## by 3-month window, and for all months
            curve = x.sel(month_set=get_running_sets())
            ax.plot(month, curve, c=color, marker="o", ms=2.5, lw=1.5, label=label)
            ax_bar.bar(k, float(x.sel(month_set="all")), color=color, width=0.8)

        ## every third month by name (all 12 don't fit), and the parts' names
        ## under the bars
        ax.set_xticks(month[::3])
        ax.set_xticklabels([calendar.month_abbr[m] for m in month[::3]])

        ## the bars are in the order of PARTS
        ax_bar.set_xticks(range(len(PARTS)))
        ax_bar.set_xticklabels([label for label, _ in PARTS.values()])

        ## titles: the period, and what the bars are
        ref_year = src.ro.PERIODS[period]["ref_year"]
        end_year = src.ro.PERIODS[period]["end_year"]
        ax.set_title(f"{ref_year} to {end_year}", fontsize=10)

        ## the bars' title, and what the curves' x axis is
        ax_bar.set_title("All\nmonths", fontsize=10)
        ax.set_xlabel("Middle of 3-month window", fontsize=9)

    ## no effect, and small tick labels
    for ax in axs:
        ax.axhline(0, c="k", lw=0.5)
        ax.tick_params(labelsize=9)

    ## y label, and one legend
    axs[0].set_ylabel("Effect on DJF variance (K$^2$)", fontsize=10)
    axs[0].legend(fontsize=9, frameon=False, handlelength=1.2)

    return fig


def write_table(effects, ses, tag, path):
    """
    Write the effects and their standard errors to a text file, and print them.

    Args:
        - effects, ses (dict of xr.Dataset): period -> effects and standard
          errors from src.ro_cases.get_season_effects
        - tag (str): the case
        - path (str): output file

    Returns:
        - None
    """

    ## header: what the numbers are
    lines = [
        f"RO case {tag}: effect on the variance of DJF T (K^2, about the window's "
        "median) at the end of each period, of the change since its start in some "
        "calendar months (control - experiment; mean ± standard error over copies)."
    ]

    ## one block per period
    for period in PERIODS:
        years = src.ro.PERIODS[period]
        lines.append("")
        lines.append(
            f"{years['ref_year']}-{years['end_year']}"
            + "".join(f"{name:>16s}" for name in PARTS)
        )

        ## one row per month set
        for set_name in src.ro_cases.MONTH_SETS:
            row = f"{set_name:9s}"

            ## each part's effect
            for part_name in PARTS:
                entry = dict(part=part_name, month_set=set_name)
                value = float(effects[period][STAT].sel(entry))
                error = float(ses[period][STAT].sel(entry))

                ## added to the row
                row = row + f"{value:>9.3f} ±{error:.3f}"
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

    ## effects for each period (simulating the experiments if needed)
    effects = dict()
    ses = dict()
    for period in PERIODS:
        effects[period], ses[period] = src.ro_cases.get_season_effects(tag, period)

    ## the figure, and its numbers
    ro_tools.plot.set_plot_style()
    fig = plot_season_effects(effects)
    subdir = f"outline/{tag}"

    ## as PDF (for the outline) and PNG
    src.plot.save_fig(fig, "ro-seasonal", subdir=subdir, png=True)

    ## the table, next to it
    out_dir = f"{os.environ['SAVE_FP']}/{subdir}"
    write_table(effects, ses, tag, f"{out_dir}/ro-seasonal.txt")
