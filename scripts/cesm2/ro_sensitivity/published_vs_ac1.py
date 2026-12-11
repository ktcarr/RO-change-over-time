"""
Which setting explains the published settings' different split of the late
skewness drop (#12)? In ac1 and most other cases R_o lowers the skewness of DJF
T from 2010 to 2080 by about as much as alpha; with the published settings R_o's
effect is about zero.

The settings are changed one at a time, from both ends: the published settings
with one of ac1's, and ac1 with one of the published ones (src.ro_cases.CASES,
"pub_*" and "ac1_*"). If one setting explains the difference, it moves R_o's
effect in both directions.

Effects are control minus experiment (src.ro_cases.get_case_effects); the late
effect is the effect in 2080 minus that in 2010. "Interaction" is R - R_o -
alpha: what the split doesn't attribute.

Outputs, in SAVE_FP/ro_sensitivity/: published_vs_ac1.png and
published_vs_ac1.txt.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set); about 10
minutes, plus ~4 for each case that isn't saved:
    python ro_sensitivity/published_vs_ac1.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import ro_tools.plot

import src.ro_cases

## the two ladders: title -> cases, each tag -> what is changed
LADDERS = {
    "Published settings, with one of ac1's": dict(
        published="published",
        pub_const="+ constant",
        pub_mean="+ mean removed",
        pub_lag2="+ lag 2",
        pub_ac1="+ 1 harmonic",
        pub_hconst=r"+ one $\hat{h}$ regression",
        pub_fitnoise="+ corrected noise",
        pub_alphaxro=r"+ ac1's $\alpha$ fit",
        pub_center="+ mean removed, constant",
        pub_fit=r"+ lag 2, 1 harmonic, $\alpha$ fit",
    ),
    "ac1, with one of the published settings": dict(
        ac1="ac1",
        ac1_noconst="no constant",
        ac1_median="median removed",
        ac1_lag1="lag 1",
        ac3="3 harmonics",
        ac1_hmonth=r"$\hat{h}$ by month",
        ac1_resnoise=r"noise: residuals $\times$ 1.45",
        ac1_alphamonth=r"$\alpha$ by month, on $T$",
    ),
}

## the parts: name in get_case_effects -> (label, color), as in compare-cases.py
PARTS = dict(
    R=("$R$", "C4"),
    alpha_nhf=(r"$\alpha$", "C3"),
    Ro=("$R_o$", "C0"),
    left_R=("Interaction", "0.6"),
)


def get_late_change(tag):
    """
    Each part's effect on the skewness of DJF T in 2080 minus that in 2010.

    Args:
        - tag (str): the case (a key of src.ro_cases.CASES)

    Returns:
        - changes (dict of float): the keys of PARTS, and "ctrl" (the control's
          own change)
    """

    ## all effects since 1870, dims (year,)
    effects = src.ro_cases.get_case_effects(tag)

    ## last window minus 2010
    changes = dict()
    for name in ["ctrl"] + list(PARTS):
        skew = effects[name]["skew"]
        changes[name] = float(skew.sel(year=2080) - skew.sel(year=2010))

    return changes


def plot_ladders(changes):
    """
    Dots like compare-cases.py: one panel per ladder, one line per case.

    Args:
        - changes (dict of dict): case -> output of get_late_change

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one panel per ladder, with the same x axis
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharex=True, layout="constrained")
    for ax, (title, cases) in zip(axs, LADDERS.items()):
        ys = np.arange(len(cases))
        ax.axvline(0, c="k", lw=0.8)

        ## a faint line for each case
        for y in ys:
            ax.axhline(y, c="0.9", lw=0.6, zorder=0)

        ## one set of dots per part
        for part, (label, color) in PARTS.items():
            xs = [changes[tag][part] for tag in cases]
            ax.plot(xs, ys, "o", c=color, ms=4.5, label=label)

        ## the starting case on top
        ax.set_ylim(len(cases) - 0.5, -0.5)
        ax.set_yticks(ys, list(cases.values()), fontsize=7)
        ax.tick_params(axis="x", labelsize=7)

        ## title and unit
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Effect on skewness, 2010 to 2080", fontsize=7)

    ## the parts, once, outside the panels
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=4, fontsize=7, frameon=False
    )

    return fig


def write_table(changes, path):
    """
    Write every dot's value, and print them.

    Args:
        - changes (dict of dict): case -> output of get_late_change
        - path (str): output file

    Returns:
        - None
    """

    ## header
    names = ["ctrl"] + list(PARTS)
    lines = [
        "Effects (control - experiment) on the skewness of DJF T, 2080 minus 2010.",
        "ctrl: the control's own change; left_R: R - Ro - alpha_nhf.",
        "",
        f"{'case':18s}" + "".join(f"{name:>11s}" for name in names),
    ]

    ## one line per case, with a gap between the ladders
    for cases in LADDERS.values():
        for tag in cases:
            values = "".join(f"{changes[tag][name]:+11.3f}" for name in names)
            lines.append(f"{tag:18s}{values}")
        lines.append("")

    ## to the file and the screen
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text)
    print(text)

    return None


if __name__ == "__main__":

    ## every case of both ladders
    changes = dict()
    for cases in LADDERS.values():
        for tag in cases:
            changes[tag] = get_late_change(tag)

    ## table and figure
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    write_table(changes, f"{out_dir}/published_vs_ac1.txt")
    ro_tools.plot.set_plot_style()
    fig = plot_ladders(changes)
    fig.savefig(f"{out_dir}/published_vs_ac1.png", dpi=200)
