"""
Overview of the RO's change in ENSO over time and what drives it (#14): the
control's change since 1870 in the variance and skewness of DJF Niño 3 T, and
the effects of removing the change since 1870 in R, R_o, α (net heat flux) and
α's shortwave part, in the ac1 case (centered differences, lag 2, one seasonal
harmonic, α with H = 50 m). The experiments are those of simulate_case.py; no
new simulations.

Effect = control minus experiment, mean over the simulated copies that
diverged in neither run (src.ro.get_effects), so an effect is the part of the
control's change that the removed change causes. Variance is the warm plus
cold contribution to the variance of DJF T (K^2).

Outputs, in SAVE_FP/ro_sensitivity/: overview_effects.png/pdf and
overview_effects.txt (the same numbers in 2010 and 2080).

Usage (from scripts/cesm2, with SAVE_FP set):
    python ro_sensitivity/overview.py
"""

import os

import matplotlib.pyplot as plt
import ro_tools.plot
import xarray as xr

import src.plot
import src.ro

## the case (the default, alpha on T alone; ac1 until Dec 11, 2026) and its
## folder of fits and simulations
CASE = "ac1_alphaTc"
CASE_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity/{CASE}"

## the experiments shown: name in simulate_case.py -> (label, color)
EXPERIMENTS = {
    "R": ("R", "0.4"),
    "Ro": (r"R$_o$", "tab:blue"),
    "alpha_nhf": (r"$\alpha$ (net flux)", "tab:red"),
    "alpha_fsns": (r"$\alpha$ (shortwave)", "tab:orange"),
}

## the statistics shown: name in src.ro.EFFECT_STATS -> axis label
SHOW_STATS = dict(total="DJF variance (K$^2$)", skew="DJF skewness")

## the windows listed in the table
TABLE_YEARS = [2010, 2080]


def get_overview_effects():
    """
    The control's change since 1870 and the experiments' effects over time.

    Returns:
        - effects (dict of xr.Dataset): "ctrl" and each of EXPERIMENTS,
          src.ro.EFFECT_STATS over time, dims (year,)
    """

    ## T's scale (K) and the control's simulations
    T_scale = xr.open_dataset(f"{CASE_DIR}/data.nc").attrs["T_scale"]
    sims_ctrl = xr.open_dataset(f"{CASE_DIR}/sims_ctrl.nc")

    ## effects, control minus experiment, and the control's change since 1870
    effects = src.ro.get_effects(CASE_DIR, sims_ctrl, T_scale, list(EXPERIMENTS))

    return effects


def plot_overview(effects):
    """
    Lines over time, one panel each: the control's change since 1870 (first
    column) and each experiment's effect (other columns); one row per
    statistic (SHOW_STATS), with a shared y axis within each row.

    Args:
        - effects (dict of xr.Dataset): from get_overview_effects

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## the panels' columns: name in effects -> (title, color), control first
    columns = {"ctrl": ("control\n(change since 1870)", "k")}
    columns.update(EXPERIMENTS)

    ## rows: statistics; columns: control and experiments; y shared in a row
    n_row = len(SHOW_STATS)
    n_col = len(columns)
    fig, axs = plt.subplots(
        n_row, n_col, figsize=(2.6 * n_col, 2.4 * n_row), sharex=True, sharey="row"
    )

    ## loop over rows (statistics) and columns (control and experiments)
    for i, stat in enumerate(SHOW_STATS):
        for j, (name, (title, color)) in enumerate(columns.items()):
            ax = axs[i, j]

            ## the control's change or the experiment's effect over time
            values = effects[name][stat]
            ax.plot(values["year"], values, c=color, lw=2)

            ## zero line, and the 2010 split between the two periods
            ax.axhline(0, c="k", lw=0.5)
            ax.axvline(2010, c="k", lw=0.5, ls=":")

            ## column titles on the top row
            if i == 0:
                ax.set_title(title, fontsize=11)
            else:
                pass

    ## row labels on the first column, year ticks on the bottom row
    for i, stat in enumerate(SHOW_STATS):
        axs[i, 0].set_ylabel(SHOW_STATS[stat])
    axs[-1, 0].set_xticks([1870, 1940, 2010, 2080])

    ## title and layout
    fig.suptitle(f"Effect of removing the change since 1870 ({CASE})", fontsize=12)
    fig.tight_layout()

    return fig


def write_table(effects, path):
    """
    Write the control's change and the effects in TABLE_YEARS to a text file.

    Args:
        - effects (dict of xr.Dataset): from get_overview_effects
        - path (str): output file

    Returns:
        - None
    """

    ## header
    lines = [f"change since 1870 (ctrl) and effects of removing it ({CASE})"]
    lines.append("experiment   stat   " + "  ".join(f"{y:>7d}" for y in TABLE_YEARS))

    ## one line per experiment and statistic
    for name in ["ctrl"] + list(EXPERIMENTS):
        for stat in SHOW_STATS:
            values = []
            for year in TABLE_YEARS:
                values.append(f"{float(effects[name][stat].sel(year=year)):7.3f}")
            lines.append(f"{name:12s} {stat:5s}  " + "  ".join(values))

    ## write, and echo
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text)

    return None


if __name__ == "__main__":

    ## the analyses' plot style
    ro_tools.plot.set_plot_style()

    ## effects, table and figure
    effects = get_overview_effects()
    out_dir = f"{os.environ['SAVE_FP']}/ro_sensitivity"
    write_table(effects, f"{out_dir}/overview_effects.txt")
    fig = plot_overview(effects)
    src.plot.save_fig(fig, "overview_effects", subdir="ro_sensitivity", png=True)
