"""
Effective depth of Niño 3's temperature anomalies, against CESM2's mixed-layer
depth, in each 40-year window (#15).

The RO's T is Niño 3 SST, and α turns the net heat flux into a warming rate
with a depth H. The heat budget of a fixed top layer of depth D is
    ρ c_p D dT_D/dt = Q + (ocean transport across the layer's edges),
where T_D is the layer's mean temperature. If T_D = s_D T_SST (s_D the slope of
T_D on SST), the same budget in SST units is
    dT_SST/dt = Q / (ρ c_p H_eff) + ...,   H_eff = D s_D.
So H_eff is the depth that makes the D-layer budget and the SST equation agree.
It depends on D: it is not a mixed-layer depth, and a deeper D puts more of
the thermocline's anomalies (from ocean dynamics) into the layer. It is shown
for D = 50 m (ac1's depth) and 80 m.

Slopes are least-squares slopes of the Niño 3 T_D anomaly on the Niño 3 SST
anomaly (both with the ensemble mean removed), pooling all members and the
window's months in the month set. Warm- and cold-side slopes use only SST > 0
or SST < 0. The mixed-layer depth is CESM2's ensemble mean over Niño 3
(src.data.load_mld), averaged over the same months of the window.

The figure shows each depth's effect on α: α scales with 1/H, so each curve is
the fractional change of 1/H since the 1870 window, H_1870 / H - 1 (in %).
A positive value means the same flux anomaly warms SST faster than in 1870.

Output, in SAVE_FP/structure/: H_eff_nino3.png/pdf.

Usage (from scripts/cesm2, with DATA_FP and SAVE_FP set):
    python explore/H_eff.py
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import src.data
import src.plot
import src.ro

## window centers (years): the RO's 22 windows, every 10 years
YEARS = np.arange(1870, 2081, 10)

## months pooled for each panel (calendar month numbers)
MONTH_SETS = {"ASO": [8, 9, 10], "All months": list(range(1, 13))}

## layer depths D (m) whose mean temperature is used: Th_50.nc and Th_80.nc
DEPTHS = [50, 80]

## curve colors: layer depths, warm and cold sides, mixed-layer depth
DEPTH_COLORS = {50: "k", 80: "0.55"}
SIDE_COLORS = dict(warm="tab:red", cold="tab:blue")
MLD_COLOR = "tab:green"

## output folder under SAVE_FP
SUBDIR = "structure"


def get_slope(x, y):
    """
    Least-squares slope of y on x (with an intercept).

    Args:
        - x (np.ndarray): predictor values, 1-D
        - y (np.ndarray): predicted values, 1-D, same length

    Returns:
        - slope (float): cov(x, y) / var(x)
    """

    ## remove the means, so the slope includes an intercept
    x_anom = x - x.mean()
    y_anom = y - y.mean()

    ## slope from the covariance and variance
    slope = (x_anom * y_anom).sum() / (x_anom**2).sum()

    return slope


def get_window_values(data, year, months):
    """
    The values of one window's months, all members pooled.

    Args:
        - data (xr.DataArray): monthly data, dims (member, time) or (time,)
        - year (int): window center
        - months (list of int): calendar months kept

    Returns:
        - values (np.ndarray): the kept values, flattened
    """

    ## cut out the 40-year window (same months as the RO's windows)
    window = src.data.get_window(data, year, window_size=src.ro.WINDOW_SIZE)

    ## keep the month set's months
    window = window.sel(time=window.time.dt.month.isin(months))

    ## flatten members and times into one sample
    values = window.values.ravel()

    return values


def compute_H_eff(sst, layer_T, mld):
    """
    Effective depths (all points, warm side, cold side) and the mean mixed-layer
    depth, for each window and month set.

    Args:
        - sst (xr.DataArray): Niño 3 SST anomaly (K), dims (member, time)
        - layer_T (dict of xr.DataArray): Niño 3 T_D anomaly (K) for each depth D
          in DEPTHS, dims (member, time)
        - mld (xr.DataArray): Niño 3 ensemble-mean mixed-layer depth (m), dims
          (time,)

    Returns:
        - results (xr.Dataset): "H_eff", dims (months, depth, side, year), with
          side in (all, warm, cold); and "mld", dims (months, year); both in m
    """

    ## output arrays, filled below
    H_eff = np.full((len(MONTH_SETS), len(DEPTHS), 3, len(YEARS)), np.nan)
    mld_mean = np.full((len(MONTH_SETS), len(YEARS)), np.nan)

    ## loop over month sets and windows
    for i, months in enumerate(MONTH_SETS.values()):
        for k, year in enumerate(YEARS):

            ## SST values of the window, and which are on the warm side
            x = get_window_values(sst, year, months)
            is_warm = x > 0

            ## window-mean mixed-layer depth over the same months
            mld_mean[i, k] = get_window_values(mld, year, months).mean()

            ## loop over layer depths
            for j, depth in enumerate(DEPTHS):

                ## the layer temperature's values, matching x
                y = get_window_values(layer_T[depth], year, months)

                ## H_eff = D x slope, for all points and each side
                H_eff[i, j, 0, k] = depth * get_slope(x, y)
                H_eff[i, j, 1, k] = depth * get_slope(x[is_warm], y[is_warm])
                H_eff[i, j, 2, k] = depth * get_slope(x[~is_warm], y[~is_warm])

    ## collect with labelled coordinates
    coords = dict(
        months=list(MONTH_SETS), depth=DEPTHS, side=["all", "warm", "cold"], year=YEARS
    )
    results = xr.Dataset(
        dict(
            H_eff=(["months", "depth", "side", "year"], H_eff),
            mld=(["months", "year"], mld_mean),
        ),
        coords=coords,
    )

    return results


def get_inverse_change(H):
    """
    Fractional change of 1/H since the first window, in percent: the factor by
    which a change of depth alone changes α (which scales with 1/H).

    Args:
        - H (xr.DataArray): depth (m), dims (year,)

    Returns:
        - change (xr.DataArray): 100 (H_first / H - 1), dims (year,)
    """

    ## ratio of 1/H to its first-window value, minus one, in percent
    change = 100 * (H.isel(year=0) / H - 1)

    return change


def plot_H_eff(results):
    """
    Fractional change of 1/H since 1870 (H_1870 / H - 1, in %), the factor by
    which a depth changes α: H_eff for each layer depth (with the 50 m layer's
    warm and cold sides), and CESM2's mixed-layer depth, one panel per month
    set.

    Args:
        - results (xr.Dataset): output of compute_H_eff

    Returns:
        - fig (plt.Figure): the figure
    """

    ## one panel per month set, sharing the depth axis
    n_panel = len(MONTH_SETS)
    fig, axs = plt.subplots(1, n_panel, figsize=(4 * n_panel, 3.2), sharey=True)

    ## loop over panels
    for ax, months in zip(axs, MONTH_SETS):

        ## H_eff for each layer depth, all points
        for depth in DEPTHS:
            ax.plot(
                YEARS,
                get_inverse_change(
                    results["H_eff"].sel(months=months, depth=depth, side="all")
                ),
                c=DEPTH_COLORS[depth],
                label=rf"$H_{{eff}}$, D = {depth} m",
            )

        ## warm and cold sides of the 50 m layer, thin dashed
        for side, color in SIDE_COLORS.items():
            ax.plot(
                YEARS,
                get_inverse_change(
                    results["H_eff"].sel(months=months, depth=50, side=side)
                ),
                c=color,
                ls="--",
                lw=1,
                label=rf"$H_{{eff}}$, D = 50 m, {side} side",
            )

        ## CESM2's mixed-layer depth
        ax.plot(
            YEARS,
            get_inverse_change(results["mld"].sel(months=months)),
            c=MLD_COLOR,
            label="CESM2 mixed-layer depth",
        )

        ## zero line: no change from 1870 (ac1's constant 50 m stays there)
        ax.axhline(0, c="k", lw=0.5, ls=":")

        ## labels
        ax.set_title(f"Niño 3, {months}")
        ax.set_xlabel("Window center (year)")

    ## shared axis label, and a legend in the first panel
    axs[0].set_ylabel(r"Change in 1/H since 1870 (%)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()

    return fig


if __name__ == "__main__":

    ## Niño 3 anomalies (ensemble mean removed), dims (member, time)
    sst = src.data.load_nino_anom("sst")["T_3"]
    layer_T = dict()
    for depth in DEPTHS:
        layer_T[depth] = src.data.load_nino_anom(f"ml{depth}")["T_3"]

    ## Niño 3 ensemble-mean mixed-layer depth (m), dims (time,)
    mld = src.data.load_mld("3")

    ## put every series on the same months
    sst, layer_T[50], layer_T[80], mld = xr.align(
        sst, layer_T[50], layer_T[80], mld, join="inner"
    )

    ## effective depths and the mixed-layer depth, by window
    results = compute_H_eff(sst, layer_T, mld)

    ## print the values at three windows, for the report
    print(results.sel(year=[1870, 2010, 2080]).round(1).to_dataframe().unstack("year"))

    ## figure
    fig = plot_H_eff(results)
    src.plot.save_fig(fig, "H_eff_nino3", subdir=SUBDIR, png=True)
