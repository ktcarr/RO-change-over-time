"""
Plotting: saving figures, maps, region boxes, contour levels, Hovmöller grids,
and scatter grids by season and window.
"""

import os
import pathlib

import cartopy.crs as ccrs
import cartopy.util
import cmocean  # noqa: F401  (registers the "cmo.*" colormaps)
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import src.constants
import src.data
import src.stats
import src.utils


def sample_cmap(cmap, n, start=0.3, stop=0.9):
    """
    n evenly spaced colors from a colormap, e.g. one per window from a sequential
    map (early to late) or one per cloud level.

    Args:
        - cmap (str): colormap name (matplotlib's, or cmocean's "cmo.*")
        - n (int): number of colors
        - start (float): position (0-1) of the first color; above 0 to skip the
          palest colors, which are hard to see on white
        - stop (float): position (0-1) of the last color

    Returns:
        - colors (list of tuple): n RGBA colors, in order from start to stop
    """

    ## the colormap object
    cm = plt.get_cmap(cmap)

    ## evenly spaced positions, then the color at each
    colors = []
    for x in np.linspace(start, stop, n):
        colors.append(cm(x))

    return colors


def plot_member_range(ax, x_member, color, quantiles=(0.1, 0.9)):
    """
    Spread of a quantity over ensemble members (e.g. fits to each member alone),
    drawn as thin dashed lines at the given quantiles, against year.

    Args:
        - ax (matplotlib Axes): panel to draw in
        - x_member (xr.DataArray): one value per member and window, dims
          (member, year)
        - color (str or tuple): color of the lines
        - quantiles (tuple of float): quantiles to draw (0-1)

    Returns:
        - None
    """

    ## quantiles over members, dims (quantile, year)
    q_member = x_member.quantile(list(quantiles), dim="member")

    ## one thin dashed line per quantile
    for q in q_member:
        ax.plot(q.year, q, c=color, ls="--", lw=0.6)


def save_fig(fig, name, subdir="figures", dpi=800, png=False):
    """
    Save a figure as a PDF under SAVE_FP/<subdir>, and optionally as a PNG next
    to it (for markdown previews, which don't show PDFs).

    Args:
        - fig (matplotlib.figure.Figure): figure to save
        - name (str): file name without extension (use the figure's LaTeX label)
        - subdir (str): folder under SAVE_FP to save into
        - dpi (int): resolution for rasterized elements (e.g., filled contours)
        - png (bool): if True, also save <name>.png at 150 dpi

    Returns:
        - fp (pathlib.Path): path of the saved PDF
    """

    ## build the output folder from the SAVE_FP environment variable, and create
    ## it if this is the first figure saved there
    save_dir = pathlib.Path(os.environ["SAVE_FP"], subdir)
    save_dir.mkdir(parents=True, exist_ok=True)

    ## save as PDF (the format used in the Overleaf project)
    fp = save_dir / f"{name}.pdf"
    fig.savefig(fp, dpi=dpi, format="pdf")

    ## optional PNG copy, at a resolution fine for screens
    if png:
        fig.savefig(save_dir / f"{name}.png", dpi=150, format="png")

    return fp


def plot_wbox(ax, **kwargs):
    """
    Outline the western equatorial box on a map.

    Args:
        - ax (cartopy GeoAxes): map to draw on
        - kwargs: passed to ax.plot (e.g., c, lw, ls)

    Returns:
        - None
    """
    src.utils.plot_box(
        ax, lons=src.constants.LONS_W, lats=src.constants.LATS_EQ, **kwargs
    )
    return


def plot_ebox(ax, **kwargs):
    """
    Outline the eastern equatorial box on a map.

    Args:
        - ax (cartopy GeoAxes): map to draw on
        - kwargs: passed to ax.plot (e.g., c, lw, ls)

    Returns:
        - None
    """
    src.utils.plot_box(
        ax, lons=src.constants.LONS_E, lats=src.constants.LATS_EQ, **kwargs
    )
    return


def make_centered_levels(dx, nlevs):
    """
    Contour levels symmetric about zero, with a band centered on zero.

    For example, dx=1 and nlevs=2 gives [-1.5, -0.5, 0.5, 1.5]: the middle band
    (-0.5 to 0.5) is centered on zero, so near-zero values get the neutral color.

    Args:
        - dx (float): spacing between levels
        - nlevs (int): number of levels on each side of zero

    Returns:
        - levels (np.ndarray): 2 * nlevs levels, increasing
    """

    ## positive levels: dx/2, 3dx/2, ..., up to (nlevs - 1/2) * dx
    amp = dx * nlevs - dx / 2
    lev_pos = np.arange(0, amp + dx / 2, dx) + dx / 2

    ## negative levels mirror the positive ones
    lev_neg = -lev_pos[::-1]
    levels = np.concatenate([lev_neg, lev_pos])

    return levels


def symmetric_ticks(levels):
    """
    Colorbar ticks for diverging contour levels: every other level, mirrored
    about zero (e.g. levels -11, -9, ..., 11 give ticks -11, -7, -3, 3, 7, 11).

    Args:
        - levels (np.ndarray): an even number of levels, symmetric about zero
          and increasing (e.g. from np.linspace(-a, a, 2 * n))

    Returns:
        - ticks (np.ndarray): ticks, increasing, symmetric about zero
    """

    ## every other negative level, from the most negative one
    n_neg = len(levels) // 2
    ticks_neg = np.asarray(levels[:n_neg:2])

    ## mirror them for the positive side
    ticks = np.concatenate([ticks_neg, -ticks_neg[::-1]])

    return ticks


def plot_sst_map(ax, data, dx=0.2, nlev=5):
    """
    Filled contours of a lat/lon field on a map, with a diverging colormap.

    Args:
        - ax (cartopy GeoAxes): map to draw on
        - data (xr.DataArray): field with "longitude" and "latitude"
        - dx (float): contour interval
        - nlev (int): number of contour levels on each side of zero

    Returns:
        - cp (QuadContourSet): contour set (pass to fig.colorbar)
    """

    ## filled contours; data are on a regular lat/lon grid (PlateCarree)
    cp = ax.contourf(
        data.longitude,
        data.latitude,
        data,
        cmap="cmo.balance",
        levels=make_centered_levels(dx, nlev),
        transform=ccrs.PlateCarree(),
        extend="both",
    )

    return cp


def plot_field_map(ax, data, levels, cmap="cmo.balance", extend="both"):
    """
    Filled contours of a lat/lon field on a map, with any colormap and levels.

    Args:
        - ax (cartopy GeoAxes): map to draw on
        - data (xr.DataArray): field with "longitude" and "latitude"
        - levels (array-like of float): contour levels; for a diverging
          colormap, an even number symmetric about zero (an odd number of bins,
          so values near zero are white; see make_centered_levels)
        - cmap (str or Colormap): colormap
        - extend (str): colorbar extension ("both", "max", "min", "neither")

    Returns:
        - cp (QuadContourSet): contour set (pass to fig.colorbar)
    """

    ## filled contours; data are on a regular lat/lon grid (PlateCarree)
    cp = ax.contourf(
        data.longitude,
        data.latitude,
        data,
        cmap=cmap,
        levels=levels,
        transform=ccrs.PlateCarree(),
        extend=extend,
    )

    return cp


def add_lat_labels(axs, ylocs=(-20, 0, 20), fontsize=None):
    """
    Label latitudes on the left of a column of maps.

    Args:
        - axs (np.ndarray of GeoAxes): maps, shape (nrows, ncols); only the first
          column is labeled
        - ylocs (tuple of float): latitudes to label
        - fontsize (float or None): label size (points); None: matplotlib's
          default

    Returns:
        - None
    """

    ## invisible gridlines (alpha=0) used only for their labels; no longitude labels
    for ax in axs[:, 0]:
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=1,
            alpha=0,
            xlocs=[],
            ylocs=list(ylocs),
        )

        ## labels on the left only
        gl.top_labels = False
        gl.right_labels = False
        gl.bottom_labels = False

        ## label size, if given
        if fontsize is None:
            pass
        else:
            gl.ylabel_style = dict(size=fontsize)

    return


def add_lon_labels(axs, xlocs=(150, -170, -120, -80), fontsize=None):
    """
    Label longitudes below a row of maps.

    Args:
        - axs (np.ndarray of GeoAxes): maps in a row (1-D)
        - xlocs (tuple of float): longitudes to label (degrees east, -180 to 180)
        - fontsize (float or None): label size (points); None: matplotlib's
          default

    Returns:
        - None
    """

    ## invisible gridlines (alpha=0) used only for their labels; no latitude labels
    for ax in axs:
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=1,
            alpha=0,
            xlocs=list(xlocs),
            ylocs=[],
        )

        ## labels at the bottom only
        gl.top_labels = False
        gl.left_labels = False
        gl.right_labels = False

        ## label size, if given
        if fontsize is None:
            pass
        else:
            gl.xlabel_style = dict(size=fontsize)

    return


def plot_hov_grid(warm, cold, rows, figsize, nino34_lons=(190, 240), year_line=2010):
    """
    Year-longitude plots of El Niño and La Niña composites: the values over
    time (left), and their difference from the first window (right).

    Args:
        - warm (xr.Dataset): El Niño composites, dims (year, longitude)
        - cold (xr.Dataset): La Niña composites, same variables and dims
        - rows (list of dict): one per row, with keys "var" (variable name),
          "label" (row label), "units" (colorbar label), "amp" (colorbar limit
          for the values; the differences use amp / 2), and optionally "cmap"
          (default "cmo.balance")
        - figsize (tuple): figure size (inches)
        - nino34_lons (tuple): longitudes of the dashed vertical lines (the
          Niño 3.4 region by default)
        - year_line (int): year of the dashed horizontal line

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## left: values over time; right: difference from the first window
    fig = plt.figure(figsize=figsize, layout="constrained")
    ## (the left half is wider, since it also holds the row labels)
    subfigs = fig.subfigures(1, 2, wspace=0.05, width_ratios=[1.25, 1])

    ## titles of the two halves
    year0 = warm.year.values[0]
    subfigs[0].suptitle("Anomaly over time", size=14)
    subfigs[1].suptitle(f"Difference from {year0}", size=14)

    ## one row per variable, El Niño and La Niña side by side
    nrows = len(rows)
    for subfig, is_diff in zip(subfigs, [False, True]):
        axs = subfig.subplots(nrows, 2, squeeze=False)

        for i, row in enumerate(rows):

            ## colorbar limit (smaller for the differences) and levels
            if is_diff:
                amp = row["amp"] / 2
            else:
                amp = row["amp"]
            levels = src.utils.make_cb_range(amp, amp / 10)

            for j, comp in enumerate([warm, cold]):

                ## values, or difference from the first window
                if is_diff:
                    x = comp[row["var"]] - comp[row["var"]].isel(year=0)
                else:
                    x = comp[row["var"]]

                ## filled contours, longitude on the x axis
                cp = axs[i, j].contourf(
                    comp.longitude,
                    comp.year,
                    x.transpose("year", "longitude"),
                    levels=levels,
                    cmap=row.get("cmap", "cmo.balance"),
                    extend="both",
                )

            ## one colorbar per row, next to the La Niña panel
            subfig.colorbar(cp, ax=axs[i, :], label=row["units"], ticks=[-amp, 0, amp])

        ## reference lines; ticks only on the outer panels (set below)
        for ax in axs.flatten():
            for lon in nino34_lons:
                ax.axvline(lon, ls="--", c="w", lw=0.8)
            ax.axhline(year_line, ls="--", c="w", lw=0.8)

            ## same longitude range everywhere; clear the ticks
            ax.set_xlim([140, 280])
            ax.set_xticks([])
            ax.set_yticks([])

        ## column titles
        axs[0, 0].set_title("El Niño")
        axs[0, 1].set_title("La Niña")

        ## longitude ticks on the bottom row
        for ax in axs[-1]:
            ax.set_xticks([145, 190, 240, 275])
            ax.set_xlabel("Longitude")

        ## year ticks on the left column of each half
        for ax in axs[:, 0]:
            ax.set_yticks([1880, 2010, 2080])

        ## row labels, left of the first half only
        if not is_diff:
            for ax, row in zip(axs[:, 0], rows):
                ax.set_ylabel(
                    row["label"], rotation=0, ha="right", va="center", size=12
                )

    return fig


def plot_lag_hov_grid(comp0, comp1, rows, titles, box_color="k", figsize=(8, 8)):
    """
    Lag-longitude plots of a composite ENSO event in two windows: one row per
    variable, with the first window (left), the second (middle), and their
    difference (right). The ENSO longitude index is drawn on each panel (solid
    for the first window, dashed for the second).

    Args:
        - comp0 (xr.Dataset): composite in the first window, dims (lag, longitude)
          for each variable in rows, plus "eli" (lag): the total ENSO longitude
          index (degrees east)
        - comp1 (xr.Dataset): composite in the second window, same variables
        - rows (list of dict): one per row, with keys "var" (variable name),
          "label" (colorbar label), "amp" (colorbar limit; the differences use
          amp / 2), and optionally "cmap" (default "cmo.balance")
        - titles (list of str): titles of the three columns
        - box_color (str): color of the box (Niño 3.4 longitudes, lags -1 to 1)
          on the difference panels
        - figsize (tuple): figure size (inches)

    Returns:
        - fig (matplotlib.figure.Figure): the figure
    """

    ## one row per variable, three columns
    fig, axs = plt.subplots(len(rows), 3, figsize=figsize, layout="constrained")

    ## style of the reference lines (longitude ticks and lag 0)
    line_kwargs = dict(c="w", ls="--", lw=0.8, alpha=0.5)
    xticks = [210, 270]

    for i, row in enumerate(rows):

        ## values in each window, and the difference
        x0 = comp0[row["var"]]
        x1 = comp1[row["var"]]
        panels = [x0, x1, x1 - x0]

        ## colorbar limit for each panel (half for the difference)
        amps = [row["amp"], row["amp"], row["amp"] / 2]

        ## filled contours, longitude on the x axis, 20 levels per panel
        for ax, x, amp in zip(axs[i], panels, amps):
            cp = ax.contourf(
                x.longitude,
                x.lag,
                x.transpose("lag", "longitude"),
                levels=src.utils.make_cb_range(amp, amp / 10),
                cmap=row.get("cmap", "cmo.balance"),
                extend="both",
            )

            ## reference lines
            for tick in xticks:
                ax.axvline(tick, **line_kwargs)
            ax.axhline(0, **line_kwargs)

            ## colorbar for the second window (shared with the first) ...
            if ax is axs[i, 1]:
                fig.colorbar(cp, ax=ax, ticks=[-amp, 0, amp])
            ## ... and for the difference, with the row label
            elif ax is axs[i, 2]:
                fig.colorbar(cp, ax=ax, ticks=[-amp, 0, amp], label=row["label"])
            else:
                pass

        ## ENSO longitude index: solid for the first window, dashed for the second
        axs[i, 0].plot(comp0["eli"], comp0.lag, c="k", ls="-")
        axs[i, 1].plot(comp1["eli"], comp1.lag, c="k", ls="--")

        ## both on the difference
        axs[i, 2].plot(comp0["eli"], comp0.lag, c="k", ls="-")
        axs[i, 2].plot(comp1["eli"], comp1.lag, c="k", ls="--")

        ## box on the difference: Niño 3.4 longitudes, lags -1 to 1
        box = mpatches.Rectangle(
            xy=(190, -1), width=50, height=2, edgecolor=box_color, facecolor="none"
        )
        axs[i, 2].add_patch(box)

    ## same axis range everywhere (lags -6 to 6 shown)
    for ax in axs.flatten():
        ax.set_xlim([145, 280])
        ax.set_ylim([-6.5, 6.5])

        ## clear the ticks (added back on the outer panels below)
        ax.set_xticks([])
        ax.set_yticks([])

    ## longitude ticks on the bottom row only
    for ax in axs[-1]:
        ax.set_xticks(xticks)
        ax.set_xlabel("Lon")

    ## lag ticks on the left column (lag 0 = December)
    for ax in axs[:, 0]:
        ax.set_yticks([-6, 0, 6], labels=["Jun(-1)", "Dec(0)", "Jun(+1)"])

    ## column titles
    for ax, title in zip(axs[0], titles):
        ax.set_title(title, fontsize=12)

    ## panel labels (a), (b), ... in the lower left, row by row
    for k, ax in enumerate(axs.flatten()):
        ax.text(0.02, 0.05, f"({chr(ord('a') + k)})", transform=ax.transAxes, c="k")

    return fig


def plot_amplitudes(ax, amp):
    """
    Plot the amplitudes of warm (red) and cold (blue) events and their average
    (black) over time, as in the RO perturbation experiment figures.

    Args:
        - ax (matplotlib.axes.Axes): axes to plot on
        - amp (xr.Dataset): "warm", "cold", and "mean", dims (year,) (e.g. from
          src.ro.get_amplitudes, or differences between them)

    Returns:
        - None
    """

    ## warm and cold events, and their average
    ax.plot(amp.year, amp["warm"], c="r", label="El Niño")
    ax.plot(amp.year, amp["cold"], c="b", label="La Niña")
    ax.plot(amp.year, amp["mean"], c="k", label="Average")

    ## zero line
    ax.axhline(0, ls="--", c="k", lw=0.8)

    return


def plot_zonal_composites(clim, warm, cold, panels, flux_vars, lon_lines=(210, 270)):
    """
    Equatorial profiles of El Niño and La Niña composites, as in the
    Q-structure figures: totals (top row) and anomalies (bottom row), one
    column per variable.

    Top row: climatology (black), climatology plus the El Niño (red) and La Niña
    (blue) anomalies. Bottom row: the anomalies, with La Niña's sign reversed so
    the two can be compared. The flux anomaly panels share their y-limits, with
    the y-axis pointing down (so heat loss by the ocean is up).

    Args:
        - clim (xr.Dataset): climatological profiles, dims (longitude,)
        - warm (xr.Dataset): El Niño composite anomalies, dims (longitude,)
        - cold (xr.Dataset): La Niña composite anomalies, dims (longitude,)
        - panels (dict): variable name -> column title, in column order
        - flux_vars (list of str): variables in panels that are surface fluxes
        - lon_lines (tuple of float): longitudes marked with vertical lines

    Returns:
        - fig (matplotlib.figure.Figure): the figure
        - axs (np.ndarray of Axes): axes, shape (2, len(panels))
    """

    ## one column per variable
    fig, axs = plt.subplots(2, len(panels), figsize=(12, 4.5), layout="constrained")

    for j, (varname, title) in enumerate(panels.items()):

        ## top row: climatology
        axs[0, j].plot(clim.longitude, clim[varname], c="k")

        ## top row: climatology plus each composite anomaly
        axs[0, j].plot(clim.longitude, clim[varname] + warm[varname], c="r")
        axs[0, j].plot(clim.longitude, clim[varname] + cold[varname], c="b")
        axs[0, j].set_title(title)

        ## bottom row: anomalies (La Niña's sign reversed), with a zero line
        axs[1, j].plot(warm.longitude, warm[varname], c="r")
        axs[1, j].plot(cold.longitude, -cold[varname], c="b")
        axs[1, j].axhline(0, c="k", ls="--", lw=0.8, zorder=0.5)

    ## row labels to the right
    for ax, label in zip(axs[:, -1], ["Total", "Anom."]):
        ax.text(s=label, x=1.1, y=0.5, transform=ax.transAxes)

    ## longitude ticks and lines
    lon_ticks = [130, *lon_lines]
    src.utils.add_vticks(axs.flatten(), xticks=lon_ticks, xlines=lon_lines)

    ## tick labels on the bottom row only
    for ax in axs[0]:
        ax.set_xticks([])
    for ax in axs[1]:
        ax.set_xlabel("Longitude")

    ## flux anomaly panels: same limits
    is_flux = np.isin(list(panels), flux_vars)
    flux_axs = axs[1, is_flux]
    src.utils.set_lims(flux_axs)

    ## flux anomaly panels: y-axis pointing down
    for ax in flux_axs:
        ax.set_ylim(ax.get_ylim()[::-1])

    return fig, axs


def add_cyclic_month(data):
    """
    Repeat January after December, so a month-by-longitude Hovmöller plot
    covers the whole annual cycle (month 13 is the next January).

    Args:
        - data (xr.DataArray): data with dims (month, longitude), months 1-12

    Returns:
        - values (np.ndarray): data with the extra month, shape (13, n_longitude)
        - months (np.ndarray): months 1-13
    """

    ## month first, then append the first month's values at month 13
    data = data.transpose("month", "longitude")
    values, months = cartopy.util.add_cyclic_point(data, data.month, axis=0)

    return values, months


def plot_map_rows(
    rows,
    name,
    years,
    changes,
    warming,
    box_lons=(210, 270),
    box_lats=(-5, 5),
    max_lat=29,
    lon_range=(101, 299),
    row_height=1.2,
    subdir="cloud_feedback/figs",
    suptitle=None,
):
    """
    Grid of tropical Pacific maps: one row per field, one column per window,
    then one per change (per K of tropical warming); two colorbars per row
    (windows, changes). Saves the figure (PDF and PNG).

    Args:
        - rows (list of dict): one per row, with keys "label" (str, row label
          and colorbar unit), "data" (xr.DataArray, dims (year, latitude,
          longitude)), "levels" (np.ndarray, windows), "change_levels"
          (np.ndarray, changes, an odd number of bins), "cmap" (str, windows'
          colormap); optional "ticks" and "change_ticks" (list of float,
          colorbar ticks; default every other level, mirrored about zero)
        - name (str): figure file name
        - years (list of int): windows, one column each
        - changes (list of tuple): (later window, earlier window), one column
          each
        - warming (dict): tropical warming (K) for each change, keyed like
          changes (src.data.get_window_warming)
        - box_lons, box_lats (tuple): box drawn on every map (default Niño 3)
        - max_lat (float): latitude extent (degrees, both hemispheres)
        - lon_range (tuple): longitude extent (degrees east)
        - row_height (float): height of one row (inches)
        - subdir (str): folder under SAVE_FP for the figure
        - suptitle (str or None): figure title (e.g. the units shared by the
          rows); None for none

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## columns: the windows, then the changes
    n_win = len(years)
    n_col = n_win + len(changes)

    ## figure and maps centered on the Pacific
    fig = plt.figure(figsize=(14, row_height * len(rows) + 0.6), layout="constrained")
    axs = src.utils.subplots_with_proj(
        fig,
        proj=ccrs.PlateCarree(central_longitude=200),
        nrows=len(rows),
        ncols=n_col,
    )
    axs = axs.reshape(len(rows), n_col)

    ## loop over rows (fields)
    for i, row in enumerate(rows):

        ## each window, then each change per K
        fields = []
        for y in years:
            fields.append((str(y), row["data"].sel(year=y), row["levels"], row["cmap"]))
        for late, early in changes:
            ## change per K of tropical warming
            dT = warming[(late, early)]
            diff = (row["data"].sel(year=late) - row["data"].sel(year=early)) / dT

            ## title with the warming it is divided by
            title = f"({late} − {early}) / {dT:.2f} K"
            fields.append((title, diff, row["change_levels"], "cmo.balance"))

        ## the maps of this row
        cps = []
        for j, (title, field, levels, cmap) in enumerate(fields):
            ax = axs[i, j]

            ## coastlines, filled contours, box
            src.utils.plot_setup_pac(ax, max_lat=max_lat, lon_range=lon_range)
            cps.append(plot_field_map(ax, field, levels=levels, cmap=cmap))
            src.utils.plot_box(ax, lons=box_lons, lats=box_lats, c="k", lw=0.8)

            ## column titles on the top row
            if i == 0:
                ax.set_title(title, fontsize=10)

        ## windows' colorbar ticks: the row's own, else diverging ticks if
        ## centered on 0
        if "ticks" in row:
            ticks = row["ticks"]
        elif row["cmap"] == "cmo.balance":
            ticks = symmetric_ticks(row["levels"])
        else:
            ticks = None

        ## changes' colorbar ticks: the row's own, else diverging ticks
        if "change_ticks" in row:
            change_ticks = row["change_ticks"]
        else:
            change_ticks = symmetric_ticks(row["change_levels"])

        ## colorbars: windows, changes
        fig.colorbar(cps[0], ax=axs[i, :n_win], ticks=ticks, shrink=0.9)
        fig.colorbar(cps[n_win], ax=axs[i, n_win:], ticks=change_ticks, shrink=0.9)

        ## row label left of the first column
        axs[i, 0].text(
            -0.42,
            0.5,
            row["label"],
            rotation=90,
            va="center",
            ha="center",
            fontsize=9,
            transform=axs[i, 0].transAxes,
        )

    ## latitude labels on the left; longitude labels on the bottom row
    add_lat_labels(axs)
    add_lon_labels(axs[-1])

    ## figure title, if given
    if suptitle is None:
        pass
    else:
        fig.suptitle(suptitle, fontsize=11)

    ## save PDF and PNG
    save_fig(fig, name, subdir=subdir, png=True)

    return fig


def minmax_ticks(levels):
    """
    Colorbar ticks at the lowest and highest contour levels only.

    Args:
        - levels (np.ndarray): contour levels

    Returns:
        - ticks (list of float): tick positions
    """

    ## the two ends
    ticks = [levels[0], levels[-1]]

    return ticks


def plot_change_maps(
    maps,
    row_labels,
    levels,
    ref_cmap,
    label,
    name,
    ref_year,
    changes,
    warming,
    subdir,
    box_lons=(210, 270),
    box_lats=(-5, 5),
    max_lat=29,
    lon_range=(101, 299),
    fontsize=10,
):
    """
    Grid of tropical Pacific maps: one row per field; columns: the reference
    window, then each change per K of tropical warming, with the field of the
    change's starting window as open black contours (negative ones dashed).
    Panels are stretched to their grid cells, with little space between them;
    two horizontal colorbars below (reference, changes), ticked at their ends.
    Saves the figure (PDF and PNG).

    Args:
        - maps (xr.Dataset): one variable per row, in plotting order, dims
          (year, latitude, longitude)
        - row_labels (dict): variable name -> row label (str)
        - levels (dict): "ref" (filled levels of the reference column),
          "change" (filled levels of the change columns, per K of tropical
          warming, an odd number of bins), "contours" (levels of the open
          contours)
        - ref_cmap (str): colormap of the reference column
        - label (str): quantity and unit, for the colorbars
        - name (str): figure file name
        - ref_year (int): window of the reference column
        - changes (list of tuple): (later window, earlier window), one column
          each
        - warming (dict): tropical warming (K) for each change, keyed like
          changes (src.data.get_window_warming)
        - subdir (str): folder under SAVE_FP for the figure
        - box_lons, box_lats (tuple): box drawn on every map (default Niño 3)
        - max_lat (float): latitude extent (degrees, both hemispheres)
        - lon_range (tuple): longitude extent (degrees east)
        - fontsize (int): size of the labels (points)

    Returns:
        - fig (matplotlib Figure): the figure
    """

    ## rows: the maps' variables, in order
    rows = list(maps.data_vars)

    ## columns: the reference window, then the changes
    n_col = 1 + len(changes)

    ## figure and maps centered on the Pacific: about 3.3 inches per column and
    ## 1.4 inches per row of maps, plus 1.4 inches for titles and colorbars
    width = 10 * n_col / 3
    fig = plt.figure(figsize=(width, 1.4 + 1.4 * len(rows)), layout="constrained")

    ## little padding between rows and columns (inches)
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.02, hspace=0, wspace=0.01)
    axs = src.utils.subplots_with_proj(
        fig,
        proj=ccrs.PlateCarree(central_longitude=200),
        nrows=len(rows),
        ncols=n_col,
    )
    axs = axs.reshape(len(rows), n_col)

    ## loop over rows (fields)
    mappables = [None] * n_col
    for i, row in enumerate(rows):
        ## the reference field, dims (latitude, longitude)
        ref = maps[row].sel(year=ref_year)

        ## columns: (title, field, levels, colormap, field to contour or None)
        columns = [(str(ref_year), ref, levels["ref"], ref_cmap, None)]
        for late, early in changes:
            ## change per K of tropical warming
            dT = warming[(late, early)]
            diff = (maps[row].sel(year=late) - maps[row].sel(year=early)) / dT

            ## contoured: the starting window's field (the baseline)
            start = maps[row].sel(year=early)
            columns.append(
                (f"{early} → {late}", diff, levels["change"], "cmo.balance", start)
            )

        ## each column's map
        for j, (title, field, lev, cmap, contours) in enumerate(columns):
            ax = axs[i, j]

            ## coastlines and domain
            src.utils.plot_setup_pac(ax, max_lat=max_lat, lon_range=lon_range)

            ## no frame around the map; panels stretched to the grid cell
            ## (taller than the map's true shape, so zonal structure is easier
            ## to see)
            ax.spines["geo"].set_visible(False)
            ax.set_aspect("auto")

            ## filled contours
            mappables[j] = plot_field_map(ax, field, levels=lev, cmap=cmap)

            ## the starting window's field as open black contours (matplotlib
            ## dashes the negative ones when the color is single)
            if contours is None:
                pass
            else:
                ax.contour(
                    contours.longitude,
                    contours.latitude,
                    contours,
                    levels=levels["contours"],
                    colors="k",
                    linewidths=0.6,
                    alpha=0.7,
                    transform=ccrs.PlateCarree(),
                )

            ## the box: thin and magenta, so it stands apart from the black
            ## contours ("magenta", not "m": seaborn's palette remaps "m")
            src.utils.plot_box(ax, lons=box_lons, lats=box_lats, c="magenta", lw=0.5)

            ## column title on the top row
            if i == 0:
                ax.set_title(title, fontsize=fontsize + 1)

        ## row label left of the first column
        axs[i, 0].text(
            -0.2,
            0.5,
            row_labels[row],
            rotation=90,
            va="center",
            ha="center",
            fontsize=fontsize + 1,
            transform=axs[i, 0].transAxes,
        )

    ## latitude labels on the left; longitude labels on the bottom row
    add_lat_labels(axs, ylocs=(-20, 20), fontsize=fontsize)
    add_lon_labels(axs[-1], xlocs=(120, -170, -80), fontsize=fontsize)

    ## the change colorbar's length: as the reference's under one column (its
    ## label on two lines, to fit), half the columns' width under several
    if len(changes) == 1:
        change_shrink = 0.8
        change_aspect = 30
        change_label = f"Change in {label}\nper K of tropical warming"
    else:
        change_shrink = 0.5
        change_aspect = 40
        change_label = f"Change in {label} per K of tropical warming"

    ## colorbars below, ticked at their ends only: the reference column, then
    ## one shared by the change columns
    colorbars = [
        (mappables[0], axs[:, 0], levels["ref"], label, 0.8, 30),
        (
            mappables[1],
            axs[:, 1:],
            levels["change"],
            change_label,
            change_shrink,
            change_aspect,
        ),
    ]
    for mappable, cb_axs, cb_levels, cb_label, shrink, aspect in colorbars:
        cb = fig.colorbar(
            mappable,
            ax=cb_axs,
            orientation="horizontal",
            ticks=minmax_ticks(cb_levels),
            shrink=shrink,
            aspect=aspect,
        )

        ## small label and tick labels
        cb.set_label(cb_label, fontsize=fontsize)
        cb.ax.tick_params(labelsize=fontsize)

    ## save PDF and PNG
    save_fig(fig, name, subdir=subdir, png=True)

    return fig


def plot_effects_over_time(effects, cases, experiments, rows, figsize=None):
    """
    Each experiment's effect over time (one column per experiment), one row per
    statistic, one line per case (e.g. the RO sensitivity cases).

    Args:
        - effects (dict of dict of xr.Dataset): by case tag, then experiment,
          datasets with the statistics of rows, dims (year,) (from
          src.ro.get_effects)
        - cases (dict): case tag -> (label, color)
        - experiments (dict): experiment name -> label (in a column's title)
        - rows (dict): statistic -> y-axis label
        - figsize (tuple or None): figure size; None for 2 inches per column

    Returns:
        - fig (matplotlib Figure)
    """

    ## default size: 2 inches per column
    if figsize is None:
        figsize = (2 * len(experiments), 4.5)
    else:
        pass

    ## rows: statistics; columns: experiments; one y-axis per row
    fig, axs = plt.subplots(
        len(rows),
        len(experiments),
        figsize=figsize,
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for j, (name, label) in enumerate(experiments.items()):
        for i, stat in enumerate(rows):
            ax = axs[i, j]

            ## one line per case
            for tag, (case_label, color) in cases.items():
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
        *axs[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=min(len(cases), 6),
    )

    return fig


def plot_binned_means(ax, x, y, bins, min_count=20, **style):
    """
    The mean of y in bins of x (src.stats.get_binned_means), as dots joined by
    a line.

    Args:
        - ax (matplotlib.axes.Axes): axis
        - x (np.ndarray): values that are binned, 1-D
        - y (np.ndarray): values averaged in each bin, 1-D, same length as x
        - bins (np.ndarray): bin edges, 1-D
        - min_count (int): fewest points in a bin for its mean to be drawn
        - style: passed to ax.plot (color, line style, label)

    Returns:
        - None
    """

    ## the bins with enough points, and their means
    centres, means = src.stats.get_binned_means(x, y, bins, min_count=min_count)

    ## dots joined by a line
    ax.plot(centres, means, marker="o", ms=2.5, lw=1.2, **style)

    return None


def plot_season_window_scatter(
    x, y, xlabel, ylabel, bins, seasons, years, window_size=480, min_count=20
):
    """
    Grid of scatter plots of y against x, one row per season and one column per
    window, each with the correlation r, the least-squares slope of y on x (red
    line), and the mean of y in bins of x (black dots, which show curvature the
    slope misses). Each point is one seasonal mean of one member in one year of
    the window.

    Args:
        - x (xr.DataArray): monthly values on the x axis, dims (member, time)
        - y (xr.DataArray): monthly values on the y axis, dims (member, time),
          same times as x
        - xlabel (str): x-axis label (with units)
        - ylabel (str): y-axis label (with units), after the season name
        - bins (np.ndarray): edges of the bins of x for the binned means
        - seasons (dict): season name (str) -> first month (int; 12 for DJF)
        - years (list of int): window centres (src.data.get_window)
        - window_size (int): window length (months)
        - min_count (int): fewest points in a bin for its mean to be drawn

    Returns:
        - fig (matplotlib.figure.Figure): the figure (the caller saves it)
    """

    ## one row per season, one column per window; shared axes for comparison
    fig, axs = plt.subplots(
        len(seasons), len(years), figsize=(7.5, 8.5), sharex=True, sharey=True
    )

    ## loop over panels
    for i, (season, start_month) in enumerate(seasons.items()):
        for j, year in enumerate(years):
            ax = axs[i, j]

            ## seasonal means in this window (seasons cut by the window are
            ## dropped)
            x_s = src.data.get_season(
                src.data.get_window(x, year, window_size), start_month
            )
            y_s = src.data.get_season(
                src.data.get_window(y, year, window_size), start_month
            )

            ## flattened over members and years
            x_s = x_s.values.ravel()
            y_s = y_s.values.ravel()

            ## drop any missing values (in both, so the pairs stay matched)
            is_valid = np.isfinite(x_s) & np.isfinite(y_s)
            x_s = x_s[is_valid]
            y_s = y_s[is_valid]

            ## points: small and transparent, rasterized to keep the PDF small
            ax.scatter(x_s, y_s, s=1, alpha=0.15, color="tab:blue", rasterized=True)

            ## least-squares line of y on x, over the range of the data
            r, slope, intercept = src.stats.get_fit_stats(x_s, y_s)
            x_line = np.array([x_s.min(), x_s.max()])
            ax.plot(x_line, intercept + slope * x_line, color="tab:red", lw=1)

            ## binned means (curvature the slope misses)
            centres, means = src.stats.get_binned_means(
                x_s, y_s, bins, min_count=min_count
            )
            ax.plot(centres, means, "ko", ms=2.5)

            ## correlation and slope in the corner
            ax.text(
                0.03,
                0.97,
                f"r = {r:.2f}\nslope = {slope:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=7,
            )

            ## guide at zero x (no line at zero y: y may be a total, e.g. MLD)
            ax.axvline(0, color="gray", lw=0.5)

            ## titles on the top row, season labels on the left column
            if i == 0:
                ax.set_title(f"{year}")
            if j == 0:
                ax.set_ylabel(f"{season}\n{ylabel}")
            if i == len(seasons) - 1:
                ax.set_xlabel(xlabel)

    ## tidy
    fig.tight_layout()

    return fig
