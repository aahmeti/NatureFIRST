"""Figures for the paper: HSI map + bear occupancy after N hours."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .simulation import SimulationResult, SuitabilitySurface  # noqa: E402


def plot_occupancy(surface: SuitabilitySurface, result: SimulationResult, hour: float,
                   out: str | Path, quiver_every: Optional[int] = None,
                   zoom_km: Optional[float] = None, title: Optional[str] = None) -> Path:
    g = surface.grid
    extent = (g.left, g.right, g.bottom, g.top)
    fig, ax = plt.subplots(figsize=(6.0, 6.0), dpi=200, layout="constrained")
    im = ax.imshow(surface.values, extent=extent, origin="upper", cmap="Greens",
                   vmin=0, vmax=1, interpolation="nearest")
    occ = result.occupancy(g, hour)
    occ = np.where(occ > 0, occ, np.nan)
    om = ax.imshow(occ, extent=extent, origin="upper", cmap="magma_r", alpha=0.9,
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, label="HSI (normalised)", location="bottom", shrink=0.7, pad=0.02)
    fig.colorbar(om, ax=ax, label="P(bear in cell)", location="right", shrink=0.7, pad=0.02)
    ax.set_aspect(1.0 / np.cos(np.radians(result.start[1])))  # metric aspect
    if quiver_every:
        gx, gy = surface.gradient()
        xs, ys = g.centers()
        k = quiver_every
        ax.quiver(xs[::k], ys[::k], gx[::k, ::k], gy[::k, ::k], color="0.3", width=0.002)
    lon0, lat0 = result.start
    ax.plot(lon0, lat0, marker="*", color="red", ms=10, mec="k", label="last sighting")
    if zoom_km:
        dlat = zoom_km / 111.2
        dlon = dlat / np.cos(np.radians(lat0))
        ax.set_xlim(lon0 - dlon, lon0 + dlon)
        ax.set_ylim(lat0 - dlat, lat0 + dlat)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title or f"Predicted bear location after {hour:g} h (N={len(result.positions[hour][0])})")
    ax.legend(loc="lower left", fontsize=8)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_layers(arrays: dict, grid, out: str | Path, cmaps: Optional[Sequence[str]] = None) -> Path:
    n = len(arrays)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), dpi=200)
    axes = np.atleast_1d(axes)
    extent = (grid.left, grid.right, grid.bottom, grid.top)
    for i, (ax, (name, a)) in enumerate(zip(axes, arrays.items())):
        im = ax.imshow(a, extent=extent, origin="upper",
                       cmap=(cmaps[i] if cmaps else "viridis"), interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.75)
        ax.set_title(name)
        ax.set_xlabel("Lon")
        ax.set_ylabel("Lat")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_hsi_decomposition(bands: dict, grid, weights: dict, out: str | Path) -> Path:
    """Figure showing what each dimension contributes to the normalised HSI.

    ``bands`` holds the per-cell weighted scores ``S_elevation``, ``S_slope``,
    ``S_habitat`` and ``hsi`` (band names of ``hsi.tif``); ``weights`` the dimension
    weights ``W_d`` under the same keys (without ``hsi``). Panels (a)-(d) share one
    0-1 colour scale so their spread can be compared directly; (e) shows how terrain
    (elevation + slope) moves the HSI away from its mean terrain contribution; (f)
    plots the HSI against the habitat class weight.
    """
    keys = ["S_elevation", "S_slope", "S_habitat"]
    wsum = sum(weights[k] for k in keys)
    cls = {k: np.asarray(bands[k], dtype="float64") / weights[k] for k in keys}
    hsi = np.asarray(bands["hsi"], dtype="float64")
    ok = np.isfinite(hsi)
    terrain = (np.asarray(bands["S_elevation"], dtype="float64")
               + np.asarray(bands["S_slope"], dtype="float64")) / wsum
    dterr = np.where(ok, terrain - np.nanmean(terrain[ok]), np.nan)

    extent = (grid.left, grid.right, grid.bottom, grid.top)
    lat0 = grid.top - grid.height * grid.res_y / 2
    aspect = 1.0 / np.cos(np.radians(lat0))
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), dpi=200, layout="constrained")
    shared = [("(a) Elevation class weight", cls["S_elevation"]),
              ("(b) Slope class weight", cls["S_slope"]),
              ("(c) Habitat class weight", cls["S_habitat"]),
              ("(d) HSI (normalised)", hsi)]
    for ax, (title, a) in zip([axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0]], shared):
        im = ax.imshow(a, extent=extent, origin="upper", cmap="YlGn", vmin=0, vmax=1,
                       interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=10)
    fig.colorbar(im, ax=[axs[0, 0], axs[0, 1], axs[0, 2]], shrink=0.85, pad=0.01,
                 label="class weight; HSI in (d) (common 0-1 scale)")

    lim = float(np.nanmax(np.abs(dterr))) or 1.0
    im2 = axs[1, 1].imshow(dterr, extent=extent, origin="upper", cmap="PuOr", vmin=-lim, vmax=lim,
                           interpolation="nearest")
    axs[1, 1].set_title("(e) Terrain effect on HSI\n(elevation + slope, minus its mean)",
                        loc="left", fontsize=10)
    fig.colorbar(im2, ax=axs[1, 1], shrink=0.8, label="change in HSI")
    for ax in [axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 1]]:
        ax.set_aspect(aspect)
        ax.set_xlabel("Longitude (°E)", fontsize=8)
        ax.set_ylabel("Latitude (°N)", fontsize=8)
        ax.tick_params(labelsize=7)

    ax = axs[1, 2]
    h, y = cls["S_habitat"][ok], hsi[ok]
    ax.hexbin(h, y, gridsize=45, bins="log", cmap="Greys", mincnt=1)
    share = weights["S_habitat"] / wsum
    xs = np.linspace(0, 1, 2)
    ax.plot(xs, share * xs + np.nanmean(terrain[ok]), color="#d95f02", lw=1.5,
            label=f"HSI = {share:.2f}·habitat + mean terrain")
    r = float(np.corrcoef(h, y)[0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Habitat class weight", fontsize=8)
    ax.set_ylabel("HSI", fontsize=8)
    ax.set_title(f"(f) HSI vs habitat weight (r = {r:.3f})", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_box_aspect(1)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
