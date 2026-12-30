"""Regenerate the figures and numbers of the use-case section of the paper.

    python scripts/paper_figures.py --hsi results/hsi.tif --out results/figures

Writes: hsi_layers.png, hsi_contributions.json, occupancy_{1,4,8}h.png, sensitivity.csv,
simulation_table.tex
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio

from nfkg.grid import ReferenceGrid
from nfkg.pipeline import load_hsi_surface
from nfkg.hsi import dimension_contributions
from nfkg.plotting import plot_hsi_decomposition, plot_occupancy
from nfkg.simulation import MovementModel, simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, nargs=2, default=(24.85, 47.80))
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    grid = ReferenceGrid.from_raster(a.hsi)
    with rasterio.open(a.hsi) as ds:
        b = {d: ds.read(i + 1) for i, d in enumerate(ds.descriptions)}
    W = {"S_elevation": 0.1, "S_slope": 0.1, "S_habitat": 0.6}   # dimension weights W_d
    plot_hsi_decomposition(b, grid, W, out / "hsi_layers.png")
    contrib = dimension_contributions(b, W)
    (out / "hsi_contributions.json").write_text(json.dumps(contrib, indent=2))
    for k, v in contrib.items():
        print(f"{k}: share {v['weight_share']:.3f}  sd {v['sd_contribution']:.4f}  r {v['r_with_hsi']:.3f}")

    surf = load_hsi_surface(a.hsi)
    start = tuple(a.start)
    model = MovementModel(speed_kmh=0.5, dt_min=5, beta=20, persistence=2.0)
    res = simulate(surf, start, model, hours=[1, 4, 8], n_agents=a.n, seed=a.seed)
    null = simulate(surf, start, model.null(), hours=[1, 4, 8], n_agents=a.n, seed=a.seed)
    for h in res.hours:
        plot_occupancy(surf, res, h, out / f"occupancy_{h:g}h.png", zoom_km=4,
                       title=f"After {h:g} h")

    sb, sn = res.summary(surf), null.summary(surf)
    with open(out / "simulation_table.tex", "w") as fh:
        for h in res.hours:
            fh.write(f"{h:g} & {sn[h]['mean_hsi']:.3f} & {sb[h]['mean_hsi']:.3f} & "
                     f"{sn[h]['median_displacement_km']:.2f} & {sb[h]['median_displacement_km']:.2f} & "
                     f"{sb[h]['p95_displacement_km']:.2f} \\\\\n")

    rows = []
    for beta in (0, 10, 20, 40):
        for kappa in (0.0, 2.0):
            for seed in range(5):
                m = MovementModel(speed_kmh=0.5, dt_min=5, beta=beta, persistence=kappa)
                s = simulate(surf, start, m, hours=[8], n_agents=2000, seed=seed).summary(surf)[8.0]
                rows.append({"beta": beta, "kappa": kappa, "seed": seed, **s})
    with open(out / "sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for beta in (0, 10, 20, 40):
        for kappa in (0.0, 2.0):
            sel = [r for r in rows if r["beta"] == beta and r["kappa"] == kappa]
            mh = np.array([r["mean_hsi"] for r in sel])
            md = np.array([r["median_displacement_km"] for r in sel])
            print(f"beta={beta:>3} kappa={kappa}: mean HSI {mh.mean():.3f}±{mh.std():.3f}  "
                  f"median disp {md.mean():.2f}±{md.std():.2f} km")


if __name__ == "__main__":
    main()
