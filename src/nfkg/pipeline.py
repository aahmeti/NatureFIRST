"""End-to-end pipeline: aligned layers -> HSI -> RDF/GeoTIFF -> simulation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import rasterio

from . import hsi as H
from . import namespaces as ns
from .grid import ReferenceGrid
from .layers import (CategoricalCoverage, load_geojson_features, rasterize_categorical,
                     resample_to_grid, slope_to_percent)
from .rdf_export import write_ntriples

BAND_NAMES = ["elevation_m", "slope_pct", "S_elevation", "S_slope", "S_habitat", "total", "hsi"]


@dataclass
class BuildConfig:
    bounds: Optional[Tuple[float, float, float, float]] = None  # default: intersection of rasters
    resolution: float = 0.001                                    # degrees (~110 m x 75 m at 47.7N)
    slope_unit: str = "fraction"
    habitat_property: str = "EUNISGen"
    supersample: int = 4
    out_of_range: str = "nearest"


def _raster_bounds(path) -> Tuple[float, float, float, float]:
    with rasterio.open(path) as ds:
        if ds.crs and ds.crs.to_epsg() not in (4326, None):
            from rasterio.warp import transform_bounds
            return transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        return tuple(ds.bounds)


def intersect_bounds(*bounds):
    l = max(b[0] for b in bounds); b_ = max(b[1] for b in bounds)
    r = min(b[2] for b in bounds); t = min(b[3] for b in bounds)
    if r <= l or t <= b_:
        raise ValueError("layers do not overlap")
    return (l, b_, r, t)


def build_hsi(dem: str | Path, slope: str | Path, habitat_geojson: str | Path, out_dir: str | Path,
              cfg: BuildConfig = BuildConfig(), hsi_ttl: Optional[str | Path] = None,
              write_rdf: bool = True) -> Dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = H.HSIModel.from_file(hsi_ttl)
    feats = load_geojson_features(habitat_geojson)
    if cfg.bounds is None:
        from shapely.geometry import shape
        hb = np.array([shape(f["geometry"]).bounds for f in feats if f.get("geometry")])
        hab_bounds = (hb[:, 0].min(), hb[:, 1].min(), hb[:, 2].max(), hb[:, 3].max())
        bounds = intersect_bounds(_raster_bounds(dem), _raster_bounds(slope), hab_bounds)
    else:
        bounds = cfg.bounds
    grid = ReferenceGrid.from_bounds(*bounds, res=cfg.resolution)

    elev = resample_to_grid(dem, grid)
    slope_pct = slope_to_percent(resample_to_grid(slope, grid), cfg.slope_unit)
    cov: CategoricalCoverage = rasterize_categorical(feats, grid, cfg.habitat_property,
                                                     supersample=cfg.supersample)
    hab_score = cov.weighted_score(model[H.HABITAT].classes)
    scores = model.score({H.ELEVATION: elev, H.SLOPE: slope_pct}, habitat=hab_score,
                         out_of_range=cfg.out_of_range)

    bands = [elev, slope_pct, scores[H.ELEVATION], scores[H.SLOPE], scores[H.HABITAT],
             scores["total"], scores["hsi"]]
    tif = out_dir / "hsi.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=grid.width, height=grid.height, count=len(bands),
                       dtype="float32", crs=grid.crs, transform=grid.transform, nodata=np.nan,
                       compress="deflate") as dst:
        for i, (b, name) in enumerate(zip(bands, BAND_NAMES), start=1):
            dst.write(b.astype("float32"), i)
            dst.set_band_description(i, name)

    n_triples = None
    if write_rdf:
        n_triples = write_ntriples(
            out_dir / "cells.nt.gz", grid,
            numeric={ns.ELEVATION: elev, ns.SLOPE: slope_pct,
                     ns.ELEVATION_WEIGHT: scores[H.ELEVATION], ns.SLOPE_WEIGHT: scores[H.SLOPE],
                     ns.HABITAT_WEIGHT: scores[H.HABITAT], ns.TOTAL_WEIGHT: scores["total"],
                     ns.HSI_NORMALISED: scores["hsi"]},
            codes={ns.HABITAT_CODE: cov.dominant()}, cover=cov)

    def cov_frac(a):
        return float(np.isfinite(a).mean())

    summary = {
        "grid": {"bounds": grid.bounds, "resolution_deg": cfg.resolution, "shape": grid.shape,
                 "cells": grid.width * grid.height},
        "config": asdict(cfg),
        "coverage": {"elevation": cov_frac(elev), "slope": cov_frac(slope_pct),
                     "habitat": cov_frac(hab_score), "total": cov_frac(scores["total"])},
        "habitat_classes": cov.classes,
        "hsi_stats": {k: (float(np.nanmin(v)), float(np.nanmean(v)), float(np.nanmax(v)))
                      for k, v in scores.items() if np.isfinite(v).any()},
        "triples": n_triples,
        "thesaurus_issues": model.validate(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def load_hsi_surface(tif: str | Path, band: str = "hsi"):
    from .simulation import SuitabilitySurface
    with rasterio.open(tif) as ds:
        idx = list(ds.descriptions).index(band) + 1
        arr = ds.read(idx).astype("float64")
        grid = ReferenceGrid.from_raster(tif)
    return SuitabilitySurface(arr, grid)
