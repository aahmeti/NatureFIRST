"""Bring heterogeneous map layers onto one :class:`~nfkg.grid.ReferenceGrid`.

* Continuous rasters (DEM, slope, distance maps) are *warped* with GDAL
  (``rasterio.warp.reproject``), honouring nodata, CRS and resolution
  differences. Bilinear resampling is used when up-sampling and ``average``
  when the reference grid is coarser than the source (area-weighted mean
  instead of picking a single pixel as the old point sampling did).
* Categorical vector layers (EUNIS habitat polygons from WFS) are rasterised
  at a super-sampled resolution, from which the *fractional cover* of every
  habitat class in every cell is computed. The old code used the first vertex
  of every polygon as its location, which ignored the polygon area entirely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from shapely.geometry import shape

from .grid import ReferenceGrid

#: Values below this are treated as nodata even when the file declares none
#: (GeoServer exports used float32 min, -3.4e38, without a nodata tag).
NODATA_FLOOR = -1e30


# --------------------------------------------------------------------------- #
# Continuous rasters
# --------------------------------------------------------------------------- #
def _read_masked(ds, band: int = 1) -> np.ndarray:
    arr = ds.read(band).astype("float64")
    if ds.nodata is not None and not np.isnan(ds.nodata):
        arr[arr == ds.nodata] = np.nan
    arr[~np.isfinite(arr) | (arr < NODATA_FLOOR)] = np.nan
    return arr


def resample_to_grid(src, grid: ReferenceGrid, band: int = 1,
                     resampling: Optional[str] = None) -> np.ndarray:
    """Warp raster ``src`` (path or open dataset) onto ``grid``.

    Returns a float64 array of ``grid.shape`` with NaN where there is no data.
    ``resampling`` defaults to ``average`` when down-sampling and ``bilinear``
    otherwise.
    """
    own = isinstance(src, (str, bytes)) or hasattr(src, "__fspath__")
    ds = rasterio.open(src) if own else src
    try:
        data = _read_masked(ds, band)
        if resampling is None:
            src_res = min(abs(ds.transform.a), abs(ds.transform.e))
            resampling = "average" if min(grid.res_x, grid.res_y) > 1.5 * src_res else "bilinear"
        out = np.full(grid.shape, np.nan, dtype="float64")
        reproject(source=data, destination=out,
                  src_transform=ds.transform, src_crs=ds.crs, src_nodata=np.nan,
                  dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
                  resampling=Resampling[resampling])
        return out
    finally:
        if own:
            ds.close()


def sample_points(src, xs: Sequence[float], ys: Sequence[float], points_crs: str = "EPSG:4326",
                  band: int = 1) -> np.ndarray:
    """Sample a raster at point locations given as (x=lon, y=lat).

    Fixes two bugs of the original ``get_coordinate_feature``/``convert_coordinates``:
    the pyproj transformer is created with ``always_xy=True`` (EPSG:4326 is
    lat/lon ordered otherwise) and nodata/sentinel values become NaN.
    """
    from pyproj import Transformer
    with rasterio.open(src) if isinstance(src, (str, bytes)) or hasattr(src, "__fspath__") else _nullctx(src) as ds:
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        if ds.crs and ds.crs.to_string() != points_crs:
            tr = Transformer.from_crs(points_crs, ds.crs, always_xy=True)
            xs, ys = tr.transform(xs, ys)
        vals = np.array([v[band - 1] for v in ds.sample(zip(xs, ys), masked=False)], dtype="float64")
        if ds.nodata is not None and not np.isnan(ds.nodata):
            vals[vals == ds.nodata] = np.nan
        # sample() returns 0/nodata for points outside: mask explicitly
        rows, cols = rasterio.transform.rowcol(ds.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        outside = (rows < 0) | (rows >= ds.height) | (cols < 0) | (cols >= ds.width)
        vals[outside | ~np.isfinite(vals) | (vals < NODATA_FLOOR)] = np.nan
        return vals


class _nullctx:
    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        return self.obj

    def __exit__(self, *exc):
        return False


def slope_to_percent(values: np.ndarray, unit: str) -> np.ndarray:
    """Convert slope values to percent rise (the unit of the HSI thresholds).

    The archived Maramures slope layer ranges 0-0.69, i.e. it is *not* in percent
    (the unit of the HSI ``Slope`` bins, 0-1 %, 1-20 %, ...). Without conversion
    virtually every cell falls into the 0-1 % bin, whose weight is 0.
    """
    v = np.asarray(values, dtype="float64")
    unit = unit.lower()
    if unit == "percent":
        return v
    if unit in ("fraction", "ratio", "rise_run"):
        return v * 100.0
    if unit == "degrees":
        return np.tan(np.radians(v)) * 100.0
    if unit == "radians":
        return np.tan(v) * 100.0
    raise ValueError(f"unknown slope unit {unit!r}")


def slope_from_dem(dem: np.ndarray, grid: ReferenceGrid) -> np.ndarray:
    """Slope in percent computed from an elevation array on ``grid``.

    Useful as an independent cross-check of the GeoServer slope layer (whose
    unit is undocumented). Uses central differences with metric cell sizes.
    """
    dx_m, dy_m = grid.cell_size_m()
    dz_drow, dz_dcol = np.gradient(dem)
    gx = dz_dcol / dx_m[:, None]
    gy = dz_drow / dy_m
    return np.hypot(gx, gy) * 100.0


# --------------------------------------------------------------------------- #
# Categorical vector layers
# --------------------------------------------------------------------------- #
_EUNIS_RE = re.compile(r"^\s*([A-J][0-9A-Z])")


def eunis_level2(code: Any) -> Optional[str]:
    """Normalise a EUNIS code of any level to its level-2 code ("G3.1" -> "G3").

    Returns ``None`` for unknown/missing codes such as ``"0"``. (The original
    code indexed ``value[0..3]`` and raised IndexError for 3-character codes.)
    """
    if code is None:
        return None
    m = _EUNIS_RE.match(str(code).upper())
    return m.group(1) if m else None


@dataclass
class CategoricalCoverage:
    """Fractional cover of each class in each grid cell."""

    classes: List[str]
    fractions: np.ndarray  # (n_classes, height, width), float32, sums to <= 1 per cell

    @property
    def covered(self) -> np.ndarray:
        return self.fractions.sum(axis=0)

    def dominant(self) -> np.ndarray:
        """Majority class per cell (object array, None where uncovered)."""
        out = np.full(self.fractions.shape[1:], None, dtype=object)
        if not self.classes:
            return out
        idx = self.fractions.argmax(axis=0)
        has = self.covered > 0
        lut = np.array(self.classes, dtype=object)
        out[has] = lut[idx[has]]
        return out

    def weighted_score(self, class_weight: Mapping[str, float]) -> np.ndarray:
        """Area-weighted mean of class weights; NaN where no weighted class."""
        num = np.zeros(self.fractions.shape[1:], dtype="float64")
        den = np.zeros_like(num)
        for k, c in enumerate(self.classes):
            w = class_weight.get(c)
            if w is None:
                continue
            num += self.fractions[k] * w
            den += self.fractions[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)


def rasterize_categorical(features: Iterable[Mapping[str, Any]], grid: ReferenceGrid,
                          prop: str, normalise: Callable[[Any], Optional[str]] = eunis_level2,
                          supersample: int = 4, all_touched: bool = False) -> CategoricalCoverage:
    """Rasterise GeoJSON-like polygon features into per-class cover fractions.

    Each cell is split into ``supersample**2`` sub-cells; the fraction of
    sub-cells whose centre falls in a polygon of class *k* approximates the
    area share of *k* in that cell. Features whose normalised class is ``None``
    are skipped. Features must be in ``grid.crs``.
    """
    if supersample < 1:
        raise ValueError("supersample must be >= 1")
    shapes: List[Tuple[Any, int]] = []
    classes: Dict[str, int] = {}
    for f in features:
        cls = normalise(f.get("properties", {}).get(prop))
        if cls is None or f.get("geometry") is None:
            continue
        k = classes.setdefault(cls, len(classes) + 1)
        shapes.append((shape(f["geometry"]), k))
    names = sorted(classes, key=classes.get)
    h, w = grid.shape
    if not shapes:
        return CategoricalCoverage(names, np.zeros((0, h, w), dtype="float32"))
    fine = grid.transform @ Affine.scale(1.0 / supersample)
    idx = rasterize(shapes, out_shape=(h * supersample, w * supersample), transform=fine,
                    fill=0, dtype="uint16", all_touched=all_touched)
    blocks = idx.reshape(h, supersample, w, supersample)
    frac = np.empty((len(names), h, w), dtype="float32")
    for i in range(len(names)):
        frac[i] = (blocks == i + 1).mean(axis=(1, 3))
    return CategoricalCoverage(names, frac)


def load_geojson_features(path) -> List[Dict[str, Any]]:
    """Features of a GeoJSON FeatureCollection (plain or gzip-compressed ``.gz``)."""
    import gzip
    import json
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return [f for f in data.get("features", []) if f.get("type") == "Feature"]
