"""A single reference grid shared by every map layer.

Why this module exists
----------------------
The original scripts sampled every map layer on its *own* grid
(``gridsize`` steps between that layer's bounds) and then merged the graphs by
rounding the coordinates into the subject IRI
(``Location_<lat rounded>_<lon rounded>``). Because the DEM, slope and habitat
layers have different extents, their sample points never coincide, so:

* most cells of one layer have no partner in the other layer (on the archived
  Maramures run only 47 of 4 627 habitat cells matched a slope cell);
* when the grid step is finer than the rounding, several samples collapse onto
  one IRI and the SPARQL ``SUM`` multiplies weights (cartesian product);
* when it is coarser, neighbouring layers round to *different* IRIs.

Here every layer is resampled onto one :class:`ReferenceGrid` instead. A cell is
identified by its (row, col) index and its IRI is derived from its centre,
with enough decimals to be unique at the grid resolution. Merging the per-layer
graphs is then an exact join by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
from affine import Affine
from rdflib import URIRef

from .namespaces import INST

EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True)
class ReferenceGrid:
    """A north-up regular grid in a geographic CRS (default WGS84)."""

    left: float
    top: float
    res_x: float
    res_y: float
    width: int
    height: int
    crs: str = "EPSG:4326"

    # ------------------------------------------------------------------ build
    @classmethod
    def from_bounds(cls, left: float, bottom: float, right: float, top: float,
                    res: float | Tuple[float, float], crs: str = "EPSG:4326") -> "ReferenceGrid":
        if right <= left or top <= bottom:
            raise ValueError(f"invalid bounds: {(left, bottom, right, top)}")
        rx, ry = (res, res) if np.isscalar(res) else res
        if rx <= 0 or ry <= 0:
            raise ValueError("resolution must be positive")
        # round() guards against 0.3/0.1 = 2.9999999 style float artefacts
        width = int(math.ceil(round((right - left) / rx, 9)))
        height = int(math.ceil(round((top - bottom) / ry, 9)))
        return cls(left=float(left), top=float(top), res_x=float(rx), res_y=float(ry),
                   width=width, height=height, crs=crs)

    @classmethod
    def from_raster(cls, path) -> "ReferenceGrid":
        """Adopt the grid of an existing (north-up) raster."""
        import rasterio
        with rasterio.open(path) as ds:
            t = ds.transform
            if t.b != 0 or t.d != 0 or t.e >= 0:
                raise ValueError("only north-up, non-rotated rasters are supported")
            return cls(left=t.c, top=t.f, res_x=t.a, res_y=-t.e,
                       width=ds.width, height=ds.height, crs=ds.crs.to_string())

    # ------------------------------------------------------------- geometry
    @property
    def shape(self) -> Tuple[int, int]:
        return (self.height, self.width)

    @property
    def right(self) -> float:
        return self.left + self.width * self.res_x

    @property
    def bottom(self) -> float:
        return self.top - self.height * self.res_y

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (self.left, self.bottom, self.right, self.top)

    @property
    def transform(self) -> Affine:
        return Affine(self.res_x, 0.0, self.left, 0.0, -self.res_y, self.top)

    def centers(self) -> Tuple[np.ndarray, np.ndarray]:
        """1-D arrays of cell-centre x (lon) per column and y (lat) per row."""
        xs = self.left + (np.arange(self.width) + 0.5) * self.res_x
        ys = self.top - (np.arange(self.height) + 0.5) * self.res_y
        return xs, ys

    def mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = self.centers()
        return np.meshgrid(xs, ys)

    def rowcol(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Row/col indices of the cells containing (x, y); -1 when outside."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        col = np.floor((x - self.left) / self.res_x).astype(int)
        row = np.floor((self.top - y) / self.res_y).astype(int)
        inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return np.where(inside, row, -1), np.where(inside, col, -1)

    def cell_size_m(self) -> Tuple[np.ndarray, float]:
        """Cell width per row (m, varies with latitude) and cell height (m)."""
        if not self.crs.upper().endswith("4326"):
            return np.full(self.height, self.res_x), self.res_y
        _, ys = self.centers()
        k = math.pi / 180 * EARTH_RADIUS_M
        return self.res_x * k * np.cos(np.radians(ys)), self.res_y * k

    # ----------------------------------------------------------------- IRIs
    @property
    def iri_decimals(self) -> int:
        """Decimals needed so that neighbouring cell centres never collide."""
        r = min(self.res_x, self.res_y)
        return max(0, int(math.ceil(-math.log10(r)))) + 1

    def cell_iri(self, row: int, col: int, base: str = str(INST)) -> URIRef:
        xs = self.left + (col + 0.5) * self.res_x
        ys = self.top - (row + 0.5) * self.res_y
        d = self.iri_decimals
        return URIRef(f"{base}Location_{ys:.{d}f}_{xs:.{d}f}")

    def iter_cells(self, mask: np.ndarray | None = None) -> Iterator[Tuple[int, int]]:
        if mask is None:
            for r in range(self.height):
                for c in range(self.width):
                    yield r, c
        else:
            rows, cols = np.nonzero(mask)
            yield from zip(rows.tolist(), cols.tolist())


def haversine_m(lon1, lat1, lon2, lat2):
    """Great-circle distance in metres (vectorised).

    Note: the original ``Geoserver.euclidean_distance`` was in fact a haversine
    and was called with inconsistent (lat, lon) / (lon, lat) argument orders.
    This function takes **lon first** everywhere, like GeoJSON/WKT.
    """
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
