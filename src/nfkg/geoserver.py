"""Minimal OGC WCS/WFS client for the GeoServer hosting the map layers.

Credentials are read from the environment (``GEOSERVER_USER`` /
``GEOSERVER_PASSWORD``) or a ``.env`` file -- never from source code. The old
scripts embedded passwords for GeoServer, PoolParty and MarkLogic in plain text;
those credentials must be considered compromised and rotated.

Downloads are cached on disk so that the pipeline can be re-run (and the
paper's results reproduced) without network access.

Fixes w.r.t. the original code: WCS 2.0 ``SUBSET`` must be repeated once per
axis; a Python ``dict`` with two ``"SUBSET"`` keys silently kept only the last
one (latitude), so the longitude subset was never applied. WFS paging is
handled so that large habitat layers are not truncated by ``maxFeatures``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import requests

DEFAULT_URL = os.environ.get("GEOSERVER_URL", "https://geoserver.sensingclues.org/geoserver/ows")


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class GeoServerClient:
    def __init__(self, url: str = DEFAULT_URL, user: Optional[str] = None,
                 password: Optional[str] = None, cache_dir: str | Path = "data/cache",
                 timeout: float = 120.0, session: Optional[requests.Session] = None):
        _load_dotenv()
        self.url = url
        self.session = session or requests.Session()
        user = user or os.environ.get("GEOSERVER_USER")
        password = password or os.environ.get("GEOSERVER_PASSWORD")
        if user and password:
            self.session.auth = (user, password)
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout

    # ------------------------------------------------------------------ WCS
    @staticmethod
    def coverage_params(coverage_id: str, bbox: Optional[Tuple[float, float, float, float]] = None,
                        crs: str = "EPSG:4326", axis_labels: Tuple[str, str] = ("Long", "Lat"),
                        fmt: str = "image/tiff") -> List[Tuple[str, str]]:
        """Query parameters as a *list of pairs* so that SUBSET can repeat."""
        p = [("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"),
             ("COVERAGEID", coverage_id), ("FORMAT", fmt)]
        if bbox is not None:
            left, bottom, right, top = bbox
            p += [("SUBSET", f"{axis_labels[0]}({left},{right})"),
                  ("SUBSET", f"{axis_labels[1]}({bottom},{top})")]
        if crs:
            p += [("SUBSETTINGCRS", f"http://www.opengis.net/def/crs/EPSG/0/{crs.split(':')[-1]}")]
        return p

    def get_coverage(self, coverage_id: str, bbox=None, crs: str = "EPSG:4326",
                     axis_labels: Tuple[str, str] = ("Long", "Lat"), refresh: bool = False) -> Path:
        out = self.cache_dir / (coverage_id.replace(":", "__") + ".tif")
        if out.exists() and not refresh:
            return out
        r = self.session.get(self.url, params=self.coverage_params(coverage_id, bbox, crs, axis_labels),
                             timeout=self.timeout)
        r.raise_for_status()
        if r.content[:4] not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            raise RuntimeError(f"GeoServer did not return a GeoTIFF for {coverage_id}: {r.text[:300]}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        return out

    # ------------------------------------------------------------------ WFS
    def get_features(self, type_name: str, bbox: Optional[Sequence[float]] = None,
                     srs: str = "EPSG:4326", page_size: int = 5000, refresh: bool = False) -> Path:
        out = self.cache_dir / (type_name.replace(":", "__") + ".geojson")
        if out.exists() and not refresh:
            return out
        features, start = [], 0
        while True:
            params = [("SERVICE", "WFS"), ("VERSION", "2.0.0"), ("REQUEST", "GetFeature"),
                      ("TYPENAMES", type_name), ("OUTPUTFORMAT", "application/json"),
                      ("SRSNAME", srs), ("COUNT", str(page_size)), ("STARTINDEX", str(start))]
            if bbox is not None:
                # WFS 2.0 + EPSG:4326 URN uses lat/lon axis order; the CRS suffix
                # with the http URI form keeps lon/lat (x/y) order in GeoServer.
                params.append(("BBOX", ",".join(map(str, bbox)) + f",http://www.opengis.net/def/crs/EPSG/0/{srs.split(':')[-1]}"))
            r = self.session.get(self.url, params=params, timeout=self.timeout)
            r.raise_for_status()
            page = r.json().get("features", [])
            features += page
            if len(page) < page_size:
                break
            start += page_size
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        return out
