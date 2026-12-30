"""End-to-end: the HSI the KG computes with SPARQL equals the one the pipeline writes."""
import gzip
import json

import numpy as np
import pytest
from rdflib import Graph

from nfkg import hsi as H
from nfkg import namespaces as ns
from nfkg.pipeline import BuildConfig, build_hsi


def _poly(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def test_kg_sparql_reproduces_pipeline_scores(tmp_path, write_raster, hsi_model):
    left, top, res = 24.60, 47.66, 0.001
    dem = write_raster(np.linspace(600, 1800, 60 * 100).reshape(60, 100), left, top, res)
    slope = write_raster(np.full((60, 100), 0.3), left, top, res)       # ratio -> 30 %
    # Boundaries deliberately cut through cells of the 0.01 deg grid -> mixed cells.
    feats = [
        {"type": "Feature", "properties": {"EUNISGen": "G3.1"}, "geometry": _poly(24.600, 47.600, 24.6537, 47.660)},
        {"type": "Feature", "properties": {"EUNISGen": "E2.2"}, "geometry": _poly(24.6537, 47.600, 24.700, 47.6312)},
        {"type": "Feature", "properties": {"EUNISGen": "J2"}, "geometry": _poly(24.6537, 47.6312, 24.700, 47.660)},
    ]
    hab = tmp_path / "hab.geojson"
    hab.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    out = tmp_path / "build"
    build_hsi(dem, slope, hab, out, BuildConfig(resolution=0.01))
    g = Graph()
    with gzip.open(out / "cells.nt.gz", "rt") as fh:
        g.parse(data=fh.read(), format="nt")

    kg = H.sparql_scores(g, hsi_model.graph)
    written = {s: float(o) for s, o in g.subject_objects(ns.HABITAT_WEIGHT)}
    computed = {s: float(o) for s, o in kg.subject_objects(ns.HABITAT_WEIGHT)}
    assert written and computed.keys() == written.keys()
    for s, v in written.items():
        assert computed[s] == pytest.approx(v, abs=1e-6), s
    totals_written = {s: float(o) for s, o in g.subject_objects(ns.TOTAL_WEIGHT)}
    for s, o in kg.subject_objects(ns.TOTAL_WEIGHT):
        assert float(o) == pytest.approx(totals_written[s], abs=1e-6)

    # the grid really contains mixed cells, where the dominant code alone would differ
    w = hsi_model[H.HABITAT]
    n_mixed = sum(1 for s, code in g.subject_objects(ns.HABITAT_CODE)
                  if abs(w.classes[str(code)] * w.weight - written[s]) > 1e-6)
    assert n_mixed >= 5
