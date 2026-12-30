import gzip

import numpy as np
from rdflib import Graph, Literal
from rdflib.namespace import XSD

from nfkg import namespaces as ns
from nfkg.grid import ReferenceGrid
from nfkg.rdf_export import grid_to_graph, write_ntriples


def _sample():
    g = ReferenceGrid.from_bounds(24.0, 47.0, 24.03, 47.02, res=0.01)
    elev = np.arange(6, dtype=float).reshape(2, 3) * 100
    elev[1, 2] = np.nan
    codes = np.array([["G3.1", None, "E2"], ["J2", "H5", None]], dtype=object)
    return g, elev, codes


def test_graph_and_ntriples_are_isomorphic(tmp_path):
    g, elev, codes = _sample()
    a = grid_to_graph(g, {ns.ELEVATION: elev}, {ns.HABITAT_CODE: codes}, wkt=True)
    n = write_ntriples(tmp_path / "x.nt.gz", g, {ns.ELEVATION: elev}, {ns.HABITAT_CODE: codes}, wkt=True)
    b = Graph()
    with gzip.open(tmp_path / "x.nt.gz", "rt") as fh:
        b.parse(data=fh.read(), format="nt")
    assert len(a) == len(b) == n
    assert a.isomorphic(b)


def test_cells_without_any_value_are_skipped_and_values_typed():
    g, elev, codes = _sample()
    gr = grid_to_graph(g, {ns.ELEVATION: elev}, {ns.HABITAT_CODE: codes})
    subjects = set(gr.subjects(ns.GN.latitude))
    assert len(subjects) == 5  # cell (1,2) has neither an elevation nor a code -> skipped
    s = g.cell_iri(0, 0)
    assert gr.value(s, ns.ELEVATION) == Literal(0.0, datatype=XSD.double)
    assert gr.value(s, ns.HABITAT_CODE) == Literal("G3.1")
    assert gr.value(g.cell_iri(1, 2), ns.ELEVATION) is None


def test_one_value_per_cell_and_predicate():
    """Regression for IRI collisions: no subject may carry two elevations."""
    g = ReferenceGrid.from_bounds(22.6, 46.9, 22.7, 47.0, res=0.001)
    elev = np.random.default_rng(0).uniform(0, 2000, g.shape)
    gr = grid_to_graph(g, {ns.ELEVATION: elev})
    from collections import Counter
    cnt = Counter(s for s in gr.subjects(ns.ELEVATION))
    assert max(cnt.values()) == 1 and len(cnt) == g.width * g.height


def test_cover_nodes_written_and_streamed_identically(tmp_path):
    from nfkg.layers import CategoricalCoverage
    g = ReferenceGrid.from_bounds(24.0, 47.0, 24.02, 47.01, res=0.01)
    frac = np.zeros((2, 1, 2), dtype="float32")
    frac[:, 0, 0] = [0.625, 0.375]                       # mixed cell
    cov = CategoricalCoverage(["G3", "E2"], frac)        # cell (0,1) uncovered -> skipped
    a = grid_to_graph(g, {}, cover=cov)
    n = write_ntriples(tmp_path / "c.nt.gz", g, {}, cover=cov)
    b = Graph()
    with gzip.open(tmp_path / "c.nt.gz", "rt") as fh:
        b.parse(data=fh.read(), format="nt")
    assert len(a) == len(b) == n and a.isomorphic(b)
    s = g.cell_iri(0, 0)
    got = {str(a.value(o, ns.HABITAT_CLASS)): float(a.value(o, ns.COVER_FRACTION))
           for o in a.objects(s, ns.HABITAT_COVER)}
    assert got == {"G3": 0.625, "E2": 0.375}
    assert a.value(g.cell_iri(0, 1), ns.GN.latitude) is None
