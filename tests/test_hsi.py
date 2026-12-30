import numpy as np
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

from nfkg import hsi as H
from nfkg import namespaces as ns
from nfkg.grid import ReferenceGrid
from nfkg.rdf_export import grid_to_graph


# --------------------------------------------------------------- thesaurus
def test_thesaurus_dimensions_loaded(hsi_model):
    d = hsi_model.dimensions
    assert {H.ELEVATION, H.SLOPE, H.HABITAT, H.DIST_WATER, H.DIST_ROADS, H.DIST_SETTLEMENTS} <= set(d)
    assert d[H.HABITAT].weight == pytest.approx(0.60)
    assert d[H.ELEVATION].weight == pytest.approx(0.10)
    assert d[H.SLOPE].weight == pytest.approx(0.10)
    assert d[H.HABITAT].classes["G4"] == pytest.approx(0.85)
    assert d[H.HABITAT].classes["J4"] == 0.0
    assert len(d[H.ELEVATION].bins) == 5


def test_thesaurus_has_no_gaps_or_overlaps(hsi_model):
    assert hsi_model.validate() == []


def test_dimension_weights_sum(hsi_model):
    # Table 1 of the paper: 60+10+5+5+10+10 = 100 (Topography and Slope share 10)
    total = sum(d.weight for t, d in hsi_model.dimensions.items() if t != "Topography")
    assert total == pytest.approx(1.0)


# -------------------------------------------------------------- binning
def test_bin_boundaries_half_open(hsi_model):
    e = hsi_model[H.ELEVATION]
    v = np.array([0.0, 199.999, 200.0, 999.9, 1000.0, 1400.0, 2000.0])
    np.testing.assert_allclose(e.score_values(v), [0.2, 0.2, 0.5, 0.8, 1.0, 0.75, 0.75])


def test_boundary_value_matches_exactly_one_bin(hsi_model):
    """Regression: the old '>= min && <= max' filter matched 2 bins at 200 m."""
    e = hsi_model[H.ELEVATION]
    for boundary in (200.0, 400.0, 1000.0, 1400.0):
        hits = [b for b in e.bins if b.lower <= boundary < b.upper]
        assert len(hits) == 1


def test_out_of_range(hsi_model):
    e = hsi_model[H.ELEVATION]
    v = np.array([-5.0, 2135.0, np.nan])
    np.testing.assert_allclose(e.score_values(v, "nearest"), [0.2, 0.75, np.nan])
    assert np.isnan(e.score_values(v, "nan")).all()
    with pytest.raises(ValueError):
        e.score_values(v, "clip")


def test_slope_bins_are_percent(hsi_model):
    s = hsi_model[H.SLOPE]
    # Unconverted fractions (0-0.69 on Maramures) all land in the 0-1 % bin, so
    # the slope layer becomes a constant; in percent they spread over the bins.
    frac = np.array([0.05, 0.3, 0.65, 0.9])
    assert len(set(s.score_values(frac))) == 1
    pct = s.score_values(frac * 100)
    np.testing.assert_allclose(pct, [0.6, 0.7, 0.8, 0.6])


def test_habitat_codes(hsi_model):
    h = hsi_model[H.HABITAT]
    np.testing.assert_allclose(h.score_codes(["G3.1", "E2.3", "J2", "0", None]),
                               [0.8, 0.65, 0.05, np.nan, np.nan])


# ------------------------------------------------------------- combining
def test_score_combination_and_normalisation(hsi_model):
    elev = np.array([[1200.0, 300.0]])
    slope = np.array([[30.0, 5.0]])
    hab = np.array([["G4.6", "E2.3"]], dtype=object)
    s = hsi_model.score({H.ELEVATION: elev, H.SLOPE: slope}, habitat=hab)
    # cell 0: 0.1*1.0 + 0.1*0.7 + 0.6*0.85 = 0.68 ; normalised by 0.8
    assert s["total"][0, 0] == pytest.approx(0.68)
    assert s["hsi"][0, 0] == pytest.approx(0.68 / 0.8)
    # cell 1: 0.1*0.5 + 0.1*0.6 + 0.6*0.65 = 0.50
    assert s["total"][0, 1] == pytest.approx(0.50)
    assert np.nanmax(s["hsi"]) <= 1.0


def test_missing_required_layer_gives_nan(hsi_model):
    s = hsi_model.score({H.ELEVATION: np.array([500.0, 500.0])},
                        habitat=np.array([np.nan, 0.8]))
    assert np.isnan(s["total"][0])
    assert s["total"][1] == pytest.approx(0.1 * 0.8 + 0.6 * 0.8)
    s2 = hsi_model.score({H.ELEVATION: np.array([500.0])}, habitat=np.array([np.nan]),
                         required=[H.ELEVATION])
    assert s2["total"][0] == pytest.approx(0.08)


def test_from_graph_rejects_empty():
    with pytest.raises(ValueError):
        H.HSIModel.from_graph(Graph())


# ----------------------------------------------- SPARQL == NumPy (spec test)
def test_sparql_matches_numpy(hsi_model):
    rng = np.random.default_rng(42)
    g = ReferenceGrid.from_bounds(24.6, 47.6, 24.7, 47.66, res=0.01)
    elev = rng.uniform(-50, 2300, g.shape)
    elev[0, :5] = [0, 200, 400, 1000, 2000]            # exact boundaries
    slope = rng.uniform(0, 140, g.shape)
    slope[1, :3] = [1.0, 20.0, 60.0]
    codes = rng.choice(np.array(["G3.1", "E2.3", "F2.4", "J2", "H5", "G4.6", "C2.2"], dtype=object),
                       g.shape)
    cells = grid_to_graph(g, {ns.ELEVATION: elev, ns.SLOPE: slope}, {ns.HABITAT_CODE: codes})
    kg = H.sparql_scores(cells, hsi_model.graph)

    py = hsi_model.score({H.ELEVATION: elev, H.SLOPE: slope}, habitat=codes)
    for r, c in g.iter_cells():
        iri = g.cell_iri(r, c)
        for pred, key in [(ns.ELEVATION_WEIGHT, H.ELEVATION), (ns.SLOPE_WEIGHT, H.SLOPE),
                          (ns.HABITAT_WEIGHT, H.HABITAT), (ns.TOTAL_WEIGHT, "total")]:
            vals = [float(o) for o in kg.objects(iri, pred)]
            assert len(vals) == 1, f"{pred} has {len(vals)} values for {iri}"
            assert vals[0] == pytest.approx(py[key][r, c]), (pred, r, c)


# ------------------------------- SPARQL == NumPy on mixed (multi-class) cells
def _random_coverage(shape, rng):
    """Random cover fractions in sixteenths, several classes per cell, some uncovered."""
    from nfkg.layers import CategoricalCoverage
    classes = ["G3", "E2", "F2", "J2", "G4", "H5", "X9"]  # H5/X9 have no thesaurus weight
    counts = rng.multinomial(16, np.ones(len(classes) + 1) / (len(classes) + 1),
                             size=shape)               # last column = uncovered
    frac = np.moveaxis(counts[..., :-1], -1, 0).astype("float32") / 16
    frac[:, 0, 0] = 0                                  # one fully uncovered cell
    frac[:, 0, 1] = 0
    frac[classes.index("X9"), 0, 1] = 1.0              # one cell with only an unweighted class
    return CategoricalCoverage(classes, frac)


def test_sparql_matches_numpy_on_mixed_cells(hsi_model):
    rng = np.random.default_rng(7)
    g = ReferenceGrid.from_bounds(24.6, 47.6, 24.7, 47.66, res=0.01)
    elev = rng.uniform(0, 2000, g.shape)
    slope = rng.uniform(0, 100, g.shape)
    cov = _random_coverage(g.shape, rng)
    assert ((cov.fractions > 0).sum(0) > 1).mean() > 0.9   # the test is about mixed cells

    hab = cov.weighted_score(hsi_model[H.HABITAT].classes)
    py = hsi_model.score({H.ELEVATION: elev, H.SLOPE: slope}, habitat=hab)
    cells = grid_to_graph(g, {ns.ELEVATION: elev, ns.SLOPE: slope},
                          {ns.HABITAT_CODE: cov.dominant()}, cover=cov)
    kg = H.sparql_scores(cells, hsi_model.graph)

    n_mixed_differs = 0
    dom = cov.dominant()
    for r, c in g.iter_cells():
        iri = g.cell_iri(r, c)
        for pred, key in [(ns.HABITAT_WEIGHT, H.HABITAT), (ns.TOTAL_WEIGHT, "total")]:
            vals = [float(o) for o in kg.objects(iri, pred)]
            if np.isnan(py[key][r, c]):
                assert vals == [], (pred, r, c)        # no weighted class -> no score
            else:
                assert len(vals) == 1 and vals[0] == pytest.approx(py[key][r, c]), (pred, r, c)
        w_dom = hsi_model[H.HABITAT].classes.get(dom[r, c])
        if w_dom is not None and np.isfinite(hab[r, c]) and abs(w_dom - hab[r, c]) > 1e-6:
            n_mixed_differs += 1
    # sanity: on these cells the dominant-class score would have been wrong
    assert n_mixed_differs > 0.5 * g.width * g.height


def test_habitat_code_only_cells_still_scored(hsi_model):
    """Graphs without cover nodes (point data, older exports) fall back to gn:habitatCode."""
    g = ReferenceGrid.from_bounds(24.6, 47.6, 24.62, 47.61, res=0.01)
    codes = np.array([["G3.1", "J2"]], dtype=object)
    cells = grid_to_graph(g, {}, {ns.HABITAT_CODE: codes})
    kg = H.sparql_scores(cells, hsi_model.graph)
    for c, code in enumerate(["G3", "J2"]):
        (v,) = [float(o) for o in kg.objects(g.cell_iri(0, c), ns.HABITAT_WEIGHT)]
        assert v == pytest.approx(hsi_model[H.HABITAT].classes[code] * hsi_model[H.HABITAT].weight)
