import numpy as np
import pytest

from nfkg.grid import ReferenceGrid, haversine_m


def test_from_bounds_shape_and_transform():
    g = ReferenceGrid.from_bounds(24.0, 47.0, 24.3, 47.2, res=0.1)
    assert g.shape == (2, 3)  # no 2.9999 -> 3 off-by-one
    assert g.bounds == pytest.approx((24.0, 47.0, 24.3, 47.2))
    assert g.transform @ (0, 0) == pytest.approx((24.0, 47.2))


def test_invalid_bounds():
    with pytest.raises(ValueError):
        ReferenceGrid.from_bounds(1, 1, 0, 2, 0.1)
    with pytest.raises(ValueError):
        ReferenceGrid.from_bounds(0, 0, 1, 1, 0)


def test_centers_and_rowcol_roundtrip():
    g = ReferenceGrid.from_bounds(10, 40, 11, 41, res=0.25)
    xs, ys = g.centers()
    assert xs[0] == pytest.approx(10.125) and ys[0] == pytest.approx(40.875)  # row 0 is north
    r, c = g.rowcol(xs[2], ys[3])
    assert (int(r), int(c)) == (3, 2)
    r, c = g.rowcol(9.0, 40.5)
    assert (int(r), int(c)) == (-1, -1)


def test_cell_iris_unique_and_stable():
    g = ReferenceGrid.from_bounds(22.6, 46.9, 25.2, 48.2, res=0.001)
    iris = {g.cell_iri(r, c) for r in range(0, g.height, 97) for c in range(0, g.width, 89)}
    # neighbours must not collide either
    neigh = {g.cell_iri(10, c) for c in range(50)}
    assert len(neigh) == 50
    assert len(iris) == len(range(0, g.height, 97)) * len(range(0, g.width, 89))
    assert g.cell_iri(5, 7) == g.cell_iri(5, 7)
    assert g.iri_decimals == 4


def test_same_iri_for_same_cell_regardless_of_layer():
    """The core of the overlap fix: every layer on one grid -> identical IRIs."""
    g = ReferenceGrid.from_bounds(24.6, 47.6, 25.1, 48.0, res=0.01)
    a = [g.cell_iri(r, c) for r, c in g.iter_cells(np.ones(g.shape, bool))]
    b = [g.cell_iri(r, c) for r, c in g.iter_cells()]
    assert a == b


def test_cell_size_m_latitude_dependence():
    g = ReferenceGrid.from_bounds(0, 0, 1, 60, res=1.0)
    dx, dy = g.cell_size_m()
    assert dy == pytest.approx(111_195, rel=1e-3)
    assert dx[-1] > dx[0]  # rows go north -> south: equator row is wider
    assert dx[0] == pytest.approx(111_195 * np.cos(np.radians(59.5)), rel=1e-3)


def test_haversine_known_distance():
    # one degree of latitude
    assert haversine_m(0, 0, 0, 1) == pytest.approx(111_195, rel=1e-3)
    # Vienna -> Bucharest ~ 855 km
    assert haversine_m(16.3738, 48.2082, 26.1025, 44.4268) / 1000 == pytest.approx(855, rel=0.02)
    assert haversine_m(5, 5, 5, 5) == 0
