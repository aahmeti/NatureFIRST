import numpy as np
import pytest

from nfkg.grid import ReferenceGrid
from nfkg.simulation import (COS_TURN, MovementModel, SuitabilitySurface, direction_probabilities,
                             simulate)

LAT0 = 47.8


def _ramp(axis="east", res=0.005, size=0.4):
    g = ReferenceGrid.from_bounds(24.6, LAT0 - size / 2, 24.6 + size, LAT0 + size / 2, res=res)
    xs, ys = g.mesh()
    if axis == "east":
        v = (xs - g.left) / (g.right - g.left)
    elif axis == "north":
        v = (ys - g.bottom) / (g.top - g.bottom)
    else:
        v = np.full(g.shape, 0.5)
    return SuitabilitySurface(v, g)


def test_surface_bilinear_and_outside_nan():
    s = _ramp("east")
    g = s.grid
    xs, ys = g.centers()
    assert s(xs[10], ys[5]) == pytest.approx(s.values[5, 10])
    mid = s((xs[10] + xs[11]) / 2, ys[5])
    assert mid == pytest.approx((s.values[5, 10] + s.values[5, 11]) / 2)
    assert np.isnan(s(g.left - 0.1, ys[0]))


def test_gradient_orientation():
    """Regression for the swapped dx/dy bug of the original implementation."""
    gx, gy = _ramp("east").gradient()
    assert np.all(gx > 0) and np.allclose(gy, 0)
    gx, gy = _ramp("north").gradient()
    assert np.allclose(gx, 0) and np.all(gy > 0)


def test_probabilities_sum_to_one_and_uniform_when_flat():
    m = MovementModel(mode="softmax", beta=10)
    ds = np.zeros((4, 8))
    valid = np.ones((4, 8), bool)
    p = direction_probabilities(ds, valid, np.zeros(4, int), m)
    assert np.allclose(p.sum(1), 1) and np.allclose(p, 1 / 9)
    m2 = MovementModel(mode="linear", alpha=1, c=5)
    p2 = direction_probabilities(ds, valid, np.zeros(4, int), m2)
    assert np.allclose(p2, 1 / 9)


def test_probabilities_depend_on_gradient_magnitude():
    """Regression: the original min-shift normalisation was magnitude invariant."""
    m = MovementModel(mode="softmax", beta=10)
    valid = np.ones((2, 8), bool)
    ds = np.zeros((2, 8))
    ds[0, 2] = 1e-9      # tiny improvement to the east
    ds[1, 2] = 0.2       # large improvement to the east
    p = direction_probabilities(ds, valid, np.zeros(2, int), m)
    assert p[0, 3] == pytest.approx(1 / 9, rel=1e-6)
    assert p[1, 3] > 0.3


def test_invalid_moves_get_zero_and_trapped_agent_stays():
    m = MovementModel()
    valid = np.ones((2, 8), bool)
    valid[0, :4] = False
    valid[1, :] = False
    p = direction_probabilities(np.zeros((2, 8)), valid, np.zeros(2, int), m)
    assert np.all(p[0, 1:5] == 0)
    assert p[1, 0] == 1.0
    m0 = MovementModel(stay_weight=0.0)
    p0 = direction_probabilities(np.zeros((1, 8)), np.zeros((1, 8), bool), np.zeros(1, int), m0)
    assert p0[0, 0] == 1.0


def test_linear_mode_matches_paper_formula():
    m = MovementModel(mode="linear", alpha=0.5, c=10, stay_weight=1.0)
    ds = np.array([[0.1, 0, 0, 0, -0.1, 0, 0, 0]])  # N better, S worse
    p = direction_probabilities(ds, np.ones((1, 8), bool), np.zeros(1, int), m)
    w = np.array([0.5, 1.5, .5, .5, .5, 0.0, .5, .5, .5])  # max(0, 0.5 - 1) = 0 for S
    assert np.allclose(p[0], w / w.sum())


def test_persistence_prefers_previous_direction():
    m = MovementModel(beta=0, persistence=2.0)
    prev = np.array([3])  # last moved east
    p = direction_probabilities(np.zeros((1, 8)), np.ones((1, 8), bool), prev, m)
    assert p[0, 3] == p[0].max() and p[0, 7] == p[0, 1:].min()
    assert COS_TURN[3, 7] == pytest.approx(-1)


def test_bias_moves_agents_uphill_vs_null():
    s = _ramp("east")
    start = (24.8, LAT0)
    m = MovementModel(speed_kmh=1.0, dt_min=5, beta=200)
    res = simulate(s, start, m, hours=[4], n_agents=2000, seed=1)
    null = simulate(s, start, m.null(), hours=[4], n_agents=2000, seed=1)
    lon_b, lat_b = res.positions[4.0]
    lon_n, lat_n = null.positions[4.0]
    assert lon_b.mean() > start[0] + 0.01            # moved east
    assert abs(lon_n.mean() - start[0]) < 0.005      # null: no drift
    assert abs(lat_b.mean() - LAT0) < 0.005          # no spurious north/south drift
    assert res.summary(s)[4.0]["mean_hsi"] > null.summary(s)[4.0]["mean_hsi"]


def test_agents_never_leave_grid_or_enter_nodata():
    s = _ramp("flat", size=0.05)
    v = s.values.copy()
    v[:, : v.shape[1] // 2] = np.nan            # western half is nodata
    s = SuitabilitySurface(v, s.grid)
    xs, ys = s.grid.centers()
    start = (xs[-3], ys[len(ys) // 2])
    res = simulate(s, start, MovementModel(speed_kmh=3.0), hours=[2], n_agents=500, seed=3)
    lon, lat = res.positions[2.0]
    g = s.grid
    assert np.all((lon >= g.left) & (lon <= g.right) & (lat >= g.bottom) & (lat <= g.top))
    assert np.isfinite(s(lon, lat)).all()


def test_seed_reproducibility_and_step_length():
    s = _ramp("flat")
    m = MovementModel(speed_kmh=0.6, dt_min=10, stay_weight=0.0)
    a = simulate(s, (24.8, LAT0), m, hours=[1], n_agents=50, seed=7, record_tracks=3)
    b = simulate(s, (24.8, LAT0), m, hours=[1], n_agents=50, seed=7)
    assert np.array_equal(a.positions[1.0][0], b.positions[1.0][0])
    # every step is exactly 100 m
    from nfkg.grid import haversine_m
    t = a.tracks[0]
    d = haversine_m(t[:-1, 0], t[:-1, 1], t[1:, 0], t[1:, 1])
    assert np.allclose(d, 100.0, rtol=2e-3)
    assert a.tracks.shape == (3, 7, 2)


def test_occupancy_is_a_distribution():
    s = _ramp("east")
    xs, ys = s.grid.centers()
    start = (xs[12], ys[30])
    res = simulate(s, start, MovementModel(), hours=[0, 1], n_agents=300, seed=0)
    occ0 = res.occupancy(s.grid, 0.0)
    assert occ0.sum() == pytest.approx(1.0) and occ0.max() == 1.0
    r, c = s.grid.rowcol(*start)
    assert occ0[int(r), int(c)] == 1.0  # row 0 = north orientation is consistent
    assert res.occupancy(s.grid, 1.0).sum() == pytest.approx(1.0)
