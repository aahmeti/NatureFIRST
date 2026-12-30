import numpy as np
import pytest

from nfkg.grid import ReferenceGrid
from nfkg.hsi import dimension_contributions
from nfkg.plotting import plot_hsi_decomposition


def _bands(rng, shape=(20, 30)):
    w_e = rng.choice([0.75, 0.8, 1.0], size=shape)
    w_s = rng.choice([0.6, 0.7], size=shape)
    w_h = rng.uniform(0.05, 0.85, size=shape)
    w_h[:3, :] = np.nan                      # outside the habitat map
    b = {"S_elevation": 0.1 * w_e, "S_slope": 0.1 * w_s, "S_habitat": 0.6 * w_h}
    b["hsi"] = (b["S_elevation"] + b["S_slope"] + b["S_habitat"]) / 0.8
    return b


def test_contributions_reflect_weights_and_spread():
    b = _bands(np.random.default_rng(0))
    W = {"S_elevation": 0.1, "S_slope": 0.1, "S_habitat": 0.6}
    c = dimension_contributions(b, W)
    assert c["S_habitat"]["weight_share"] == pytest.approx(0.75)
    assert c["S_elevation"]["weight_share"] == pytest.approx(0.125)
    # habitat has the largest weight and the widest class-weight range -> dominates
    assert c["S_habitat"]["sd_contribution"] > 5 * c["S_elevation"]["sd_contribution"]
    assert c["S_habitat"]["r_with_hsi"] > 0.95


def test_contributions_ignore_incomplete_cells_and_constant_layers():
    b = _bands(np.random.default_rng(1))
    b["S_slope"] = np.full_like(b["S_slope"], 0.07)   # constant -> r undefined, sd 0
    W = {"S_elevation": 0.1, "S_slope": 0.1, "S_habitat": 0.6}
    c = dimension_contributions(b, W)
    assert c["S_slope"]["sd_contribution"] == pytest.approx(0, abs=1e-12)
    assert np.isnan(c["S_slope"]["r_with_hsi"])
    with pytest.raises(ValueError):
        dimension_contributions({k: np.full((2, 2), np.nan) for k in W}, W)


def test_decomposition_figure_is_written(tmp_path):
    b = _bands(np.random.default_rng(2))
    g = ReferenceGrid.from_bounds(24.6, 47.6, 24.66, 47.64, res=0.002)
    out = plot_hsi_decomposition(b, g, {"S_elevation": 0.1, "S_slope": 0.1, "S_habitat": 0.6},
                                 tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 10_000
