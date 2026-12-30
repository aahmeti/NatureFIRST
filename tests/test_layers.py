import numpy as np
import pytest

from nfkg.grid import ReferenceGrid
from nfkg.layers import (eunis_level2, rasterize_categorical, resample_to_grid, sample_points,
                         slope_from_dem, slope_to_percent)


def _box(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


# ------------------------------------------------------------------ rasters
def test_resample_aligns_layers_with_different_extent_and_resolution(write_raster):
    """Two rasters with different bounds/resolution end up on the same cells."""
    # DEM: 0.01 deg, extent 24.0-24.4 / 47.6-48.0 ; value = 1000 + 100*col
    dem = 1000 + 100 * np.tile(np.arange(40), (40, 1))
    p_dem = write_raster(dem, 24.0, 48.0, 0.01)
    # slope: 0.005 deg, shifted extent 24.1-24.5 / 47.5-47.9 ; constant
    p_slope = write_raster(np.full((80, 80), 0.3), 24.1, 47.9, 0.005)

    g = ReferenceGrid.from_bounds(24.1, 47.6, 24.4, 47.9, res=0.02)
    a = resample_to_grid(p_dem, g)
    b = resample_to_grid(p_slope, g)
    assert a.shape == b.shape == g.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()  # full overlap -> every cell has both
    assert np.allclose(b, 0.3)
    # cell centre lon 24.11 -> average of DEM cols 10,11 = 1000+100*10.5
    assert a[0, 0] == pytest.approx(1000 + 100 * 10.5, abs=1e-6)


def test_resample_nodata_and_sentinel_become_nan(write_raster):
    arr = np.array([[1.0, -9999.0], [-3.4e38, 4.0]])
    p = write_raster(arr, 0, 2, 1.0, nodata=-9999.0)
    g = ReferenceGrid.from_bounds(0, 0, 2, 2, res=1.0)
    out = resample_to_grid(p, g, resampling="nearest")
    assert out[0, 0] == 1.0 and out[1, 1] == 4.0
    assert np.isnan(out[0, 1]) and np.isnan(out[1, 0])


def test_resample_outside_source_is_nan(write_raster):
    p = write_raster(np.ones((10, 10)), 0, 10, 1.0)
    g = ReferenceGrid.from_bounds(5, 5, 15, 10, res=1.0)
    out = resample_to_grid(p, g, resampling="nearest")
    assert np.isfinite(out[:, :5]).all() and np.isnan(out[:, 5:]).all()


def test_resample_reprojects_crs(write_raster):
    # UTM 35N raster around 24.8E 47.8N
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
    x0, y0 = tr.transform(24.7, 47.9)
    p = write_raster(np.full((200, 200), 7.0), x0, y0, 100.0, crs="EPSG:32635")
    g = ReferenceGrid.from_bounds(24.75, 47.8, 24.85, 47.85, res=0.01)
    out = resample_to_grid(p, g, resampling="nearest")
    assert np.allclose(out, 7.0)


def test_sample_points_lonlat_order_and_reprojection(write_raster):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
    x0, y0 = tr.transform(24.7, 47.9)
    arr = np.arange(100 * 100, dtype=float).reshape(100, 100)
    p = write_raster(arr, x0, y0, 100.0, crs="EPSG:32635")
    x, y = tr.transform(24.75, 47.85)
    expected = arr[int((y0 - y) // 100), int((x - x0) // 100)]
    v = sample_points(p, [24.75, 0.0], [47.85, 0.0])
    assert v[0] == expected
    assert np.isnan(v[1])  # outside -> NaN instead of 0


# -------------------------------------------------------------- slope units
@pytest.mark.parametrize("unit,value,expected", [
    ("percent", 20.0, 20.0), ("fraction", 0.2, 20.0),
    ("degrees", 45.0, 100.0), ("radians", np.pi / 4, 100.0)])
def test_slope_to_percent(unit, value, expected):
    assert slope_to_percent(np.array([value]), unit)[0] == pytest.approx(expected)


def test_slope_to_percent_unknown_unit():
    with pytest.raises(ValueError):
        slope_to_percent(np.array([1.0]), "gradians")


def test_slope_from_dem_ramp():
    g = ReferenceGrid.from_bounds(24.0, 47.0, 24.1, 47.1, res=0.01)
    dx_m, dy_m = g.cell_size_m()
    # elevation rises 10 m per cell eastwards -> slope = 10/dx_m
    dem = np.tile(np.arange(g.width) * 10.0, (g.height, 1))
    s = slope_from_dem(dem, g)
    assert np.allclose(s, 10.0 / dx_m[:, None] * 100, rtol=1e-6)


# ----------------------------------------------------------------- habitats
@pytest.mark.parametrize("code,l2", [("G3.1", "G3"), ("e2.3", "E2"), ("J2", "J2"), ("F2", "F2"),
                                     ("G3.", "G3"), ("0", None), ("", None), (None, None), ("X1", None)])
def test_eunis_level2(code, l2):
    assert eunis_level2(code) == l2


def test_rasterize_fractions_sum_and_area_share():
    g = ReferenceGrid.from_bounds(0, 0, 2, 1, res=1.0)  # two cells
    feats = [
        {"type": "Feature", "properties": {"EUNISGen": "G3.1"}, "geometry": _box(0, 0, 0.5, 1)},
        {"type": "Feature", "properties": {"EUNISGen": "E2.3"}, "geometry": _box(0.5, 0, 1.0, 1)},
        {"type": "Feature", "properties": {"EUNISGen": "G4.6"}, "geometry": _box(1.0, 0, 1.25, 1)},
        {"type": "Feature", "properties": {"EUNISGen": "0"}, "geometry": _box(1.25, 0, 2, 1)},  # unknown
    ]
    cov = rasterize_categorical(feats, g, "EUNISGen", supersample=8)
    f = dict(zip(cov.classes, cov.fractions))
    assert set(cov.classes) == {"G3", "E2", "G4"}
    assert f["G3"][0, 0] == pytest.approx(0.5) and f["E2"][0, 0] == pytest.approx(0.5)
    assert f["G4"][0, 1] == pytest.approx(0.25)
    assert cov.covered[0, 0] == pytest.approx(1.0) and cov.covered[0, 1] == pytest.approx(0.25)
    # area-weighted habitat score
    score = cov.weighted_score({"G3": 0.8, "E2": 0.65, "G4": 0.85})
    assert score[0, 0] == pytest.approx(0.725)
    assert score[0, 1] == pytest.approx(0.85)  # unknown area does not dilute
    assert list(cov.dominant()[0]) in (["G3", "G4"], ["E2", "G4"])


def test_rasterize_empty_and_uncovered():
    g = ReferenceGrid.from_bounds(0, 0, 2, 2, res=1.0)
    cov = rasterize_categorical([], g, "EUNISGen")
    assert cov.fractions.shape == (0, 2, 2)
    assert np.isnan(cov.weighted_score({"G3": 1})).all()
    assert (cov.dominant() == None).all()  # noqa: E711


def test_rasterize_multipolygon():
    g = ReferenceGrid.from_bounds(0, 0, 2, 1, res=1.0)
    mp = {"type": "MultiPolygon", "coordinates": [_box(0, 0, 1, 1)["coordinates"],
                                                  _box(1, 0, 2, 1)["coordinates"]]}
    cov = rasterize_categorical([{"properties": {"EUNISGen": "G1.1"}, "geometry": mp}], g, "EUNISGen")
    assert np.allclose(cov.fractions[0], 1.0)


def test_load_geojson_features_plain_and_gzip(tmp_path):
    import gzip
    import json

    from nfkg.layers import load_geojson_features
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"EUNISGen": "G3.1"},
         "geometry": {"type": "Point", "coordinates": [24.9, 47.7]}}]}
    (tmp_path / "a.geojson").write_text(json.dumps(fc))
    with gzip.open(tmp_path / "a.geojson.gz", "wt") as fh:
        json.dump(fc, fh)
    assert load_geojson_features(tmp_path / "a.geojson") == load_geojson_features(tmp_path / "a.geojson.gz") == fc["features"]
