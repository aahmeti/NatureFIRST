import numpy as np
import pytest
import rasterio
from affine import Affine

from nfkg.hsi import HSIModel


@pytest.fixture(scope="session")
def hsi_model():
    """The brown bear HSI thesaurus, downloaded once from PoolParty and cached."""
    try:
        return HSIModel.from_file()
    except Exception as exc:  # offline or endpoint unavailable
        pytest.skip(f"HSI thesaurus not available ({exc})")


@pytest.fixture
def write_raster(tmp_path):
    """Write a single-band north-up GeoTIFF and return its path."""
    counter = {"i": 0}

    def _write(arr, left, top, res, crs="EPSG:4326", nodata=None, dtype="float32"):
        counter["i"] += 1
        p = tmp_path / f"r{counter['i']}.tif"
        arr = np.asarray(arr)
        with rasterio.open(p, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                           dtype=dtype, crs=crs, transform=Affine(res, 0, left, 0, -res, top),
                           nodata=nodata) as dst:
            dst.write(arr.astype(dtype), 1)
        return p

    return _write
