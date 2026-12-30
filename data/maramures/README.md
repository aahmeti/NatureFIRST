# Maramureș input layers (case study of the paper)

The three layers used for the use case (§6) of the paper, cached so that the results can be
reproduced without access to the Sensing Clues GeoServer.

| File | Content | Source (GeoServer layer) | Retrieved |
|---|---|---|---|
| `dem_maramures.tif` | elevation (m), EPSG:4326, 250 × 250 px (≈ 0.0118° × 0.0076°) | `WWF_Romania_Maramures:DEM_COPERNICUS_30_DEM_Maramures` (WCS), derived from the [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) | 2024 |
| `slope_maramures.tif` | slope as a ratio (0–0.69), same grid spacing | `WWF_Romania_Maramures:Slope_Maramures` (WCS) | 2024 |
| `habitat_eunis_l3.geojson.gz` | 6 416 habitat polygons with EUNIS level-3 codes (`EUNISGen`), EPSG:4326; original GeoServer export, whitespace removed and gzip-compressed (coordinates unchanged) | `WWF_Ukraine_Maramures:Habitat_Map_EUNIS_Level_3_Verkhovynskyi` (WFS) | June 2024 |

`SHA256SUMS` lists the checksums (`shasum -a 256 -c SHA256SUMS`).

The DEM and slope are the coarse 2024 extraction from which the paper's numbers were computed;
the full-resolution layers can be downloaded with `nfkg fetch` (GeoServer credentials required).

## Licences and attribution

* DEM: contains Copernicus DEM data (GLO-30) © DLR e.V. 2010–2014 and © Airbus Defence and
  Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
* Habitat map: produced by WWF