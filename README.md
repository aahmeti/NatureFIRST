# nfkg — Nature FIRST knowledge-graph data architecture

Code accompanying the paper *"A Knowledge Graph-Based Architecture for Explainable Habitat Suitability and Brown Bear Movement Modelling"* (Ahmeti, David, Revenko, Schakel).

**Paper:** [arXiv](LINK) <!-- TODO: replace LINK with the arXiv URL -->

The package turns heterogeneous map layers (DEM, slope, [EUNIS](https://eunis.eea.europa.eu)
habitat polygons) and the brown bear
[**Habitat Suitability Index (HSI)** thesaurus](https://sensingclues.poolparty.biz/HabitatSuitabilityIndex)
of the Nature FIRST knowledge graph
into a per-cell suitability surface (GeoTIFF + RDF), and simulates brown bear movement on
it with an agent-based biased/correlated random walk.

```
GeoServer (WCS/WFS) ──► reference grid ──► HSI scores ──► RDF (N-Triples) + GeoTIFF ──► simulation
  DEM, slope,           (one grid for      (SKOS thesaurus,    sc:totalWeight, sc:hsi       occupancy maps
  EUNIS polygons         every layer)       NumPy == SPARQL)                               after 1/4/8 h
```

## Overview

![Conceptual workflow of the data architecture](figures/architecture.png)
*Conceptual workflow: map layers, GPS data, [GLoBI](https://www.globalbioticinteractions.org) interactions and the HSI thesaurus are
integrated in the knowledge graph (steps 1–4), which yields a suitability representation (5)
for a prediction model (6–7); predictions are explained and validated against the KG (8–9).*

![Knowledge graph modules](figures/knowledge-graph.png)
*Linked Data modules of the knowledge graph (species taxonomic rank, HSI, Ecological
Knowledge Model, Nature FIRST KG) and their crossovers, managed as
[SKOS](https://www.w3.org/TR/skos-reference/) thesauri in [PoolParty](https://sensingclues.poolparty.biz).*

## Install & test

```bash
git clone https://github.com/aahmeti/NatureFIRST.git && cd NatureFIRST
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # 69 tests; downloads the public HSI thesaurus once (see below)
```

## Reproduce the paper without credentials

The input layers of the case study are cached in [`data/maramures/`](data/maramures/) (see its
[README](data/maramures/README.md) for sources and licences):

```bash
nfkg build --dem data/maramures/dem_maramures.tif \
           --slope data/maramures/slope_maramures.tif \
           --habitat data/maramures/habitat_eunis_l3.geojson.gz \
           --res 0.002 --slope-unit fraction --out results/
python scripts/paper_figures.py --hsi results/hsi.tif --out results/figures
```

This reproduces the numbers of §6 (35 616 cells, 24 313 with a complete HSI, 431 158 triples,
HSI from 0.21 to 0.85) and the figures of the use case.

## Reproduce from GeoServer (full resolution, credentials needed)

```bash
nfkg fetch-hsi              # HSI thesaurus from the public PoolParty endpoint -> ~/.cache/nfkg
cp .env.example .env        # fill in GeoServer credentials (never commit .env)
nfkg fetch --out data/cache # DEM, slope (WCS) and EUNIS L3 polygons (WFS), cached on disk

nfkg build --dem data/cache/WWF_Romania_Maramures__DEM_COPERNICUS_30_DEM_Maramures.tif \
           --slope data/cache/WWF_Romania_Maramures__Slope_Maramures.tif \
           --habitat data/cache/WWF_Ukraine_Maramures__Habitat_Map_EUNIS_Level_3_Verkhovynskyi.geojson \
           --res 0.001 --slope-unit fraction --out results/

nfkg simulate --hsi results/hsi.tif --start 24.85 47.80 --hours 1 4 8 \
              --n 5000 --persistence 2 --seed 0 --out results/
```

The brown bear HSI thesaurus ([SKOS](https://www.w3.org/TR/skos-reference/), managed in
[PoolParty](https://sensingclues.poolparty.biz/HabitatSuitabilityIndex) by
[Sensing Clues](https://sensingclues.org)) is not shipped with the code: it is downloaded from the
public SPARQL endpoint
[`https://sensingclues.poolparty.biz/PoolParty/sparql/HabitatSuitabilityIndex`](https://sensingclues.poolparty.biz/PoolParty/sparql/HabitatSuitabilityIndex) on first use and
cached in `~/.cache/nfkg/bear-hsi.ttl` (override with `NFKG_CACHE`, or pass `--hsi-ttl FILE`).

`build` writes `hsi.tif` (bands: elevation, slope %, per-dimension scores, total, normalised
HSI), `cells.nt.gz` (RDF, one IRI per grid cell) and `summary.json` (coverage per layer,
statistics, thesaurus sanity checks). `simulate` writes occupancy maps and a summary that
compares the habitat-biased walk with an unbiased random-walk null model.

## Case study: brown bear in Maramureș

![Map layers](figures/map-layers.png)
*Input map layers of the study area: EUNIS habitats (vector), digital elevation model and
slope (raster).*

![HSI layers](figures/hsi-layers.png)
*All layers aligned on one grid: class weights of elevation, slope and habitat, the resulting
HSI, the terrain contribution and the HSI against the habitat weight.*

![Agent-based simulation](figures/simulation.png)
*Probability of the bear's location 1, 4 and 8 hours after a sighting (red star), from 5 000
simulated agents of the habitat-biased random walk on the HSI surface (green).*

## Layout

| Path | Content |
|---|---|
| [`src/nfkg/grid.py`](src/nfkg/grid.py) | common reference grid, collision-free cell IRIs |
| [`src/nfkg/layers.py`](src/nfkg/layers.py) | raster warping (GDAL), area-weighted rasterisation of habitat polygons, slope units |
| [`src/nfkg/hsi.py`](src/nfkg/hsi.py) | HSI model from the SKOS thesaurus; NumPy scoring + SPARQL execution |
| [`src/nfkg/queries/`](src/nfkg/queries/) | all SPARQL queries used in the paper (`.rq`, `.ru`) |
| [`src/nfkg/simulation.py`](src/nfkg/simulation.py) | vectorised, seeded agent-based movement model |
| [`src/nfkg/geoserver.py`](src/nfkg/geoserver.py) | WCS/WFS client (credentials from environment, on-disk cache) |
| [`tests/`](tests/) | unit tests incl. regression tests for the bugs listed below |
| [`scripts/`](scripts/) | figures of the paper |
| [`figures/`](figures/) | figures shown in this README (from the paper) |


## Credits for Implementation

* **Albin Ahmeti** — data architecture, knowledge graph and HSI pipeline, maintainer.
* **Artem Revenko** — first version of the agent-based brown bear movement simulation.

## How to cite

If you use this code, please cite the paper:

> A. Ahmeti, R. David, A. Revenko, J.-K. Schakel. *A Knowledge Graph-Based Architecture for Explainable Habitat
> Suitability and Brown Bear Movement Modelling.*
> arXiv, 2026. [LINK](LINK) <!-- TODO: replace LINK with the arXiv URL -->

```bibtex
@misc{ahmeti2026naturefirst,
  title         = {A Knowledge Graph-Based Architecture for Explainable Habitat
                   Suitability and Brown Bear Movement Modelling},
  author        = {Ahmeti, Albin and David, Robert and Revenko, Artem and Schakel, Jan-Kees},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  url           = {LINK}
}
```
