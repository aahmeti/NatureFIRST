"""Nature FIRST knowledge-graph data architecture.

Sub-modules
-----------
grid        common reference grid + stable cell IRIs (fixes layer overlap)
layers      raster resampling / vector rasterisation onto the reference grid
hsi         Habitat Suitability Index model loaded from the SKOS thesaurus
rdf_export  grid -> RDF (Turtle for small grids, streaming N-Triples for large)
geoserver   WCS/WFS client (credentials from the environment, never in code)
simulation  vectorised, seedable brown bear movement simulation
pipeline    end-to-end orchestration used by the ``nfkg`` CLI
"""

__version__ = "0.2.0"
