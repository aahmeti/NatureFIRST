"""RDF namespaces used throughout the project.

The predicate IRIs are kept identical to the ones used by the original
scripts and the published datasets (``gn:elevation``, ``sc:totalWeight``...)
so that previously generated graphs remain queryable with the same SPARQL.
"""

from rdflib import Namespace

#: GeoNames ontology (used for latitude/longitude/elevation/slope/habitatCode)
GN = Namespace("http://www.geonames.org/ontology#")
#: Sensing Clues / PoolParty namespace (HSI thesaurus properties and weights)
SC = Namespace("https://sensingclues.poolparty.biz/")
#: Instance namespace for grid cells. The original scripts minted cell IRIs in
#: the GeoNames *ontology* namespace, which we do not own; instances now live
#: in a dedicated namespace (configurable via ``--base-iri``).
INST = Namespace("https://sensingclues.poolparty.biz/inst/")
#: OGC GeoSPARQL
GEO = Namespace("http://www.opengis.net/ont/geosparql#")
#: EUNIS habitat schema
EUNIS = Namespace("http://eunis.eea.europa.eu/rdf/habitats-schema.rdf#")

# Value predicates (one per map layer)
ELEVATION = GN.elevation
SLOPE = GN.slope
HABITAT_CODE = GN.habitatCode

# Weight predicates (names kept for backwards compatibility)
ELEVATION_WEIGHT = SC.totalElevationWeight
SLOPE_WEIGHT = SC.totalSlopeWeight
HABITAT_WEIGHT = SC.totalHabitatWeight
TOTAL_WEIGHT = SC.totalWeight          # raw weighted sum (as in the paper)
HSI_NORMALISED = SC.hsi                # total / sum of dimension weights, in [0, 1]

# Fractional habitat cover of a cell: one cover node per class present, e.g.
#   inst:Location_.._G3 sc:habitatClass "G3" ; sc:coverFraction 0.625 .
#   inst:Location_..    sc:habitatCover inst:Location_.._G3 .
# The habitat query aggregates these into the area-weighted habitat score, so
# the KG computes the same value as the NumPy pipeline (gn:habitatCode keeps the
# dominant class for display and for graphs that have no cover nodes).
HABITAT_COVER = SC.habitatCover
HABITAT_CLASS = SC.habitatClass
COVER_FRACTION = SC.coverFraction
