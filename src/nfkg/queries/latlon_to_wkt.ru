# SPARQL Update: add GeoSPARQL WKT geometries to cells modelled with lat/long
# literals (footnote in Sec. 3 of the paper), so that a GeoSPARQL-enabled store
# can index them (e.g. geof:distance, geof:sfWithin against Natura 2000 polygons).
PREFIX gn:  <http://www.geonames.org/ontology#>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX sf:  <http://www.opengis.net/ont/sf#>

INSERT {
  ?s a sf:Point ;
     geo:hasGeometry [ a geo:Geometry ; geo:asWKT ?wkt ] .
}
WHERE {
  ?s gn:latitude ?lat ; gn:longitude ?long .
  FILTER NOT EXISTS { ?s geo:hasGeometry ?g }
  BIND (STRDT(CONCAT("POINT(", STR(?long), " ", STR(?lat), ")"), geo:wktLiteral) AS ?wkt)
}
