"""Serialise grid layers and HSI scores as RDF.

Two writers are provided:

* :func:`grid_to_graph` builds an in-memory rdflib ``Graph`` (fine up to a few
  hundred thousand triples; used for SPARQL evaluation and tests);
* :func:`write_ntriples` streams N-Triples straight to disk, which is orders of
  magnitude faster and uses constant memory for country-scale grids.

Both produce the same triples for the same input.
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import IO, TYPE_CHECKING, Dict, Iterator, Mapping, Optional

import numpy as np
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from . import namespaces as ns
from .grid import ReferenceGrid

if TYPE_CHECKING:  # pragma: no cover
    from .layers import CategoricalCoverage

_XSD_DOUBLE = str(XSD.double)


def _fmt(v: float) -> str:
    return repr(float(v))


def iter_cell_triples(grid: ReferenceGrid, numeric: Mapping[URIRef, np.ndarray],
                      codes: Optional[Mapping[URIRef, np.ndarray]] = None,
                      mask: Optional[np.ndarray] = None, base: str = str(ns.INST),
                      wkt: bool = False,
                      cover: Optional["CategoricalCoverage"] = None) -> Iterator[tuple]:
    """Yield (s, p, o) python tuples; o is (lexical, datatype) or (string, None).

    If ``cover`` is given, each cell gets one cover node per habitat class with a
    positive area fraction (``sc:habitatCover`` / ``sc:habitatClass`` /
    ``sc:coverFraction``); object values that are IRIs are yielded as (iri, "IRI").
    """
    codes = codes or {}
    arrays = list(numeric.items())
    if mask is None:
        mask = np.zeros(grid.shape, dtype=bool)
        for _, a in arrays:
            mask |= np.isfinite(a)
        for _, a in codes.items():
            mask |= a != None  # noqa: E711  (object arrays)
        if cover is not None:
            mask |= cover.covered > 0
    xs, ys = grid.centers()
    for r, c in grid.iter_cells(mask):
        s = str(grid.cell_iri(r, c, base))
        yield s, str(ns.GN.latitude), (_fmt(ys[r]), _XSD_DOUBLE)
        yield s, str(ns.GN.longitude), (_fmt(xs[c]), _XSD_DOUBLE)
        if wkt:
            yield s, str(ns.GEO.asWKT), (f"POINT({xs[c]!r} {ys[r]!r})", str(ns.GEO.wktLiteral))
        for p, a in arrays:
            v = a[r, c]
            if np.isfinite(v):
                yield s, str(p), (_fmt(v), _XSD_DOUBLE)
        for p, a in codes.items():
            v = a[r, c]
            if v is not None:
                yield s, str(p), (str(v), None)
        if cover is not None:
            for k, cls in enumerate(cover.classes):
                f = float(cover.fractions[k, r, c])
                if f > 0:
                    node = f"{s}_{cls}"
                    yield s, str(ns.HABITAT_COVER), (node, "IRI")
                    yield node, str(ns.HABITAT_CLASS), (str(cls), None)
                    yield node, str(ns.COVER_FRACTION), (_fmt(f), _XSD_DOUBLE)


def grid_to_graph(grid: ReferenceGrid, numeric: Mapping[URIRef, np.ndarray],
                  codes: Optional[Mapping[URIRef, np.ndarray]] = None,
                  mask: Optional[np.ndarray] = None, base: str = str(ns.INST),
                  wkt: bool = False, cover: Optional["CategoricalCoverage"] = None) -> Graph:
    g = Graph()
    g.bind("gn", ns.GN)
    g.bind("sc", ns.SC)
    g.bind("inst", URIRef(base))
    for s, p, (lex, dt) in iter_cell_triples(grid, numeric, codes, mask, base, wkt, cover):
        if dt == "IRI":
            o = URIRef(lex)
        else:
            o = Literal(lex, datatype=URIRef(dt)) if dt else Literal(lex)
        g.add((URIRef(s), URIRef(p), o))
    return g


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def write_ntriples(path: str | Path, grid: ReferenceGrid, numeric: Mapping[URIRef, np.ndarray],
                   codes: Optional[Mapping[URIRef, np.ndarray]] = None,
                   mask: Optional[np.ndarray] = None, base: str = str(ns.INST),
                   wkt: bool = False, cover: Optional["CategoricalCoverage"] = None) -> int:
    """Stream triples to ``path`` (``.nt`` or ``.nt.gz``). Returns the triple count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, "wt", encoding="utf-8") as fh:
        for s, p, (lex, dt) in iter_cell_triples(grid, numeric, codes, mask, base, wkt, cover):
            if dt == "IRI":
                obj = f"<{lex}>"
            else:
                obj = f'"{_escape(lex)}"' + (f"^^<{dt}>" if dt else "")
            fh.write(f"<{s}> <{p}> {obj} .\n")
            n += 1
    return n
