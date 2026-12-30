"""Habitat Suitability Index (HSI) model backed by the SKOS thesaurus.

The HSI thesaurus (``HabitatSuitabilityIndex`` project in PoolParty, exported to
``data/hsi/bear-habitat-suitability-index.ttl``) contains one
``skos:ConceptScheme`` per *dimension* (Elevation, Slope, Habitat classes, ...)
with a dimension weight ``sc:weight`` (percent). Its top concepts are either

* numeric bins with ``sc:min`` / ``sc:max`` / ``sc:weight``; or
* EUNIS level-2 habitat classes labelled ``"G3 - Coniferous woodland"``.

For a grid cell with layer values x_d the score of dimension d is
``S_d = (w_d / 100) * (w_bin(x_d) / 100)`` and

* ``total = sum_d S_d`` (``sc:totalWeight``, the quantity in the paper) and
* ``hsi   = total / sum_d (w_d / 100)`` (``sc:hsi``, normalised to [0, 1]).

Bins are half-open ``[min, max)`` with the last bin closed. The original SPARQL
used ``>= min && <= max`` so values exactly on a boundary (e.g. 200 m, 1000 m)
matched *two* bins and were counted twice. The original habitat query also
bound the "scheme" weight to the *concept* weight, squaring it.

The same computation is available two ways, which are tested to agree:
vectorised NumPy (:meth:`HSIModel.score`) for large grids, and SPARQL
CONSTRUCT queries (:func:`sparql_scores`) that run inside the knowledge graph.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
from rdflib import Graph, Literal
from rdflib.namespace import DCTERMS, SKOS

from . import namespaces as ns
from .layers import eunis_level2

_HABITAT_LABEL = re.compile(r"^\s*([A-J][0-9A-Z])\s*-\s*")

#: Public SPARQL endpoint and named graph of the brown bear HSI thesaurus (PoolParty).
HSI_ENDPOINT = "https://sensingclues.poolparty.biz/PoolParty/sparql/HabitatSuitabilityIndex"
HSI_GRAPH = "https://sensingclues.poolparty.biz/HabitatSuitabilityIndex/thesaurus"


def default_cache_dir() -> Path:
    """Directory for downloaded resources (``$NFKG_CACHE`` or ``~/.cache/nfkg``)."""
    return Path(os.environ.get("NFKG_CACHE", Path.home() / ".cache" / "nfkg"))


def download_hsi_thesaurus(dest: Optional[str | Path] = None, endpoint: str = HSI_ENDPOINT,
                           graph: str = HSI_GRAPH, timeout: float = 120) -> Path:
    """Download the HSI thesaurus from PoolParty as Turtle and return the file path."""
    import requests

    dest = Path(dest) if dest else default_cache_dir() / "bear-hsi.ttl"
    query = f"CONSTRUCT {{ ?s ?p ?o }} WHERE {{ GRAPH <{graph}> {{ ?s ?p ?o }} }}"
    r = requests.post(endpoint, data={"query": query}, headers={"Accept": "text/turtle"},
                      timeout=timeout)
    r.raise_for_status()
    if len(Graph().parse(data=r.text, format="turtle")) == 0:
        raise RuntimeError(f"empty HSI thesaurus returned by {endpoint}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(r.text, encoding="utf-8")
    tmp.replace(dest)
    return dest

# Canonical dimension titles in the thesaurus
ELEVATION = "Elevation"
SLOPE = "Slope"
HABITAT = "Habitat classes"
DIST_WATER = "Distance to water"
DIST_ROADS = "Distance from roads"
DIST_SETTLEMENTS = "Distance from settlements"


@dataclass(frozen=True)
class Bin:
    label: str
    lower: float
    upper: float
    weight: float  # in [0, 1]


@dataclass
class Dimension:
    title: str
    weight: float  # in [0, 1]
    bins: List[Bin] = field(default_factory=list)
    classes: Dict[str, float] = field(default_factory=dict)      # EUNIS L2 code -> [0, 1]
    categories: Dict[str, float] = field(default_factory=dict)   # other labelled concepts

    @property
    def is_numeric(self) -> bool:
        return bool(self.bins)

    def score_values(self, values: np.ndarray, out_of_range: str = "nearest") -> np.ndarray:
        """Per-cell bin weight in [0, 1] (NOT multiplied by the dimension weight).

        ``out_of_range``: ``"nearest"`` clamps to the first/last bin (e.g. a
        2 135 m summit uses the 1 400-2 000 m bin), ``"nan"`` leaves it undefined.
        """
        if not self.bins:
            raise ValueError(f"dimension {self.title!r} has no numeric bins")
        bins = sorted(self.bins, key=lambda b: b.lower)
        lo = np.array([b.lower for b in bins])
        hi = np.array([b.upper for b in bins])
        w = np.array([b.weight for b in bins])
        v = np.asarray(values, dtype="float64")
        if out_of_range == "nearest":
            v = np.clip(v, lo[0], hi[-1])
        elif out_of_range != "nan":
            raise ValueError("out_of_range must be 'nearest' or 'nan'")
        idx = np.searchsorted(lo, v, side="right") - 1
        safe = np.clip(idx, 0, len(bins) - 1)
        last = len(bins) - 1
        inside = (idx >= 0) & ((v < hi[safe]) | ((safe == last) & (v <= hi[last])))
        return np.where(np.isfinite(v) & inside, w[safe], np.nan)

    def score_codes(self, codes: Iterable) -> np.ndarray:
        codes = np.asarray(codes, dtype=object)
        out = np.full(codes.shape, np.nan)
        for i, c in np.ndenumerate(codes):
            l2 = eunis_level2(c)
            if l2 is not None and l2 in self.classes:
                out[i] = self.classes[l2]
        return out


class HSIModel:
    """In-memory view of the HSI thesaurus."""

    def __init__(self, dimensions: Mapping[str, Dimension], graph: Optional[Graph] = None):
        self.dimensions: Dict[str, Dimension] = dict(dimensions)
        self.graph = graph

    # -------------------------------------------------------------- loading
    @classmethod
    def from_graph(cls, g: Graph) -> "HSIModel":
        dims: Dict[str, Dimension] = {}
        for scheme, title in g.subject_objects(DCTERMS.title):
            w = g.value(scheme, ns.SC.weight)
            if w is None:
                continue
            dim = Dimension(title=str(title), weight=float(w) / 100.0)
            for c in g.subjects(SKOS.topConceptOf, scheme):
                label = str(g.value(c, SKOS.prefLabel) or c)
                cw = g.value(c, ns.SC.weight)
                if cw is None:
                    continue
                cw = float(cw) / 100.0
                lo, hi = g.value(c, ns.SC.min), g.value(c, ns.SC.max)
                if lo is not None and hi is not None:
                    dim.bins.append(Bin(label, float(lo), float(hi), cw))
                elif (m := _HABITAT_LABEL.match(label)):
                    dim.classes[m.group(1)] = cw
                else:
                    dim.categories[label] = cw
            dim.bins.sort(key=lambda b: b.lower)
            dims[dim.title] = dim
        if not dims:
            raise ValueError("no HSI dimensions (dcterms:title + sc:weight) found in graph")
        return cls(dims, graph=g)

    @classmethod
    def from_file(cls, path: Optional[str | Path] = None, refresh: bool = False) -> "HSIModel":
        """Load the thesaurus from ``path``; by default from the local cache.

        Without ``path`` the thesaurus is downloaded once from the public PoolParty
        endpoint (:data:`HSI_ENDPOINT`) and cached (:func:`default_cache_dir`);
        ``refresh=True`` downloads it again.
        """
        if path is None:
            path = default_cache_dir() / "bear-hsi.ttl"
            if refresh or not path.exists():
                download_hsi_thesaurus(path)
        g = Graph()
        g.parse(path)
        return cls.from_graph(g)

    def __getitem__(self, title: str) -> Dimension:
        return self.dimensions[title]

    def validate(self) -> List[str]:
        """Sanity checks on the thesaurus; returns a list of human-readable issues."""
        issues = []
        for d in self.dimensions.values():
            if not 0 <= d.weight <= 1:
                issues.append(f"{d.title}: dimension weight {d.weight} outside [0,1]")
            bins = sorted(d.bins, key=lambda b: b.lower)
            for a, b in zip(bins, bins[1:]):
                if b.lower > a.upper:
                    issues.append(f"{d.title}: gap between {a.label} and {b.label}")
                if b.lower < a.upper:
                    issues.append(f"{d.title}: overlap between {a.label} and {b.label}")
            for b in bins:
                if b.lower >= b.upper:
                    issues.append(f"{d.title}: empty bin {b.label}")
        return issues

    # -------------------------------------------------------------- scoring
    def score(self, layers: Mapping[str, np.ndarray], *,
              habitat: Optional[np.ndarray] = None, out_of_range: str = "nearest",
              required: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
        """Score every dimension and combine.

        Parameters
        ----------
        layers : mapping dimension title -> numeric array (e.g. ``{"Elevation": dem}``);
            slope must be in percent (see :func:`nfkg.layers.slope_to_percent`).
        habitat : optional array of habitat scores in [0, 1] already computed
            (e.g. area-weighted from :class:`~nfkg.layers.CategoricalCoverage`)
            or of EUNIS codes (object/str array).
        required : dimensions that must be present for a cell to get a total;
            default: all supplied dimensions (strict, no silent renormalisation).

        Returns
        -------
        dict with per-dimension *weighted* scores (``S_d``), ``"total"`` and ``"hsi"``.
        """
        out: Dict[str, np.ndarray] = {}
        for title, values in layers.items():
            dim = self.dimensions[title]
            out[title] = dim.weight * dim.score_values(values, out_of_range=out_of_range)
        if habitat is not None:
            dim = self.dimensions[HABITAT]
            h = np.asarray(habitat)
            h = dim.score_codes(h) if h.dtype.kind in "OUS" else h.astype("float64")
            out[HABITAT] = dim.weight * h
        if not out:
            raise ValueError("no layers supplied")
        req = list(out) if required is None else list(required)
        shape = next(iter(out.values())).shape
        total = np.zeros(shape)
        present = np.ones(shape, dtype=bool)
        for t, s in out.items():
            total += np.nan_to_num(s, nan=0.0)
            if t in req:
                present &= np.isfinite(s)
        wsum = sum(self.dimensions[t].weight for t in out)
        out["total"] = np.where(present, total, np.nan)
        out["hsi"] = out["total"] / wsum if wsum > 0 else out["total"]
        return out


# --------------------------------------------------------------------------- #
# SPARQL implementation (runs inside the KG; used for the paper's narrative
# and as an executable specification that the NumPy path is tested against)
# --------------------------------------------------------------------------- #
def load_query(name: str) -> str:
    return (resources.files("nfkg") / "queries" / f"{name}.rq").read_text()


def sparql_scores(cells: Graph, hsi: Graph) -> Graph:
    """Run the dimension, habitat and total CONSTRUCT queries; return the weights."""
    g = Graph()
    g += cells
    g += hsi
    out = Graph()
    numeric = [(ELEVATION, ns.ELEVATION, ns.ELEVATION_WEIGHT),
               (SLOPE, ns.SLOPE, ns.SLOPE_WEIGHT)]
    q_num = load_query("numeric_dimension_weight")
    for title, value_p, weight_p in numeric:
        res = g.query(q_num, initBindings={"dimTitle": Literal(title, lang="en"),
                                            "valueProperty": value_p,
                                            "weightProperty": weight_p})
        for t in res:
            out.add(t)
    for t in g.query(load_query("habitat_weight")):
        out.add(t)
    tot = Graph()
    for t in out.query(load_query("total_weight")):
        tot.add(t)
    return out + tot


def dimension_contributions(scores: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> Dict[str, Dict[str, float]]:
    """How much each dimension contributes to the normalised HSI.

    ``scores`` maps dimension title -> weighted score ``S_d`` (as returned by
    :meth:`HSIModel.score`), ``weights`` maps the same titles -> ``W_d``. Only cells
    with every dimension present are used. For each dimension returns its share of the
    available weight (``W_d / sum W``), the standard deviation of its contribution
    ``S_d / sum W`` to the HSI, and the Pearson correlation of its class weight
    ``S_d / W_d`` with the HSI.
    """
    dims = list(weights)
    stack = np.stack([np.asarray(scores[d], dtype="float64") for d in dims])
    ok = np.isfinite(stack).all(axis=0)
    if not ok.any():
        raise ValueError("no cell has all dimensions")
    wsum = float(sum(weights.values()))
    hsi = stack[:, ok].sum(axis=0) / wsum
    out: Dict[str, Dict[str, float]] = {}
    for d, s in zip(dims, stack):
        v = s[ok]
        w = v / weights[d]
        r = float(np.corrcoef(w, hsi)[0, 1]) if np.ptp(w) > 1e-12 and np.ptp(hsi) > 1e-12 else float("nan")
        out[d] = {"weight_share": weights[d] / wsum, "sd_contribution": float(np.std(v / wsum)),
                  "r_with_hsi": r}
    return out
