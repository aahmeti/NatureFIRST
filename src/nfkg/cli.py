"""Command line interface.

    nfkg fetch-hsi                                      # download the HSI thesaurus (public)
    nfkg fetch     --out data/cache                     # download layers (needs GEOSERVER_* env)
    nfkg build     --dem D.tif --slope S.tif --habitat H.geojson --out results/
    nfkg simulate  --hsi results/hsi.tif --start 24.85 47.80 --hours 1 4 8 --out results/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: Maramures layers used in the paper (WWF Romania / WWF Ukraine workspaces)
MARAMURES_LAYERS = {
    "dem": "WWF_Romania_Maramures:DEM_COPERNICUS_30_DEM_Maramures",
    "slope": "WWF_Romania_Maramures:Slope_Maramures",
    "habitat": "WWF_Ukraine_Maramures:Habitat_Map_EUNIS_Level_3_Verkhovynskyi",
}


def _fetch(a):
    from .geoserver import GeoServerClient
    c = GeoServerClient(url=a.url, cache_dir=a.out)
    print(c.get_coverage(MARAMURES_LAYERS["dem"], refresh=a.refresh))
    print(c.get_coverage(MARAMURES_LAYERS["slope"], refresh=a.refresh))
    print(c.get_features(MARAMURES_LAYERS["habitat"], refresh=a.refresh))


def _fetch_hsi(a):
    from .hsi import HSIModel, default_cache_dir, download_hsi_thesaurus
    path = download_hsi_thesaurus(a.out or default_cache_dir() / "bear-hsi.ttl")
    model = HSIModel.from_file(path)
    print(path)
    for d in model.dimensions.values():
        print(f"  {d.title}: weight {d.weight:g}, {len(d.bins) or len(d.classes)} classes")
    issues = model.validate()
    if issues:
        print("thesaurus issues:", *issues, sep="\n  ")


def _build(a):
    from .pipeline import BuildConfig, build_hsi
    cfg = BuildConfig(bounds=tuple(a.bounds) if a.bounds else None, resolution=a.res,
                      slope_unit=a.slope_unit, habitat_property=a.habitat_property,
                      supersample=a.supersample)
    s = build_hsi(a.dem, a.slope, a.habitat, a.out, cfg, hsi_ttl=a.hsi_ttl, write_rdf=not a.no_rdf)
    print(json.dumps(s, indent=2, default=str))


def _simulate(a):
    from .pipeline import load_hsi_surface
    from .plotting import plot_occupancy
    from .simulation import MovementModel, simulate
    surf = load_hsi_surface(a.hsi)
    model = MovementModel(speed_kmh=a.speed, dt_min=a.dt, mode=a.mode, beta=a.beta, alpha=a.alpha,
                          c=a.c, stay_weight=a.stay, persistence=a.persistence)
    res = simulate(surf, tuple(a.start), model, hours=a.hours, n_agents=a.n, seed=a.seed)
    null = simulate(surf, tuple(a.start), model.null(), hours=a.hours, n_agents=a.n, seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for h in res.hours:
        plot_occupancy(surf, res, h, out / f"occupancy_{h:g}h.png", zoom_km=a.zoom_km)
    report = {"model": res.model.__dict__, "start": res.start, "n_agents": a.n, "seed": a.seed,
              "biased": res.summary(surf), "null_random_walk": null.summary(surf)}
    (out / "simulation_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="nfkg")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("fetch-hsi", help="download the HSI thesaurus from PoolParty (public)")
    h.add_argument("--out", default=None, help="file to write (default: ~/.cache/nfkg/bear-hsi.ttl)")
    h.set_defaults(func=_fetch_hsi)

    f = sub.add_parser("fetch", help="download the Maramures layers from GeoServer")
    f.add_argument("--url", default="https://geoserver.sensingclues.org/geoserver/ows")
    f.add_argument("--out", default="data/cache")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=_fetch)

    b = sub.add_parser("build", help="align layers on one grid and compute the HSI")
    b.add_argument("--dem", required=True)
    b.add_argument("--slope", required=True)
    b.add_argument("--habitat", required=True, help="GeoJSON polygons with EUNIS codes")
    b.add_argument("--habitat-property", default="EUNISGen")
    b.add_argument("--hsi-ttl", default=None, help="HSI thesaurus file (default: download from PoolParty and cache)")
    b.add_argument("--bounds", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    b.add_argument("--res", type=float, default=0.001, help="grid resolution in degrees")
    b.add_argument("--slope-unit", default="fraction",
                   choices=["percent", "fraction", "degrees", "radians"])
    b.add_argument("--supersample", type=int, default=4)
    b.add_argument("--no-rdf", action="store_true")
    b.add_argument("--out", default="results")
    b.set_defaults(func=_build)

    s = sub.add_parser("simulate", help="simulate bear movement on an HSI GeoTIFF")
    s.add_argument("--hsi", required=True)
    s.add_argument("--start", type=float, nargs=2, required=True, metavar=("LON", "LAT"))
    s.add_argument("--hours", type=float, nargs="+", default=[1, 4, 8])
    s.add_argument("--n", type=int, default=5000)
    s.add_argument("--speed", type=float, default=0.5, help="km/h")
    s.add_argument("--dt", type=float, default=5.0, help="minutes per step")
    s.add_argument("--mode", default="softmax", choices=["softmax", "linear"])
    s.add_argument("--beta", type=float, default=20.0)
    s.add_argument("--alpha", type=float, default=1.0)
    s.add_argument("--c", type=float, default=20.0)
    s.add_argument("--stay", type=float, default=1.0)
    s.add_argument("--persistence", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--zoom-km", type=float, default=None)
    s.add_argument("--out", default="results")
    s.set_defaults(func=_simulate)

    a = p.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
