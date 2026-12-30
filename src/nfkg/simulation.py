"""Agent-based brown bear movement on a habitat-suitability surface.

Model
-----
At every time step of length ``dt`` each agent chooses one of nine moves
``D = {stay, N, NE, E, SE, S, SW, W, NW}``. A move of length
``r = v * dt`` in direction ``u_d`` changes the suitability the agent
experiences by ``Δs_d = s(x + r u_d) - s(x)`` (to first order
``Δs_d ≈ r ∇s · u_d``, the gradient formulation of the paper).
Two choice rules are implemented:

``linear`` (the paper's rule)
    ``w_d = max(0, α + c Δs_d)`` for moves and ``w_stay = α · stay_weight``.
``softmax`` (default; a step-selection function, cf. Fortin et al. 2005)
    ``w_d = exp(β Δs_d + κ cos θ_d)`` for moves and ``w_stay = stay_weight``,
    where ``θ_d`` is the turning angle w.r.t. the previous move and ``κ``
    adds directional persistence (correlated random walk; κ = 0 disables it).

``P(d) = w_d / Σ w``. Moves that leave the grid or (optionally) enter cells
without data receive weight 0. With ``β = 0, κ = 0`` the model is an
unbiased random walk, which is used as the null model.

Bugs fixed w.r.t. ``brown-bear-agent-simulation-code/random-bear-main``
------------------------------------------------------------------------
1. ``np.gradient(zi)`` returns (d/drow, d/dcol) = (d/dy, d/dx), but the result
   was unpacked as ``dx, dy`` *and* fed to ``RegularGridInterpolator((xi, yi), …)``
   which expects [x, y] indexing, so the bias pointed in a transposed/swapped
   direction (a purely eastward suitability ramp produced a purely
   north/south bias).
2. The agent's position was looked up as ``x[step-1], y[step-1]`` -- the global
   *input data* arrays -- instead of the agent's own track ``xx, yy``.
3. Probabilities were shifted by their minimum and renormalised, which makes
   them invariant to the gradient magnitude: a gradient of 1e-9 produced the
   same strong bias as a gradient of 5.
4. Leaving the interpolation domain raised ``ValueError`` (no boundary handling).
5. Speed was ``(xi.max()-xi.min())/200`` degrees per 1-minute step ≈ 56 km/h on
   the Maramures extent; speed is now given in km/h and converted with the
   latitude-dependent metres-per-degree.
6. Agents were simulated one by one in Python loops; the simulation is now
   vectorised over agents and seeded for reproducibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from .grid import EARTH_RADIUS_M, ReferenceGrid

# index: 0 stay, 1 N, 2 NE, 3 E, 4 SE, 5 S, 6 SW, 7 W, 8 NW  -- as (east, north)
DIRECTIONS = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [1, -1],
                       [0, -1], [-1, -1], [-1, 0], [-1, 1]], dtype=float)
_norm = np.linalg.norm(DIRECTIONS, axis=1)
UNIT = np.divide(DIRECTIONS, _norm[:, None], out=np.zeros_like(DIRECTIONS), where=_norm[:, None] > 0)
#: cos of the angle between move i and move j (0 when either is "stay")
COS_TURN = UNIT @ UNIT.T
_M_PER_DEG = math.pi / 180.0 * EARTH_RADIUS_M


class SuitabilitySurface:
    """Bilinear interpolation of a suitability array defined on a grid."""

    def __init__(self, values: np.ndarray, grid: ReferenceGrid):
        values = np.asarray(values, dtype="float64")
        if values.shape != grid.shape:
            raise ValueError(f"values shape {values.shape} != grid shape {grid.shape}")
        self.values = values
        self.grid = grid

    def __call__(self, lon, lat) -> np.ndarray:
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        g = self.grid
        col = (lon - g.left) / g.res_x - 0.5
        row = (g.top - lat) / g.res_y - 0.5
        out = map_coordinates(self.values, [row.ravel(), col.ravel()], order=1,
                              mode="nearest", prefilter=False).reshape(lon.shape)
        inside = (lon >= g.left) & (lon <= g.right) & (lat >= g.bottom) & (lat <= g.top)
        return np.where(inside, out, np.nan)

    def gradient(self) -> Tuple[np.ndarray, np.ndarray]:
        """(dS/dEast, dS/dNorth) per metre on the grid (row 0 = north)."""
        dx_m, dy_m = self.grid.cell_size_m()
        d_drow, d_dcol = np.gradient(self.values)
        return d_dcol / dx_m[:, None], -d_drow / dy_m


@dataclass
class MovementModel:
    speed_kmh: float = 0.5
    dt_min: float = 5.0
    mode: str = "softmax"
    beta: float = 20.0
    alpha: float = 1.0
    c: float = 20.0
    stay_weight: float = 1.0
    persistence: float = 0.0
    avoid_nodata: bool = True

    @property
    def step_m(self) -> float:
        return self.speed_kmh * 1000.0 * self.dt_min / 60.0

    def null(self) -> "MovementModel":
        """Same model without habitat bias or persistence (unbiased random walk)."""
        return MovementModel(**{**self.__dict__, "beta": 0.0, "c": 0.0, "persistence": 0.0})


def direction_probabilities(ds: np.ndarray, valid: np.ndarray, prev_dir: np.ndarray,
                            model: MovementModel) -> np.ndarray:
    """Probabilities (n, 9) from suitability changes ``ds`` (n, 8) of the 8 moves."""
    n = ds.shape[0]
    ds = np.where(np.isfinite(ds), ds, 0.0)
    w = np.empty((n, 9))
    if model.mode == "softmax":
        logits = model.beta * ds
        if model.persistence:
            logits = logits + model.persistence * COS_TURN[prev_dir][:, 1:]
        logits = np.where(valid, logits, -np.inf)
        log_stay = math.log(model.stay_weight) if model.stay_weight > 0 else -np.inf
        m = np.maximum(logits.max(axis=1), log_stay)
        m = np.where(np.isfinite(m), m, 0.0)          # no admissible option at all
        w[:, 1:] = np.exp(logits - m[:, None])
        w[:, 0] = np.exp(log_stay - m)
    elif model.mode == "linear":
        w[:, 1:] = np.where(valid, np.maximum(0.0, model.alpha + model.c * ds), 0.0)
        w[:, 0] = model.alpha * model.stay_weight
    else:
        raise ValueError("mode must be 'softmax' or 'linear'")
    tot = w.sum(axis=1, keepdims=True)
    # agents with no admissible option stay where they are
    w[tot[:, 0] == 0, 0] = 1.0
    return w / w.sum(axis=1, keepdims=True)


@dataclass
class SimulationResult:
    hours: List[float]
    positions: Dict[float, Tuple[np.ndarray, np.ndarray]]
    start: Tuple[float, float]
    model: MovementModel
    tracks: Optional[np.ndarray] = None  # (n_tracks, n_steps+1, 2) lon/lat

    def occupancy(self, grid: ReferenceGrid, hour: float) -> np.ndarray:
        """Fraction of agents per grid cell at ``hour`` (row 0 = north)."""
        lon, lat = self.positions[hour]
        xe = grid.left + np.arange(grid.width + 1) * grid.res_x
        ye = grid.bottom + np.arange(grid.height + 1) * grid.res_y
        h, _, _ = np.histogram2d(lat, lon, bins=[ye, xe])
        return h[::-1] / max(len(lon), 1)

    def summary(self, surface: SuitabilitySurface) -> Dict[float, Dict[str, float]]:
        out = {}
        lon0, lat0 = self.start
        for h, (lon, lat) in self.positions.items():
            s = surface(lon, lat)
            d = _haversine(lon0, lat0, lon, lat)
            out[h] = {"mean_hsi": float(np.nanmean(s)) if np.isfinite(s).any() else float("nan"),
                      "median_displacement_km": float(np.median(d) / 1000.0),
                      "p95_displacement_km": float(np.percentile(d, 95) / 1000.0),
                      "frac_on_nodata": float(np.mean(~np.isfinite(s)))}
        return out


def _haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def simulate(surface: SuitabilitySurface, start: Tuple[float, float], model: MovementModel,
             hours: Sequence[float] = (1, 4, 8), n_agents: int = 5000, seed: Optional[int] = 0,
             record_tracks: int = 0) -> SimulationResult:
    """Simulate ``n_agents`` independent bears starting at ``start`` = (lon, lat)."""
    rng = np.random.default_rng(seed)
    hours = sorted(float(h) for h in hours)
    record_at = {int(round(h * 60.0 / model.dt_min)): h for h in hours}
    n_steps = max(record_at) if record_at else 0
    lon = np.full(n_agents, float(start[0]))
    lat = np.full(n_agents, float(start[1]))
    prev = np.zeros(n_agents, dtype=int)
    r = model.step_m
    tracks = None
    if record_tracks:
        tracks = np.empty((min(record_tracks, n_agents), n_steps + 1, 2))
        tracks[:, 0, 0], tracks[:, 0, 1] = lon[: len(tracks)], lat[: len(tracks)]
    positions: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    if 0 in record_at:
        positions[record_at[0]] = (lon.copy(), lat.copy())

    for step in range(1, n_steps + 1):
        s0 = surface(lon, lat)
        dlat = r * UNIT[1:, 1] / _M_PER_DEG                                   # (8,)
        dlon = r * UNIT[1:, 0][None, :] / (_M_PER_DEG * np.cos(np.radians(lat)))[:, None]
        cand_lon = lon[:, None] + dlon
        cand_lat = lat[:, None] + dlat[None, :]
        s1 = surface(cand_lon, cand_lat)
        g = surface.grid
        in_grid = ((cand_lon >= g.left) & (cand_lon <= g.right) &
                   (cand_lat >= g.bottom) & (cand_lat <= g.top))
        valid = in_grid & (np.isfinite(s1) if model.avoid_nodata else True)
        ds = s1 - s0[:, None]
        p = direction_probabilities(ds, valid, prev, model)
        u = rng.random(n_agents)[:, None]
        choice = np.minimum((np.cumsum(p, axis=1) < u).sum(axis=1), 8)
        moved = choice > 0
        idx = np.nonzero(moved)[0]
        lon[idx] = cand_lon[idx, choice[idx] - 1]
        lat[idx] = cand_lat[idx, choice[idx] - 1]
        prev = np.where(moved, choice, prev)
        if tracks is not None:
            tracks[:, step, 0], tracks[:, step, 1] = lon[: len(tracks)], lat[: len(tracks)]
        if step in record_at:
            positions[record_at[step]] = (lon.copy(), lat.copy())

    return SimulationResult(hours=hours, positions=positions, start=(float(start[0]), float(start[1])),
                            model=model, tracks=tracks)
