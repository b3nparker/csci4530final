"""Fusing victim observations from both robots (Gaussian, viewpoint-aware).

Each observation is a 2-D Gaussian (see core/victim_geometry.py): long along
the camera's line of sight, thin across it. Fusion is in information form,
so two views from different directions triangulate the victim even when
each view alone has a poor range.

Consecutive frames from the same spot share the same systematic error (box
bias, camera pitch) and must not be counted as independent: observations
are grouped into viewpoint bins (camera position 0.5 m, bearing 20 deg).
Each bin contributes its mean with a *single* observation's covariance.

* ``add`` takes this robot's own detections.
* ``set_external`` takes a teammate's broadcast estimate (mean + covariance);
  a newer report from the same teammate replaces the older one.
* ``own_estimate`` / ``own_covariance`` use only this robot's camera. That is
  what the robot broadcasts, so a teammate's estimate is never echoed back.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

GATE_CHI2 = 16.0        # ~99.97 % for 2 dof: reject only clear outliers
GATE_MIN_DIST = 0.75    # m, always accept observations this close to the estimate


def isotropic_cov(range_m: float) -> np.ndarray:
    """Fallback when no viewpoint is known (old messages, tests)."""
    s = 0.05 + 0.15 * (range_m if math.isfinite(range_m) else 5.0)
    return np.eye(2) * s * s


@dataclass
class Observation:
    x: float
    y: float
    range: float
    stamp: float
    source: str
    cov: np.ndarray | None = None
    viewpoint: tuple | None = None  # camera (x, y) when observed

    def __post_init__(self):
        self.cov = isotropic_cov(self.range) if self.cov is None else np.asarray(self.cov, dtype=float).reshape(2, 2)

    @property
    def mean(self) -> np.ndarray:
        return np.array([self.x, self.y])


def fuse(items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    if not items:
        return None
    info = np.zeros((2, 2))
    vec = np.zeros(2)
    for mean, cov in items:
        inv = np.linalg.inv(cov)
        info += inv
        vec += inv @ mean
    cov = np.linalg.inv(info)
    return cov @ vec, cov


def mahalanobis2(a: np.ndarray, b: np.ndarray, cov: np.ndarray) -> float:
    d = a - b
    return float(d @ np.linalg.solve(cov, d))


class VictimEstimator:
    def __init__(self, max_obs: int = 400, bin_pos: float = 0.5, bin_bearing: float = math.radians(20)):
        self.max_obs = max_obs
        self.bin_pos = bin_pos
        self.bin_bearing = bin_bearing
        self.obs: list[Observation] = []
        self.external: dict[str, Observation] = {}
        self.rejected = 0
        self.first_stamp: float | None = None
        self.first_source: str | None = None

    # ------------------------------------------------------------ fusion
    def _binned(self, observations: list[Observation]) -> list[tuple[np.ndarray, np.ndarray]]:
        bins: dict[tuple, list[Observation]] = {}
        for o in observations:
            if o.viewpoint is None:
                key = ("solo", id(o))
            else:
                vx, vy = o.viewpoint
                b = math.atan2(o.y - vy, o.x - vx)
                key = (o.source, round(vx / self.bin_pos), round(vy / self.bin_pos), round(b / self.bin_bearing))
            bins.setdefault(key, []).append(o)
        out = []
        for group in bins.values():
            mean = np.mean([o.mean for o in group], axis=0)
            cov = np.mean([o.cov for o in group], axis=0)  # correlated errors: no 1/N
            out.append((mean, cov))
        return out

    def _fused(self, own_only: bool = False):
        items = self._binned(self.obs)
        if not own_only:
            items += [(o.mean, o.cov) for o in self.external.values()]
        return fuse(items)

    # ------------------------------------------------------------ queries
    @property
    def known(self) -> bool:
        return bool(self.obs or self.external)

    @property
    def estimate(self) -> tuple[float, float] | None:
        f = self._fused()
        return None if f is None else (float(f[0][0]), float(f[0][1]))

    @property
    def covariance(self) -> np.ndarray | None:
        f = self._fused()
        return None if f is None else f[1]

    @property
    def own_estimate(self) -> tuple[float, float] | None:
        f = self._fused(own_only=True)
        return None if f is None else (float(f[0][0]), float(f[0][1]))

    @property
    def own_covariance(self) -> np.ndarray | None:
        f = self._fused(own_only=True)
        return None if f is None else f[1]

    @property
    def sigma_max(self) -> float:
        """1-sigma along the worst direction of the fused estimate (m)."""
        c = self.covariance
        return math.inf if c is None else float(math.sqrt(max(np.linalg.eigvalsh(c))))

    @property
    def best_range(self) -> float:
        return min((o.range for o in self.obs + list(self.external.values())), default=math.inf)

    @property
    def own_best_range(self) -> float:
        return min((o.range for o in self.obs), default=math.inf)

    @property
    def sources(self) -> set[str]:
        return {o.source for o in self.obs} | set(self.external)

    def matches(self, x: float, y: float, radius: float = 1.0, cov=None, chi2: float = 9.21, max_dist: float = 3.0) -> bool:
        """Is (x, y) the same victim? With ``cov`` (the observation's
        covariance) this is a Mahalanobis test against the fused estimate;
        without, a plain radius check."""
        f = self._fused()
        if f is None:
            return False
        mean, est_cov = f
        p = np.array([x, y])
        dist = float(np.linalg.norm(p - mean))
        if cov is None:
            return dist <= radius
        if dist > max_dist:
            return False
        return dist <= GATE_MIN_DIST or mahalanobis2(p, mean, est_cov + np.asarray(cov)) <= chi2

    # ------------------------------------------------------------ updates
    def _gate_ok(self, o: Observation) -> bool:
        f = self._fused()
        if f is None:
            return True
        mean, cov = f
        if np.linalg.norm(o.mean - mean) <= GATE_MIN_DIST:
            return True
        return mahalanobis2(o.mean, mean, cov + o.cov) <= GATE_CHI2

    def _first(self, o: Observation) -> None:
        if self.first_stamp is None:
            self.first_stamp = o.stamp
            self.first_source = o.source

    def add(self, o: Observation) -> bool:
        """Add one of this robot's own detections."""
        if not self._gate_ok(o):
            self.rejected += 1
            return False
        self._first(o)
        self.obs.append(o)
        if len(self.obs) > self.max_obs:
            worst = max(range(len(self.obs)), key=lambda i: np.trace(self.obs[i].cov))
            self.obs.pop(worst)
        return True

    def set_external(self, o: Observation) -> bool:
        """Insert/replace a teammate's broadcast estimate."""
        previous = self.external.pop(o.source, None)
        if not self._gate_ok(o):
            if previous is not None:
                self.external[o.source] = previous
            self.rejected += 1
            return False
        self._first(o)
        self.external[o.source] = o
        return True

