"""Behaviour-tree configuration (one instance per robot).

Every field is exposed as a ROS parameter of the ``rescue_bt`` node with the
same name; nested groups use dotted names (``explore.w_gain``,
``approach.radii``...). See ``config/rescue_bt.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import math
from typing import Any, Callable

from ..core.approach import ApproachParams
from ..core.frontiers import ExploreParams


@dataclass
class VictimParams:
    arrive_radius: float = 1.2          # m, stop navigating once this close
    release_radius: float = 1.6         # m, re-approach beyond this; leaves ~0.4 m for estimate error vs the 2 m criterion
    confirm_max_dist: float = 2.5       # m, an own detection further than this from the estimate never confirms
    confirm_chi2: float = 9.21          # Mahalanobis gate (99 %, 2 dof) for "same victim"
    use_view_geometry: bool = True      # anisotropic, viewpoint-aware fusion (False: isotropic, for ablation)
    arrive_confidence: float = 2.0      # only stop early if d + k*sigma_max <= success_radius - 0.1
    success_radius: float = 2.0         # m, the assignment's criterion
    good_sigma: float = 0.25            # m, estimate good enough: skip the observation step
    view_range: float = 3.0             # m, vantage distance (the low camera needs >= ~2.5 m)
    observe_timeout: float = 4.0        # s, wait this long for a detection at a vantage point
    max_observe_attempts: int = 2       # vantage points per robot (the 2nd from another angle)
    confirm_max_range: float = 6.0      # m, an independent detection from up to here confirms
    confirm_recent: float = 3.0         # s, detection age accepted as "seeing it now"
    confirm_timeout: float = 8.0        # s, ClockTimeout around "face the victim and look" after arriving
    call_min_detections: int = 2        # own detections before calling (debounce, A4 "Wait 2")
    face_tolerance: float = 0.35        # rad, skip the turn if already roughly facing it
    rebroadcast_period: float = 1.0     # s, repeat the call until teammates acknowledge
    rebroadcast_move: float = 0.3       # m, re-broadcast when own estimate moves this much
    slot_refresh_move: float = 0.3      # m, recompute approach slot if victim estimate moves


@dataclass
class RescueConfig:
    robot_id: str = "tb3_0"
    teammates: list = field(default_factory=lambda: ["tb3_1"])
    mission_timeout: float = 300.0      # s (5 minutes)
    wait_for_mission_start: bool = True
    tick_hz: float = 10.0
    state_publish_hz: float = 2.0
    initial_sweep: bool = False         # 360 deg turn at start; off: the LiDAR is already 360 deg (see README ablation)
    initial_sweep_angle: float = 2.0 * math.pi
    look_around_angle: float = 2.0 * math.pi  # at "visual" coverage targets
    replan_period: float = 2.0          # s, re-score frontiers while driving
    switch_margin: float = 1.5          # utility gain required to abandon current target
    progress_timeout: float = 20.0      # s without getting 0.25 m closer -> blacklist (12 s gave up on doorways during Nav2 recoveries)
    goal_timeout: float = 90.0          # s per exploration goal
    blacklist_duration: float = 30.0    # s for a first failure; doubles each time the same spot fails again
    blacklist_max: float = 240.0        # s cap (300 s for every failure locked robots out of the only doorway east)
    no_target_retry: float = 1.0        # s between re-plans when nothing is left
    explore: ExploreParams = field(default_factory=ExploreParams)
    approach: ApproachParams = field(default_factory=ApproachParams)
    victim: VictimParams = field(default_factory=VictimParams)


def flatten(cfg: Any, prefix: str = "") -> dict[str, Any]:
    """{'explore.w_gain': 1.0, ...} for declaring ROS parameters."""
    out: dict[str, Any] = {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        key = f"{prefix}{f.name}"
        if is_dataclass(value):
            out.update(flatten(value, key + "."))
        elif isinstance(value, tuple):
            out[key] = list(value)
        else:
            out[key] = value
    return out


def load(get: Callable[[str, Any], Any], cfg: RescueConfig | None = None) -> RescueConfig:
    """Fill a config from ``get(name, default)`` (e.g. a ROS parameter getter)."""
    cfg = cfg or RescueConfig()

    def fill(obj: Any, prefix: str) -> None:
        for f in fields(obj):
            current = getattr(obj, f.name)
            key = f"{prefix}{f.name}"
            if is_dataclass(current):
                fill(current, key + ".")
                continue
            default = list(current) if isinstance(current, tuple) else current
            value = get(key, default)
            if isinstance(current, tuple):
                value = tuple(value)
            elif isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, list):
                value = [v for v in value if v != ""]
            setattr(obj, f.name, value)

    fill(cfg, "")
    return cfg
