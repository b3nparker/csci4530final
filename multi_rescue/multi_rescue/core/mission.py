"""Mission bookkeeping shared by the ROS mission monitor and the offline sim.

States: WAITING -> RUNNING -> SUCCEEDED | TIMED_OUT

* RUNNING starts when every robot reports ready (or on ``force_start``).
* SUCCEEDED when *all* robots are within ``success_radius`` of the
  ground-truth victim position (the assignment's criterion).
* TIMED_OUT after ``timeout`` seconds of RUNNING.

It also records the milestones used to report "time to find" and
"time to confirm".
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class MissionResult:
    state: str = "WAITING"
    start_time: float | None = None
    end_time: float | None = None
    first_report_time: float | None = None
    first_reporter: str = ""
    arrival_times: dict = field(default_factory=dict)        # robot -> first time within radius
    confirm_times: dict = field(default_factory=dict)        # robot -> first visual confirmation
    final_distances: dict = field(default_factory=dict)
    reported_victim: tuple | None = None
    victim_error: float | None = None

    def rel(self, t):
        return None if t is None or self.start_time is None else round(t - self.start_time, 2)

    def summary(self) -> dict:
        return {
            "state": self.state,
            "time_to_find_s": self.rel(self.first_report_time),
            "found_by": self.first_reporter,
            "time_to_success_s": self.rel(self.end_time) if self.state == "SUCCEEDED" else None,
            "elapsed_s": self.rel(self.end_time),
            "arrival_s": {k: self.rel(v) for k, v in self.arrival_times.items()},
            "visual_confirmation_s": {k: self.rel(v) for k, v in self.confirm_times.items()},
            "final_distance_to_victim_m": {k: round(v, 2) for k, v in self.final_distances.items()},
            "reported_victim_xy": None if self.reported_victim is None else [round(c, 2) for c in self.reported_victim],
            "victim_estimate_error_m": None if self.victim_error is None else round(self.victim_error, 2),
        }


class MissionJudge:
    def __init__(self, robots: list[str], victim_xy: tuple[float, float], success_radius: float = 2.0, timeout: float = 300.0):
        self.robots = list(robots)
        self.victim = victim_xy
        self.success_radius = success_radius
        self.timeout = timeout
        self.result = MissionResult()

    @property
    def state(self) -> str:
        return self.result.state

    @property
    def finished(self) -> bool:
        return self.result.state in ("SUCCEEDED", "TIMED_OUT")

    def elapsed(self, now: float) -> float:
        r = self.result
        if r.start_time is None:
            return 0.0
        return (r.end_time if r.end_time is not None else now) - r.start_time

    def start(self, now: float) -> None:
        if self.result.state == "WAITING":
            self.result.state = "RUNNING"
            self.result.start_time = now

    def update(
        self,
        now: float,
        positions: dict,               # robot -> (x, y) ground truth (or best available)
        ready: dict | None = None,     # robot -> bool
        confirmed: dict | None = None,  # robot -> bool (visual confirmation reported by the BT)
        report: tuple | None = None,   # (reporter, x, y) latest team victim report
    ) -> str:
        r = self.result
        if r.state == "WAITING":
            if ready is not None and self.robots and all(ready.get(k, False) for k in self.robots):
                self.start(now)
            else:
                return r.state
        if self.finished:
            return r.state

        if report is not None:
            reporter, x, y = report
            if r.first_report_time is None:
                r.first_report_time, r.first_reporter = now, reporter
            r.reported_victim = (x, y)
            r.victim_error = math.hypot(x - self.victim[0], y - self.victim[1])
        for k in self.robots:
            if k in positions:
                d = math.hypot(positions[k][0] - self.victim[0], positions[k][1] - self.victim[1])
                r.final_distances[k] = d
                if d <= self.success_radius and k not in r.arrival_times:
                    r.arrival_times[k] = now
            if confirmed and confirmed.get(k) and k not in r.confirm_times:
                r.confirm_times[k] = now

        inside = [k for k in self.robots if r.final_distances.get(k, math.inf) <= self.success_radius]
        if len(inside) == len(self.robots):
            r.state, r.end_time = "SUCCEEDED", now
        elif now - r.start_time >= self.timeout:
            r.state, r.end_time = "TIMED_OUT", now
        return r.state
