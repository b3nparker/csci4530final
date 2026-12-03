"""py_trees behaviours for the two-robot search-and-confirm mission.

All behaviours share a :class:`Context` (config, IO adapter, planner) and talk
to each other only through the blackboard, under the robot's namespace
(``/<robot_id>/...``).  Leaves are kept small; the interesting decisions
(priorities, preemption, recovery) live in the tree structure in
``tree.py``.
"""

from __future__ import annotations

import math

import py_trees
import py_trees.decorators
from py_trees.common import Access, Status

from ..core.approach import ApproachParams, choose_slot, slot_conflicts
from ..core.grid import line_of_sight
from ..core.frontiers import BlacklistEntry, FrontierPlanner, PlanningGrid, Teammate
from ..core.grid import wrap_angle
from ..core.victim import Observation, VictimEstimator
from ..core.victim_geometry import observation_cov
from .config import RescueConfig
from .interfaces import DebugInfo, GoalStatus, MissionState, RobotIO, TeamState, VictimReport

TEAM_STALE_S = 5.0


def detection_observation(d, source: str, use_geometry: bool = True) -> Observation:
    """Camera detection -> Gaussian observation (long along the line of sight)."""
    if use_geometry and d.cam_x is not None and d.sigma_r is not None:
        cam = (d.cam_x, d.cam_y)
        cov = observation_cov(cam, (d.x, d.y), d.sigma_r, d.sigma_b if d.sigma_b is not None else 0.03)
        return Observation(d.x, d.y, d.range, d.stamp, source, cov=cov, viewpoint=cam)
    return Observation(d.x, d.y, d.range, d.stamp, source)


def report_observation(r, use_geometry: bool = True) -> Observation:
    cov = None
    if use_geometry and r.cov is not None:
        xx, xy, yy = r.cov
        cov = [[xx, xy], [xy, yy]]
    return Observation(r.x, r.y, r.range, r.stamp, r.reporter, cov=cov)


def cov_tuple(cov) -> tuple | None:
    return None if cov is None else (float(cov[0][0]), float(cov[0][1]), float(cov[1][1]))


class Context:
    def __init__(self, cfg: RescueConfig, io: RobotIO):
        self.cfg = cfg
        self.io = io
        self.planner = FrontierPlanner(cfg.explore)


def blackboard_defaults(cfg: RescueConfig) -> dict:
    return {
        "mission": None,          # MissionStatus from the monitor
        "start_time": None,       # float, when this robot's mission clock started
        "outcome": "",
        "ready": False,
        "pose": None,             # Pose2D in the global map frame
        "grid": None,             # merged GridMap
        "coverage": None,         # camera-coverage GridMap (same geometry)
        "team": {},               # robot_id -> TeamState
        "victim": VictimEstimator(),
        "last_own_detection": None,
        "mode": "INIT",
        "nav_goal": None,         # (x, y) currently commanded, broadcast to teammates
        "explore_target": None,   # core.frontiers.Candidate
        "blacklist": [],
        "search_level": 1,        # camera-coverage pass (coverage.py): 1 = never-seen places
        "sweep_done": not cfg.initial_sweep,
        "approach_slot": None,    # core.approach.Slot
        "slot_victim_ref": None,
        "bad_slots": [],
        "observe_attempts": 0,
        "viewpoints": [],         # (x, y) vantage points already used
        "view_slot": None,
        "at_victim": False,
        "confirmed": False,
        "confirm_attempted": False,
        "confirm_reported": False,
        "called_by": [],          # teammates whose /victim_found reached us (Read Topic)
        "confirmed_by": [],       # teammates whose /victim_confirmed reached us
        "last_call_time": -math.inf,
        "last_call_pos": None,
    }


def init_blackboard(cfg: RescueConfig) -> None:
    client = py_trees.blackboard.Client(name="init", namespace="/" + cfg.robot_id)
    for key, value in blackboard_defaults(cfg).items():
        client.register_key(key=key, access=Access.WRITE)
        setattr(client, key, value)


class RescueBehaviour(py_trees.behaviour.Behaviour):
    """Base: holds the context and a namespaced blackboard client."""

    READS: tuple = ()
    WRITES: tuple = ()

    def __init__(self, name: str, ctx: Context):
        super().__init__(name=name)
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.io = ctx.io
        self.bb = self.attach_blackboard_client(name=name, namespace="/" + ctx.cfg.robot_id)
        for key in self.WRITES:
            self.bb.register_key(key=key, access=Access.WRITE)
        for key in self.READS:
            if key not in self.WRITES:
                self.bb.register_key(key=key, access=Access.READ)

    def teammates(self) -> list[Teammate]:
        now = self.io.now()
        out = []
        for rid, st in self.bb.team.items():
            if rid == self.cfg.robot_id or now - st.stamp > TEAM_STALE_S:
                continue
            out.append(Teammate(rid, st.pose.x, st.pose.y, st.goal))
        return out


# =====================================================================
# Sensing: copy the latest data from the IO adapter onto the blackboard
# =====================================================================
class Mission2BB(RescueBehaviour):
    WRITES = ("mission",)

    def update(self):
        self.bb.mission = self.io.get_mission()
        return Status.SUCCESS


class Map2BB(RescueBehaviour):
    WRITES = ("grid", "coverage")

    def update(self):
        grid = self.io.get_map()
        if grid is not None:
            self.bb.grid = grid
            cov = self.io.get_coverage()
            self.bb.coverage = cov if grid.same_geometry(cov) else None
        return Status.SUCCESS


class Pose2BB(RescueBehaviour):
    WRITES = ("pose",)

    def update(self):
        pose = self.io.get_pose()
        if pose is not None:
            self.bb.pose = pose
        return Status.SUCCESS


class Team2BB(RescueBehaviour):
    WRITES = ("team",)

    def update(self):
        self.bb.team = dict(self.io.get_team())
        return Status.SUCCESS


class Victim2BB(RescueBehaviour):
    """Read Topic -> blackboard for the victim: own camera ``detections``,
    teammates' ``/victim_found`` (calls) and ``/victim_confirmed`` (answers).
    All are fused into one estimate; also checks whether this robot's own
    camera has now confirmed the victim."""

    WRITES = ("victim", "last_own_detection", "confirmed", "called_by", "confirmed_by")

    def update(self):
        est: VictimEstimator = self.bb.victim
        rid = self.cfg.robot_id
        was_known = est.known
        geo = self.cfg.victim.use_view_geometry
        for d in self.io.pop_detections():
            if est.add(detection_observation(d, rid, geo)):
                self.bb.last_own_detection = d
        for r in self.io.pop_victim_reports():
            if r.reporter == rid:
                continue
            est.set_external(report_observation(r, geo))
            key = "called_by" if r.request_assistance else "confirmed_by"
            if r.reporter not in getattr(self.bb, key):
                setattr(self.bb, key, getattr(self.bb, key) + [r.reporter])
                if not r.request_assistance:
                    self.io.log(f"{r.reporter} confirmed the victim at ({r.x:.2f}, {r.y:.2f})")
        if est.known and not was_known:
            x, y = est.estimate
            who = "my camera" if est.first_source == rid else est.first_source
            self.io.log(f"victim located at ({x:.2f}, {y:.2f}) by {who}")
        self._passive_confirm(est)
        return Status.SUCCESS

    def _passive_confirm(self, est: VictimEstimator) -> None:
        """Confirmed = this robot's own camera independently detected a person
        at the team's victim estimate. The Waffle camera sits ~0.1 m above
        the floor and sees mostly legs up close, so detections made during
        the approach (up to ``confirm_max_range``) count."""
        if self.bb.confirmed or not est.known:
            return
        d = self.bb.last_own_detection
        vp = self.cfg.victim
        if d is None or self.io.now() - d.stamp > vp.confirm_recent or d.range > vp.confirm_max_range:
            return
        # A robot's own detections always "match" an estimate it created
        # itself, so the finder needs a teammate's report or a second look
        # (several detections) before it counts as confirmed.
        if est.first_source == self.cfg.robot_id and not est.external and len(est.obs) < 3:
            return
        cov = detection_observation(d, self.cfg.robot_id, self.cfg.victim.use_view_geometry).cov
        if est.matches(d.x, d.y, cov=cov, chi2=vp.confirm_chi2, max_dist=vp.confirm_max_dist):
            self.bb.confirmed = True
            if est.first_source == self.cfg.robot_id:
                self.io.log(f"own detection of the victim is consistent (seen again from {d.range:.1f} m)")
            else:
                self.io.log(
                    f"victim CONFIRMED: my camera independently detected it at the location "
                    f"{est.first_source} reported (from {d.range:.1f} m)"
                )


class ReadyCheck(RescueBehaviour):
    READS = ("pose", "grid")
    WRITES = ("ready",)

    def update(self):
        self.bb.ready = self.bb.pose is not None and self.bb.grid is not None and self.io.nav_ready()
        return Status.SUCCESS


class ReportState(RescueBehaviour):
    """Broadcast this robot's state to the team (and the mission monitor)."""

    READS = ("pose", "mode", "ready", "nav_goal", "victim", "at_victim", "confirmed")

    def __init__(self, name, ctx):
        super().__init__(name, ctx)
        self._next = 0.0

    def update(self):
        now = self.io.now()
        if now < self._next or self.bb.pose is None:
            return Status.SUCCESS
        self._next = now + 1.0 / max(self.cfg.state_publish_hz, 0.1)
        est = self.bb.victim
        self.io.publish_state(
            TeamState(
                robot_id=self.cfg.robot_id,
                stamp=now,
                pose=self.bb.pose,
                mode=self.bb.mode,
                ready=self.bb.ready,
                goal=self.bb.nav_goal,
                victim_known=est.known,
                victim=est.estimate,
                at_victim=self.bb.at_victim,
                confirmed=self.bb.confirmed,
            )
        )
        return Status.SUCCESS


# =====================================================================
# Mission gating
# =====================================================================
class MissionOver(RescueBehaviour):
    READS = ("mission", "start_time")
    WRITES = ("outcome",)

    def update(self):
        m = self.bb.mission
        if m is not None and m.state in (MissionState.SUCCEEDED, MissionState.TIMED_OUT, MissionState.ABORTED):
            if self.bb.outcome != m.state.value:
                self.io.log(f"mission over: {m.state.value}")
            self.bb.outcome = m.state.value
            return Status.SUCCESS
        start = self.bb.start_time
        if start is not None and self.io.now() - start > self.cfg.mission_timeout:
            if not self.bb.outcome:
                self.io.log("mission timeout reached (local clock)", "warn")
            self.bb.outcome = "TIMED_OUT"
            return Status.SUCCESS
        return Status.FAILURE


class MissionRunning(RescueBehaviour):
    READS = ("ready", "mission")
    WRITES = ("start_time",)

    def update(self):
        if not self.bb.ready:
            self.feedback_message = "waiting for map, pose and Nav2"
            return Status.FAILURE
        start = self.io.now()
        if self.cfg.wait_for_mission_start:
            m = self.bb.mission
            if m is None or m.state != MissionState.RUNNING:
                self.feedback_message = "waiting for mission start"
                return Status.FAILURE
            start = m.start_time
        if self.bb.start_time is None:
            self.bb.start_time = start
            self.io.log("mission started")
        return Status.SUCCESS


class Halt(RescueBehaviour):
    WRITES = ("mode", "nav_goal")

    def initialise(self):
        self.io.cancel_all()

    def update(self):
        self.bb.mode = "DONE"
        self.bb.nav_goal = None
        return Status.RUNNING


class Idle(RescueBehaviour):
    WRITES = ("mode", "nav_goal")

    def __init__(self, name, ctx, mode: str):
        super().__init__(name, ctx)
        self.mode = mode

    def update(self):
        self.bb.mode = self.mode
        self.bb.nav_goal = None
        return Status.RUNNING


class AlwaysSucceed(py_trees.behaviour.Behaviour):
    def update(self):
        return Status.SUCCESS


# =====================================================================
# Generic action leaves
# =====================================================================
class SpinAction(RescueBehaviour):
    """Rotate in place with Nav2's ``spin`` behaviour. Always ends in SUCCESS
    once the action finishes (a failed spin is not worth aborting for)."""

    WRITES = ("mode", "nav_goal")

    def __init__(self, name, ctx, mode: str):
        super().__init__(name, ctx)
        self.mode = mode
        self.goal_id = None

    def angle(self) -> float | None:
        raise NotImplementedError

    def on_done(self, status: GoalStatus) -> None:
        pass

    def initialise(self):
        self.goal_id = None
        self.active = False
        self._angle = self.angle()

    def update(self):
        if self._angle is None:
            return Status.SUCCESS
        if self.goal_id is None:
            self.goal_id = self.io.send_spin(self._angle)
            self.active = True
            self.bb.mode = self.mode
            self.bb.nav_goal = None
        st = self.io.goal_status(self.goal_id)
        if st.done:
            self.active = False
            self.on_done(st)
            return Status.SUCCESS
        return Status.RUNNING

    def terminate(self, new_status):
        # py_trees also calls terminate(INVALID) on already-finished leaves
        # when a parent resets, so only cancel a goal we still own.
        if new_status == Status.INVALID and getattr(self, "active", False):
            self.io.cancel_goal(self.goal_id)
            self.active = False


class NavigateTo(RescueBehaviour):
    """Drive to a pose read from the blackboard via Nav2 ``navigate_to_pose``.

    Re-sends if the target moves, cancels if preempted by a higher-priority
    branch (status INVALID). Subclasses supply ``target()``.
    """

    WRITES = ("mode", "nav_goal")
    RESEND_DISTANCE = 0.3

    def __init__(self, name, ctx, mode: str):
        super().__init__(name, ctx)
        self.mode = mode
        self.goal_id = None
        self.sent = None

    def target(self):
        raise NotImplementedError

    def on_success(self):
        pass

    def initialise(self):
        self.goal_id = None
        self.sent = None
        self.active = False

    def update(self):
        goal = self.target()
        if goal is None:
            self._release()
            return Status.FAILURE
        if self.sent is None or math.hypot(goal[0] - self.sent[0], goal[1] - self.sent[1]) > self.RESEND_DISTANCE:
            self.goal_id = self.io.send_nav_goal(*goal)
            self.active = True
            self.sent = goal
            self.bb.nav_goal = (goal[0], goal[1])
        self.bb.mode = self.mode
        st = self.io.goal_status(self.goal_id)
        if st == GoalStatus.SUCCEEDED:
            self.active = False
            self.on_success()
            return Status.SUCCESS
        if st.done:
            self.active = False
            self.feedback_message = f"navigation {st.value}"
            return Status.FAILURE
        return Status.RUNNING

    def _release(self):
        if getattr(self, "active", False):
            self.io.cancel_goal(self.goal_id)
            self.active = False

    def terminate(self, new_status):
        if new_status == Status.INVALID:
            self._release()


# =====================================================================
# Exploration
# =====================================================================
class SweepDone(RescueBehaviour):
    READS = ("sweep_done",)

    def update(self):
        return Status.SUCCESS if self.bb.sweep_done else Status.FAILURE


class InitialSweep(SpinAction):
    """One 360 degree turn at the start: seeds SLAM and sweeps the camera."""

    WRITES = SpinAction.WRITES + ("sweep_done",)

    def __init__(self, name, ctx):
        super().__init__(name, ctx, mode="SWEEPING")

    def angle(self):
        return self.cfg.initial_sweep_angle

    def on_done(self, status):
        self.bb.sweep_done = True


class _RawManeuver:
    """Timed raw-velocity steps [(v, w, seconds), ...] driven from update()."""

    def __init__(self, io, steps):
        self.io, self.steps, self.t0 = io, list(steps), None

    def tick(self) -> bool:
        """Send the current step; True while running, False when finished."""
        now = self.io.now()
        while self.steps:
            v, w, dur = self.steps[0]
            if self.t0 is None:
                self.t0 = now
            if now - self.t0 < dur:
                self.io.send_velocity(v, w)
                return True
            self.steps.pop(0)
            self.t0 = None
        self.io.send_velocity(0.0, 0.0)
        return False

    def stop(self):
        self.steps = []
        self.io.send_velocity(0.0, 0.0)


class Unstick(RescueBehaviour):
    """Watchdog for a wedged robot. Gazebo: tb3_1 sat at (5.45, 4.55) for
    100+ s; Nav2 refused to plan, back up or spin (the robot was inside the
    inflated obstacle), so even a Nav2 backup left it in place to the cm.
    If the robot moved less than ``MIN_MOVE`` in ``WINDOW`` s while it was
    supposed to be moving: drive out with raw velocity commands (reverse,
    turn, creep forward) and ban the goal it was stuck on, so it does not
    drive straight back into the same trap.

    Returns ``idle_status`` when not stuck and RUNNING while escaping.
    """

    READS = ("pose", "at_victim", "mode", "nav_goal", "blacklist")
    WRITES = ("mode", "nav_goal", "blacklist")
    WINDOW = 35.0
    MIN_MOVE = 0.4
    COOLDOWN = 15.0
    BAN_S = 120.0
    STILL_OK = ("AT_VICTIM", "NO_TARGETS", "WAITING", "DONE", "INIT", "BOOTSTRAP_MAP")  # still on purpose
    ESCAPES = (
        [(-0.12, 0.0, 2.5), (0.0, 0.8, 2.0), (0.10, 0.0, 1.5)],   # back out, turn left, creep
        [(-0.12, 0.0, 2.5), (0.0, -0.8, 2.0), (0.10, 0.0, 1.5)],  # same, turning right
        [(0.10, 0.0, 2.0), (0.0, 0.8, 4.0)],                      # forward, then turn around
    )

    def __init__(self, name, ctx, idle_status=Status.SUCCESS):
        super().__init__(name, ctx)
        self.idle_status = idle_status
        self.samples: list = []
        self.last_tick = -math.inf
        self.cooldown_until = -math.inf
        self.maneuver = None
        self.attempt = 0

    def _stuck(self, now, pose) -> bool:
        if now - self.last_tick > 2.0:  # branch was not active: restart the window
            self.samples = []
        self.last_tick = now
        self.samples.append((now, pose.x, pose.y))
        self.samples = [s for s in self.samples if now - s[0] <= self.WINDOW + 1.0]
        if now < self.cooldown_until or now - self.samples[0][0] < self.WINDOW:
            return False
        return max(math.hypot(x - pose.x, y - pose.y) for _, x, y in self.samples) < self.MIN_MOVE

    def update(self):
        now, pose = self.io.now(), self.bb.pose
        if self.maneuver is not None:
            if self.maneuver.tick():
                return Status.RUNNING
            self.maneuver = None
            self.cooldown_until = now + self.COOLDOWN
            self.samples = []
            return self.idle_status
        if self.bb.at_victim or self.bb.mode in self.STILL_OK:
            self.samples = []
            return self.idle_status
        if pose is None or not self._stuck(now, pose):
            return self.idle_status
        goal = self.bb.nav_goal
        if goal is not None:
            self.bb.blacklist = [e for e in self.bb.blacklist if e.until > now] + [BlacklistEntry(goal[0], goal[1], now + self.BAN_S)]
        steps = self.ESCAPES[self.attempt % len(self.ESCAPES)]
        self.attempt += 1
        self.io.log(
            f"stuck at ({pose.x:.2f}, {pose.y:.2f}): moved < {self.MIN_MOVE} m in {self.WINDOW:.0f} s; "
            f"driving out (escape {self.attempt})" + (f", banning goal ({goal[0]:.1f}, {goal[1]:.1f})" if goal else ""),
            "warn",
        )
        self.io.cancel_all()
        self.bb.mode = "UNSTICKING"
        self.bb.nav_goal = None
        self.maneuver = _RawManeuver(self.io, steps)
        self.maneuver.tick()
        return Status.RUNNING

    def terminate(self, new_status):
        if new_status == Status.INVALID and self.maneuver is not None:
            self.maneuver.stop()
            self.maneuver = None


class BootstrapMap(RescueBehaviour):
    """Gazebo: sometimes SLAM's first scan is nearly empty (2-3 m2 free) and,
    with the robot standing still, slam_toolbox never processes another scan
    (it needs motion), so no frontier ever appears and nobody moves. Turn in
    place until the map has some free space; SUCCESS once it has."""

    READS = ("grid",)
    WRITES = ("mode", "nav_goal")
    MIN_FREE_M2 = 8.0  # 15 cost three 14 s turns at every start; 9-13 m2 already has frontiers
    SPIN_S = 10.0     # ~1.3 turns at 0.8 rad/s
    REST_S = 3.0      # wait for SLAM to publish before turning again

    def __init__(self, name, ctx):
        super().__init__(name, ctx)
        self.maneuver = None
        self.rest_until = -math.inf

    def update(self):
        grid, now = self.bb.grid, self.io.now()
        free = 0.0 if grid is None else float(grid.free_mask().sum()) * grid.resolution**2
        if self.maneuver is not None:
            if free < self.MIN_FREE_M2 and self.maneuver.tick():
                return Status.RUNNING
            self.maneuver.stop()
            self.maneuver = None
            self.rest_until = now + self.REST_S
        if free >= self.MIN_FREE_M2 or grid is None:
            return Status.SUCCESS
        if now < self.rest_until:
            return Status.SUCCESS  # let the normal branch try with what we have
        self.io.log(f"map has only {free:.1f} m2 free: turning in place so SLAM gets new scans", "warn")
        self.io.cancel_all()
        self.bb.mode = "BOOTSTRAP_MAP"
        self.bb.nav_goal = None
        self.maneuver = _RawManeuver(self.io, [(0.0, 0.8, self.SPIN_S)])
        self.maneuver.tick()
        return Status.RUNNING

    def terminate(self, new_status):
        if new_status == Status.INVALID and self.maneuver is not None:
            self.maneuver.stop()
            self.maneuver = None


class SelectFrontier(RescueBehaviour):
    """Pick the best frontier / vantage point. When nothing is left and the
    victim is still missing, start another search pass (places seen fewer
    than N times) instead of idling: a low camera can miss a person."""

    READS = ("grid", "coverage", "pose", "team", "blacklist", "victim")
    WRITES = ("explore_target", "search_level")
    MAX_LEVEL = 4
    MIN_FREE_M2 = 15.0  # below this the map is still being built

    def __init__(self, name, ctx):
        super().__init__(name, ctx)
        self.retry_at = -math.inf
        self.next_map_warn = -math.inf

    def update(self):
        now = self.io.now()
        if now < self.retry_at:
            return Status.FAILURE
        grid, pose = self.bb.grid, self.bb.pose
        if grid is None or pose is None:
            return Status.FAILURE
        cands = self.ctx.planner.evaluate(
            grid, pose, self.teammates(), self.bb.coverage, self.bb.blacklist, now, level=self.bb.search_level
        )
        # escalate only if coverage is really exhausted, not because this
        # robot cannot currently plan anywhere or the map has not arrived yet
        # (Gazebo: both robots jumped to pass 4 before SLAM's first map)
        known_free_m2 = float(grid.free_mask().sum()) * grid.resolution**2
        if not cands and known_free_m2 < self.MIN_FREE_M2 and now >= self.next_map_warn:
            self.next_map_warn = now + 5.0
            self.io.log(f"waiting for the map: only {known_free_m2:.1f} m2 known free", "warn")
        while (not cands and self.bb.coverage is not None and self.bb.search_level < self.MAX_LEVEL
               and self.ctx.planner.last_reachable_cells > 200 and known_free_m2 >= self.MIN_FREE_M2):
            self.bb.search_level = self.bb.search_level + 1
            self.io.log(f"search pass {self.bb.search_level}: revisiting places seen fewer than {self.bb.search_level} times")
            cands = self.ctx.planner.evaluate(
                grid, pose, self.teammates(), self.bb.coverage, self.bb.blacklist, now, level=self.bb.search_level
            )
        best = cands[0] if cands else None
        self.io.publish_debug(DebugInfo(candidates=cands[:25], target=best, victim=self.bb.victim.estimate))
        if best is None:
            self.retry_at = now + self.cfg.no_target_retry
            self.bb.explore_target = None
            self.feedback_message = "no frontiers or unseen regions left"
            return Status.FAILURE
        self.bb.explore_target = best
        self.feedback_message = f"{best.kind} at ({best.x:.1f}, {best.y:.1f}) U={best.score:.1f}"
        return Status.SUCCESS


class GoToFrontier(RescueBehaviour):
    """Navigate to the selected target while watching for reasons to stop:

    * SUCCESS when Nav2 arrives, when the target has been explored by anyone
      (gain below threshold), or when a clearly better target appears;
      the goal is *not* cancelled then, so the next goal preempts it
      smoothly instead of stopping the robot.
    * FAILURE (and blacklist the target) on Nav2 failure, no progress, or
      timeout.
    """

    READS = ("explore_target", "grid", "coverage", "pose", "team", "search_level")
    WRITES = ("blacklist", "mode", "nav_goal")

    MEMORY_S = 120.0  # s; how long a stalled attempt counts against a re-selected target

    def __init__(self, name, ctx):
        super().__init__(name, ctx)
        self.goal_id = None
        self.target = None
        # Stall time carried across attempts at the same target, so switching
        # to a nearby target and back cannot reset the no-progress clock
        # (seen in Gazebo: one unreachable frontier re-chosen for 2 minutes).
        self._memory: dict = {}
        self._failures: list = []

    @staticmethod
    def _key(t):
        return (round(t.x / 0.5), round(t.y / 0.5))

    def initialise(self):
        now = self.io.now()
        self.target = self.bb.explore_target
        self.goal_id = None
        self.active = False
        self.t0 = now
        self.best_d = math.inf
        self.last_progress = now
        self.next_check = now + self.cfg.replan_period
        if self.target is not None:
            mem = self._memory.get(self._key(self.target))
            if mem is not None and now - mem[2] < self.MEMORY_S:
                self.best_d, self.last_progress = mem[0], now - mem[1]

    def _remember(self, arrived: bool):
        if self.target is None:
            return
        now, key = self.io.now(), self._key(self.target)
        if arrived:
            self._memory.pop(key, None)
        else:
            self._memory[key] = (self.best_d, max(0.0, now - self.last_progress), now)

    def _blacklist(self, why: str):
        t, now = self.target, self.io.now()
        # Escalating ban: a doorway that fails once during a slow recovery is
        # retried soon; a spot that keeps failing is banned for longer.
        n = 1 + sum(1 for fx, fy in self._failures if math.hypot(fx - t.x, fy - t.y) < 1.0)
        self._failures.append((t.x, t.y))
        duration = min(self.cfg.blacklist_duration * 2 ** (n - 1), self.cfg.blacklist_max)
        self.bb.blacklist = [b for b in self.bb.blacklist if b.until > now] + [BlacklistEntry(t.x, t.y, now + duration)]
        self._memory.pop(self._key(t), None)
        self.feedback_message = f"blacklisted ({why})"
        self.io.log(f"target ({t.x:.1f}, {t.y:.1f}) blacklisted for {duration:.0f} s: {why} (failure {n} here)", "warn")

    def update(self):
        t = self.target
        if t is None:
            return Status.FAILURE
        now = self.io.now()
        if self.goal_id is None:
            self.goal_id = self.io.send_nav_goal(t.x, t.y, t.yaw)
            self.active = True
            self.bb.nav_goal = (t.x, t.y)
        self.bb.mode = "EXPLORING" if t.kind == "frontier" else "VISUAL_SEARCH"
        st = self.io.goal_status(self.goal_id)
        if st == GoalStatus.SUCCEEDED:
            self.active = False
            return Status.SUCCESS
        if st.done:
            self.active = False
            self._blacklist(f"navigation {st.value}")
            return Status.FAILURE

        pose = self.bb.pose
        if pose is not None:
            d = math.hypot(pose.x - t.x, pose.y - t.y)
            if d < self.best_d - 0.25:
                self.best_d, self.last_progress = d, now
        if now - self.last_progress > self.cfg.progress_timeout:
            self._blacklist("no progress")
            self._release()
            return Status.FAILURE
        if now - self.t0 > self.cfg.goal_timeout:
            self._blacklist("timeout")
            self._release()
            return Status.FAILURE

        if now >= self.next_check and self.bb.grid is not None and pose is not None:
            self.next_check = now + self.cfg.replan_period
            p = self.ctx.planner
            lvl = self.bb.search_level
            remaining = p.target_gain(self.bb.grid, self.bb.coverage, t.x, t.y, t.kind, lvl, t.focus)
            if remaining < p.p.min_gain_m2:
                self.feedback_message = "target already explored"
                self._handover()
                return Status.SUCCESS
            cands = p.evaluate(self.bb.grid, pose, self.teammates(), self.bb.coverage, self.bb.blacklist, now, level=lvl)
            if cands:
                cur = [c for c in cands if math.hypot(c.x - t.x, c.y - t.y) < 0.75]
                cur_score = max((c.score for c in cur), default=-math.inf)
                top = cands[0]
                if math.hypot(top.x - t.x, top.y - t.y) >= 0.75 and top.score > cur_score + self.cfg.switch_margin:
                    self.feedback_message = "better target available"
                    self._handover()
                    return Status.SUCCESS
        return Status.RUNNING

    def _handover(self):
        # Leave the Nav2 goal running: the next target's goal preempts it, so
        # the robot keeps moving instead of stopping between targets.
        self.active = False

    def _release(self):
        if getattr(self, "active", False):
            self.io.cancel_goal(self.goal_id)
            self.active = False

    def terminate(self, new_status):
        self._remember(arrived=self.goal_id is not None and self.io.goal_status(self.goal_id) == GoalStatus.SUCCEEDED)
        if new_status == Status.INVALID:
            self._release()


class LookAroundIfVisual(SpinAction):
    """At a camera-coverage vantage point, turn to face the unseen region."""

    READS = ("explore_target", "grid", "coverage", "pose", "search_level")
    NEAR = 1.0  # m; skip if the robot never got there (target failed/skipped)

    def __init__(self, name, ctx):
        super().__init__(name, ctx, mode="LOOKING_AROUND")

    def angle(self):
        t, pose = self.bb.explore_target, self.bb.pose
        if t is None or t.kind != "visual" or t.focus is None or self.bb.grid is None or pose is None:
            return None
        if pose.distance_to(t.x, t.y) > self.NEAR:
            return None
        remaining = self.ctx.planner.target_gain(
            self.bb.grid, self.bb.coverage, t.x, t.y, "visual", self.bb.search_level, t.focus
        )
        if remaining < self.ctx.planner.p.min_gain_m2:
            return None
        a = wrap_angle(math.atan2(t.focus[1] - pose.y, t.focus[0] - pose.x) - pose.yaw)
        return None if abs(a) < 0.3 else a


# =====================================================================
# Victim response
# =====================================================================
class VictimKnown(RescueBehaviour):
    READS = ("victim",)

    def update(self):
        return Status.SUCCESS if self.bb.victim.known else Status.FAILURE


# ---- Finder role (Assignment 4: Victim Near? -> Wait -> Force Success(Publish /victim_found))
class FoundByMe(RescueBehaviour):
    READS = ("victim",)

    def update(self):
        return Status.SUCCESS if self.bb.victim.first_source == self.cfg.robot_id else Status.FAILURE


class SeenConsistently(RescueBehaviour):
    """Debounce before calling (A4's "Wait 2" before publishing), but on
    evidence instead of ticks: at least ``call_min_detections`` accepted own
    detections. (The detector already needs 3 consecutive frames for one.)"""

    READS = ("victim",)

    def update(self):
        n = len(self.bb.victim.obs)
        self.feedback_message = f"{n} own detections"
        return Status.SUCCESS if n >= self.cfg.victim.call_min_detections else Status.FAILURE


class CallNeeded(RescueBehaviour):
    """A call is needed until every teammate acknowledges it (their
    RobotState shows victim_known) or when our own estimate moved."""

    READS = ("victim", "team", "last_call_pos")

    def update(self):
        own = self.bb.victim.own_estimate
        if own is None:
            return Status.FAILURE
        last = self.bb.last_call_pos
        if last is None or math.hypot(own[0] - last[0], own[1] - last[1]) > self.cfg.victim.rebroadcast_move:
            return Status.SUCCESS
        team = self.bb.team
        acked = all(t in team and team[t].victim_known for t in self.cfg.teammates)
        self.feedback_message = "acknowledged" if acked else "waiting for acknowledgement"
        return Status.FAILURE if acked else Status.SUCCESS


class CooldownElapsed(RescueBehaviour):
    """A4's Cooldown, as a condition: at most one call per period."""

    READS = ("last_call_time",)

    def update(self):
        ok = self.io.now() - self.bb.last_call_time >= self.cfg.victim.rebroadcast_period
        return Status.SUCCESS if ok else Status.FAILURE


class PublishVictimFound(RescueBehaviour):
    """Publish /victim_found: "victim here, come and confirm"."""

    READS = ("victim", "last_call_pos")
    WRITES = ("last_call_time", "last_call_pos")

    def update(self):
        est = self.bb.victim
        own = est.own_estimate
        if own is None:
            return Status.FAILURE
        now = self.io.now()
        if self.bb.last_call_pos is None:
            self.io.log(f"calling teammates {self.cfg.teammates} to victim at ({own[0]:.2f}, {own[1]:.2f})")
        self.io.publish_victim(
            VictimReport(self.cfg.robot_id, now, own[0], own[1], est.own_best_range, True, cov_tuple(est.own_covariance))
        )
        self.bb.last_call_time = now
        self.bb.last_call_pos = own
        return Status.SUCCESS


# ---- Responder role (Assignment 4: Read Topic /victim_found -> Check BB)
class CalledByTeammate(RescueBehaviour):
    READS = ("called_by",)

    def update(self):
        return Status.SUCCESS if self.bb.called_by else Status.FAILURE


class AnswerCall(RescueBehaviour):
    """Answering is implicit: our RobotState now carries victim_known=true,
    which is the acknowledgement the finder's CallNeeded? waits for."""

    READS = ("called_by",)

    def __init__(self, name, ctx):
        super().__init__(name, ctx)
        self.logged = False

    def update(self):
        if not self.logged:
            self.io.log(f"answering call from {', '.join(self.bb.called_by)}: heading to the victim to confirm it")
            self.logged = True
        return Status.SUCCESS


def allowed_standoff(cfg, sigma: float) -> float:
    """Stand close enough that the *true* victim is within the success
    radius even if the estimate is off by ``arrive_confidence`` sigmas."""
    vp = cfg.victim
    if not math.isfinite(sigma):
        sigma = 0.5
    return max(0.6, vp.success_radius - 0.1 - vp.arrive_confidence * sigma)


class UpdateApproachSlot(RescueBehaviour):
    """Keep ``approach_slot`` valid: (re)choose it when missing, when the
    victim estimate moved, or when it clashes with a teammate (the robot with
    the higher id yields, a robot already standing there never yields)."""

    READS = ("victim", "pose", "grid", "team", "bad_slots", "slot_victim_ref")
    WRITES = ("approach_slot", "slot_victim_ref")

    def _needs_update(self, est_xy) -> bool:
        slot, ref = self.bb.approach_slot, self.bb.slot_victim_ref
        if slot is None or ref is None:
            return True
        if math.hypot(est_xy[0] - ref[0], est_xy[1] - ref[1]) > self.cfg.victim.slot_refresh_move:
            return True
        # Never keep a slot from which the robot would not count as "at the
        # victim" (the estimate can drift as closer detections arrive), or
        # that is too far for the current uncertainty of the estimate.
        d_slot = math.hypot(slot.x - est_xy[0], slot.y - est_xy[1])
        if d_slot > self.cfg.victim.release_radius - 0.15:
            return True
        if d_slot > allowed_standoff(self.cfg, self.bb.victim.sigma_max) + 0.15:
            return True
        sep = self.cfg.approach.teammate_separation
        for rid, st in self.bb.team.items():
            if rid == self.cfg.robot_id or self.io.now() - st.stamp > TEAM_STALE_S:
                continue
            spots = [(st.pose.x, st.pose.y)] if st.at_victim else []
            if st.goal is not None and st.mode in ("APPROACHING_VICTIM", "AT_VICTIM", "CONFIRMING"):
                spots.append(st.goal)
            if slot_conflicts((slot.x, slot.y), spots, sep) and (st.at_victim or rid < self.cfg.robot_id):
                return True
        return False

    def update(self):
        est_xy = self.bb.victim.estimate
        pose = self.bb.pose
        if est_xy is None or pose is None:
            return Status.FAILURE
        if not self._needs_update(est_xy):
            return Status.SUCCESS
        avoid = list(self.bb.bad_slots)
        for rid, st in self.bb.team.items():
            if rid == self.cfg.robot_id or self.io.now() - st.stamp > TEAM_STALE_S:
                continue
            avoid.append((st.pose.x, st.pose.y))
            if st.goal is not None and st.mode in ("APPROACHING_VICTIM", "AT_VICTIM", "CONFIRMING"):
                avoid.append(st.goal)
        grid = self.bb.grid
        dist_fn = None
        if grid is not None:
            plan = PlanningGrid(grid, pose, self.cfg.explore)
            dist_fn = plan.distance_to
        limit = allowed_standoff(self.cfg, self.bb.victim.sigma_max)
        radii = tuple(r for r in self.cfg.approach.radii if r <= limit) or (limit,)
        params = ApproachParams(**{**self.cfg.approach.__dict__, "radii": radii})
        slot = choose_slot(grid, est_xy, pose, avoid, params, dist_fn)
        self.bb.approach_slot = slot
        self.bb.slot_victim_ref = est_xy
        self.io.publish_debug(DebugInfo(slot=slot, victim=est_xy))
        self.feedback_message = f"slot ({slot.x:.2f}, {slot.y:.2f}){' fallback' if slot.fallback else ''}"
        return Status.SUCCESS


class AtVictim(RescueBehaviour):
    """Latched proximity check with hysteresis (arrive < release < 2 m)."""

    READS = ("victim", "pose")
    WRITES = ("at_victim",)

    def update(self):
        est, pose = self.bb.victim.estimate, self.bb.pose
        if est is None or pose is None:
            return Status.FAILURE
        d = math.hypot(pose.x - est[0], pose.y - est[1])
        vp = self.cfg.victim
        sigma = self.bb.victim.sigma_max
        # Stop early only when the estimate is good enough that we are surely
        # inside the success radius; otherwise keep driving to the slot (its
        # success latches at_victim) and let closer views sharpen the estimate.
        confident = d + vp.arrive_confidence * sigma <= vp.success_radius - 0.1
        if d <= vp.arrive_radius and confident:
            if not self.bb.at_victim:
                self.io.log(f"arrived at victim ({d:.2f} m, estimate +/-{sigma:.2f} m)")
            self.bb.at_victim = True
        elif self.bb.at_victim and d > vp.release_radius:
            self.bb.at_victim = False
        self.feedback_message = f"{d:.2f} m from victim (+/-{sigma:.2f} m)"
        return Status.SUCCESS if self.bb.at_victim else Status.FAILURE


class NavigateToSlot(NavigateTo):
    READS = ("approach_slot", "victim", "pose")
    WRITES = NavigateTo.WRITES + ("at_victim",)

    def __init__(self, name, ctx):
        super().__init__(name, ctx, mode="APPROACHING_VICTIM")

    def target(self):
        s = self.bb.approach_slot
        return None if s is None else (s.x, s.y, s.yaw)

    def on_success(self):
        est, pose = self.bb.victim.estimate, self.bb.pose
        if est is not None and pose is not None:
            if math.hypot(pose.x - est[0], pose.y - est[1]) <= self.cfg.victim.release_radius:
                self.bb.at_victim = True


class ReplanApproach(RescueBehaviour):
    """Recovery: remember the failed slot and force a new one next tick."""

    READS = ("approach_slot",)
    WRITES = ("approach_slot", "bad_slots")

    def initialise(self):
        s = self.bb.approach_slot
        if s is not None:
            bad = list(self.bb.bad_slots)[-5:]
            self.bb.bad_slots = bad + [(s.x, s.y)]
            self.io.log(f"approach slot ({s.x:.2f}, {s.y:.2f}) failed, choosing another", "warn")
        self.bb.approach_slot = None

    def update(self):
        return Status.RUNNING


# ---- Localise Victim: look from a good distance before closing in
class EstimateGood(RescueBehaviour):
    READS = ("victim",)

    def update(self):
        s = self.bb.victim.sigma_max
        self.feedback_message = f"+/-{s:.2f} m"
        return Status.SUCCESS if s <= self.cfg.victim.good_sigma else Status.FAILURE


class ObserveBudgetSpent(RescueBehaviour):
    READS = ("observe_attempts",)

    def update(self):
        spent = self.bb.observe_attempts >= self.cfg.victim.max_observe_attempts
        return Status.SUCCESS if spent else Status.FAILURE


class ChooseViewpoint(RescueBehaviour):
    """A vantage point ~3 m from the estimate with line of sight, away from
    teammates and from our earlier vantage points (a new viewing angle is what
    fixes a bad range). If we are already at a good distance, look from here."""

    READS = ("victim", "pose", "grid", "team", "viewpoints", "observe_attempts")
    WRITES = ("view_slot", "viewpoints", "observe_attempts")

    def update(self):
        est, pose, grid = self.bb.victim.estimate, self.bb.pose, self.bb.grid
        if est is None or pose is None:
            return Status.FAILURE
        self.bb.observe_attempts = self.bb.observe_attempts + 1
        vp = self.cfg.victim
        d = math.hypot(pose.x - est[0], pose.y - est[1])
        here_ok = 0.8 * vp.view_range <= d <= 1.35 * vp.view_range and (
            grid is None or line_of_sight(grid, pose.x, pose.y, est[0], est[1])
        )
        near_old = any(math.hypot(pose.x - x, pose.y - y) < 1.5 for x, y in self.bb.viewpoints)
        if here_ok and not near_old:
            target = (pose.x, pose.y, math.atan2(est[1] - pose.y, est[0] - pose.x))
        else:
            avoid = list(self.bb.viewpoints)
            for rid, st in self.bb.team.items():
                if rid != self.cfg.robot_id:
                    avoid.append((st.pose.x, st.pose.y))
            r = vp.view_range
            params = ApproachParams(radii=(r, 0.85 * r, 1.15 * r), n_angles=24, clearance=0.3, teammate_separation=1.5)
            dist_fn = PlanningGrid(grid, pose, self.cfg.explore).distance_to if grid is not None else None
            slot = choose_slot(grid, est, pose, avoid, params, dist_fn)
            target = (slot.x, slot.y, slot.yaw)
        self.bb.view_slot = target
        self.bb.viewpoints = list(self.bb.viewpoints) + [(target[0], target[1])]
        self.feedback_message = f"vantage point ({target[0]:.1f}, {target[1]:.1f})"
        return Status.SUCCESS


class NavigateToViewpoint(NavigateTo):
    READS = ("view_slot", "pose")

    def __init__(self, name, ctx):
        super().__init__(name, ctx, mode="OBSERVING_VICTIM")

    def target(self):
        return self.bb.view_slot

    def update(self):
        t, pose = self.bb.view_slot, self.bb.pose
        if t is not None and pose is not None and self.goal_id is None and pose.distance_to(t[0], t[1]) < 0.3:
            return Status.SUCCESS  # already there
        return super().update()


class AwaitFreshDetection(RescueBehaviour):
    """RUNNING until our own camera produces a new accepted detection."""

    READS = ("last_own_detection",)
    WRITES = ("mode",)

    def initialise(self):
        self.t0 = self.io.now()

    def update(self):
        self.bb.mode = "OBSERVING_VICTIM"
        d = self.bb.last_own_detection
        return Status.SUCCESS if d is not None and d.stamp >= self.t0 - 0.5 else Status.RUNNING


class VictimConfirmed(RescueBehaviour):
    READS = ("confirmed",)

    def update(self):
        return Status.SUCCESS if self.bb.confirmed else Status.FAILURE


class ConfirmAttempted(RescueBehaviour):
    READS = ("confirm_attempted",)

    def update(self):
        return Status.SUCCESS if self.bb.confirm_attempted else Status.FAILURE


class FaceVictim(SpinAction):
    READS = ("victim", "pose")

    def __init__(self, name, ctx):
        super().__init__(name, ctx, mode="CONFIRMING")

    def angle(self):
        est, pose = self.bb.victim.estimate, self.bb.pose
        if est is None or pose is None:
            return None
        a = wrap_angle(math.atan2(est[1] - pose.y, est[0] - pose.x) - pose.yaw)
        return None if abs(a) < self.cfg.victim.face_tolerance else a


class AwaitOwnDetection(RescueBehaviour):
    """RUNNING until Victim2BB marks the victim confirmed by our own camera.
    Bounded by the ClockTimeout decorator around it in the tree."""

    READS = ("confirmed",)
    WRITES = ("mode",)

    def update(self):
        self.bb.mode = "CONFIRMING"
        return Status.SUCCESS if self.bb.confirmed else Status.RUNNING


class SetFlag(RescueBehaviour):
    """A4's "Set True / Set False" on the local blackboard."""

    def __init__(self, name, ctx, key: str, value, log: str | None = None, level: str = "info"):
        super().__init__(name, ctx)
        self.key, self.value, self.msg, self.level = key, value, log, level
        self.bb.register_key(key=key, access=Access.WRITE)

    def update(self):
        setattr(self.bb, self.key, self.value)
        if self.msg:
            self.io.log(self.msg, self.level)
        return Status.SUCCESS


class WasCalled(CalledByTeammate):
    pass


class NotReported(RescueBehaviour):
    READS = ("confirm_reported",)

    def update(self):
        return Status.FAILURE if self.bb.confirm_reported else Status.SUCCESS


class PublishVictimConfirmed(RescueBehaviour):
    """Publish /victim_confirmed with *our own* observation: closes the loop
    with the finder (and refines its estimate)."""

    READS = ("victim", "called_by")
    WRITES = ("confirm_reported",)

    def update(self):
        est = self.bb.victim
        own = est.own_estimate or est.estimate
        if own is None:
            return Status.FAILURE
        self.io.publish_victim(
            VictimReport(
                self.cfg.robot_id, self.io.now(), own[0], own[1], est.own_best_range, False,
                cov_tuple(est.own_covariance if est.own_estimate else est.covariance),
            )
        )
        self.bb.confirm_reported = True
        self.io.log(f"published /victim_confirmed for {', '.join(self.bb.called_by)}")
        return Status.SUCCESS


class ClockTimeout(py_trees.decorators.Decorator):
    """py_trees' Timeout measures wall-clock time; this one uses the robot's
    clock (simulation time under Gazebo or the offline sim), like A4's
    Timeout(N ticks) around Rescue Victim."""

    def __init__(self, name: str, child, duration: float, clock):
        super().__init__(name=name, child=child)
        self.duration = duration
        self.clock = clock
        self.finish = math.inf

    def initialise(self):
        self.finish = self.clock() + self.duration

    def update(self):
        if self.decorated.status == Status.RUNNING and self.clock() > self.finish:
            self.feedback_message = f"timed out after {self.duration:.0f} s"
            return Status.FAILURE
        return self.decorated.status


class HoldAtVictim(RescueBehaviour):
    READS = ("confirmed",)
    WRITES = ("mode", "nav_goal")

    def update(self):
        self.bb.mode = "AT_VICTIM"
        self.bb.nav_goal = None
        return Status.RUNNING
