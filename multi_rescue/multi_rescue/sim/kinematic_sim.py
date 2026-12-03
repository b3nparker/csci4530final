"""Offline 2-D simulator for the rescue behaviour tree.

This is not a replacement for Gazebo; it is a fast, deterministic harness
that drives the *same* behaviour tree (``multi_rescue.bt.tree``) and the
same core algorithms through a full mission, so logic errors show up in
seconds instead of in a 5-minute Gazebo run.

Simulated: 360 degree LiDAR (3.5 m) building a per-robot map in that robot's
own odom frame (start pose != world, so alignment + merging are exercised);
narrow-FOV camera detections with range-dependent noise and the detector's
N-consecutive-frames rule; Nav2-like ``navigate_to_pose`` (planning on the
merged map through unknown space, rotate-to-heading, 0.5 m/s, abort when
blocked) and ``spin``; team topics with latency; the mission judge.

Not simulated: SLAM drift, dynamics, robot-robot collisions, false positives.

Usage:  python3 -m multi_rescue.sim.kinematic_sim --plot run.png
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from ..bt.config import RescueConfig
from ..bt.interfaces import (
    Detection,
    GoalStatus,
    MissionState,
    MissionStatus,
    RobotIO,
    TeamState,
    VictimReport,
)
from ..core.coverage import update_coverage
from ..core.grid import (
    OCC_THRESHOLD,
    OCCUPIED,
    UNKNOWN,
    GridMap,
    Pose2D,
    dilate,
    downsample,
    geodesic_distance,
    inverse,
    line_of_sight,
    wrap_angle,
)
from ..core.merge import GridCanvas, alignment_from_spawn, merge_maps
from ..core.mission import MissionJudge
from ..core.victim_geometry import (
    CameraModel,
    bearing_sigma,
    fuse_ranges,
    ground_range,
    height_range,
    person_pixel_rows,
)
from .house import SPAWNS, VICTIM, make_house

LIDAR_RANGE = 3.5
LIDAR_RAYS = 360
CAM_FOV = 1.02974          # TurtleBot3 Waffle camera horizontal FOV (rad)
CAM_RANGE = 7.0            # beyond this YOLOX at 640 px is unreliable
COVERAGE_RANGE = 5.0
COVERAGE_MIN_RANGE = 2.5
DETECT_HZ = 4.0
CONFIRM_FRAMES = 3
V_MAX = 0.5
W_MAX = 1.0
ROBOT_RADIUS = 0.18
GOAL_TOL = 0.2
COMMS_LATENCY = 0.2
# camera / detector error model (see core/victim_geometry.py)
SIM_CAM = CameraModel.from_fov(960, 540, CAM_FOV)
CAM_HEIGHT = 0.116           # Waffle camera_rgb_optical_frame above the floor
TRUE_PERSON_HEIGHT = 1.80    # the actor
ASSUMED_PERSON_HEIGHT = 1.75 # what the detector assumes
BOX_NOISE_PX = 4.0           # per-frame YOLOX box-edge noise
BOX_BIAS_PX = 4.0            # 1-sigma of a constant per-robot bias of the box bottom
PITCH_JITTER = 0.004         # rad
BEARING_NOISE = 0.015        # rad (image column + timing)
DETECTOR_PIXEL_SIGMA = 5.0   # what the detector assumes
DETECTOR_PITCH_SIGMA = 0.005
MIN_DETECT_RANGE = 0.8       # closer than this the camera sees only legs
DETECT_PROB = 0.85


def _clearance(truth: GridMap) -> np.ndarray:
    """Distance (m) from each cell to the nearest obstacle."""
    free = ~truth.occupied_mask()
    try:
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(free) * truth.resolution
    except ImportError:  # pragma: no cover
        out = np.zeros(free.shape)
        for k in range(1, 12):
            out[~dilate(~free, k)] = k * truth.resolution
        return out


def detect_probability(d: float) -> float:
    """YOLOX needs a good part of the body: with the camera 12 cm above the
    floor and a 35 deg vertical FOV, up close only the legs are in view."""
    half_vfov = math.atan(SIM_CAM.cy / SIM_CAM.fy)
    visible = min(TRUE_PERSON_HEIGHT, CAM_HEIGHT + d * math.tan(half_vfov)) / TRUE_PERSON_HEIGHT
    return DETECT_PROB * min(1.0, max(0.0, (visible - 0.35) / 0.25))


class SimNav:
    """navigate_to_pose / spin executor for one robot."""

    def __init__(self, robot: "SimRobot"):
        self.robot = robot
        self.status: dict[int, GoalStatus] = {}
        self.current: tuple | None = None   # (gid, kind, payload)
        self.latest_nav: int | None = None
        self._next_id = 1
        self._path = None
        self._path_i = 0
        self._field_t = -1.0
        self._blocked_since = None

    def _new_id(self) -> int:
        gid = self._next_id
        self._next_id += 1
        return gid

    def _preempt(self):
        if self.current is not None and self.current[1] != "vel":
            gid = self.current[0]
            if not self.status[gid].done:
                self.status[gid] = GoalStatus.CANCELED
        self.current = None

    def send_nav(self, x, y, yaw) -> int:
        self._preempt()
        gid = self._new_id()
        self.status[gid] = GoalStatus.ACTIVE
        self.current = (gid, "nav", (x, y, yaw))
        self.latest_nav = gid
        self._path = None
        self._blocked_since = None
        return gid

    def send_spin(self, angle) -> int:
        self._preempt()
        gid = self._new_id()
        self.status[gid] = GoalStatus.ACTIVE
        self.current = (gid, "spin", [abs(angle), math.copysign(1.0, angle)])
        return gid

    def send_velocity(self, v, w):
        if self.current is not None and self.current[1] != "vel":
            self._preempt()
        self.current = None if (v == 0.0 and w == 0.0) else (-1, "vel", [v, w])

    def send_backup(self, distance, speed=0.1) -> int:
        self._preempt()
        gid = self._new_id()
        self.status[gid] = GoalStatus.ACTIVE
        self.current = (gid, "backup", [abs(distance), abs(speed)])
        return gid

    def cancel(self, gid: int):
        if self.current is None or self.current[0] != gid:
            return
        kind = self.current[1]
        if kind == "nav" and gid != self.latest_nav:
            return
        self.status[gid] = GoalStatus.CANCELED
        self.current = None

    def cancel_all(self):
        self._preempt()

    # -------------------------------------------------------------- motion
    def _plan(self, goal_xy, now):
        """Global plan on the merged map (unknown traversable, like Nav2 with
        allow_unknown), as a list of waypoints from the robot to the goal."""
        world = self.robot.world
        grid = world.merged
        self._path, self._path_i = None, 0
        if grid is None:
            return None
        coarse = downsample(grid, 2)
        occ = coarse.occupied_mask()
        p = self.robot.pose
        r0, c0 = coarse.world_to_cell(p.x, p.y)
        gr, gc = coarse.world_to_cell(*goal_xy)
        if not (coarse.in_bounds(gr, gc) and coarse.in_bounds(r0, c0)):
            return None
        for infl in (0.3, 0.25, 0.15):  # prefer paths well clear of walls; last tier escapes tight spots
            passable = ~dilate(occ, int(math.ceil(infl / coarse.resolution)))
            # let the robot leave an inflated start cell and reach a goal near a wall
            passable[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4] |= ~occ[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4]
            passable[max(0, gr - 1) : gr + 2, max(0, gc - 1) : gc + 2] |= ~occ[max(0, gr - 1) : gr + 2, max(0, gc - 1) : gc + 2]
            field = geodesic_distance(passable, [(gr, gc)])
            if math.isfinite(field[r0, c0]):
                break
        else:
            return None
        path = []
        r, c = r0, c0
        for _ in range(4000):
            if field[r, c] == 0:
                break
            nb = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and coarse.in_bounds(r + dr, c + dc)]
            rr, cc = min(nb, key=lambda q: field[q])
            if field[rr, cc] >= field[r, c]:
                break
            r, c = rr, cc
            x, y = coarse.cell_to_world(r, c)
            path.append((float(x), float(y)))
        path.append(goal_xy)
        self._path, self._path_i = path, 0
        self._field_t = now
        return path

    def _lookahead(self, dist=0.4):
        p = self.robot.pose
        path = self._path
        # advance past points we are already close to
        while self._path_i < len(path) - 1 and math.hypot(path[self._path_i][0] - p.x, path[self._path_i][1] - p.y) < 0.15:
            self._path_i += 1
        i = self._path_i
        while i < len(path) - 1 and math.hypot(path[i + 1][0] - p.x, path[i + 1][1] - p.y) <= dist:
            i += 1
        return path[i]

    def step(self, dt: float, now: float):
        if self.current is None:
            return
        gid, kind, payload = self.current
        p = self.robot.pose
        if kind == "spin":
            remaining, sign = payload
            d = min(remaining, W_MAX * dt)
            p.yaw = wrap_angle(p.yaw + sign * d)
            payload[0] = remaining - d
            if payload[0] <= 1e-6:
                self.status[gid] = GoalStatus.SUCCEEDED
                self.current = None
            return
        if kind == "vel":
            v, w = payload
            p.yaw = wrap_angle(p.yaw + w * dt)
            nx, ny = p.x + v * dt * math.cos(p.yaw), p.y + v * dt * math.sin(p.yaw)
            if v != 0.0 and not self.robot.world.collides(nx, ny, p.x, p.y):
                p.x, p.y = nx, ny
            return
        if kind == "backup":
            remaining, speed = payload
            d = min(remaining, speed * dt)
            nx, ny = p.x - d * math.cos(p.yaw), p.y - d * math.sin(p.yaw)
            if self.robot.world.collides(nx, ny, p.x, p.y):
                self.status[gid] = GoalStatus.FAILED
                self.current = None
                return
            p.x, p.y = nx, ny
            payload[0] = remaining - d
            if payload[0] <= 1e-6:
                self.status[gid] = GoalStatus.SUCCEEDED
                self.current = None
            return
        gx, gy, _ = payload
        if math.hypot(gx - p.x, gy - p.y) <= GOAL_TOL:
            self.status[gid] = GoalStatus.SUCCEEDED
            self.current = None
            return
        if self._path is None or now - self._field_t > 1.0:
            if self._plan((gx, gy), now) is None:
                self.status[gid] = GoalStatus.FAILED
                self.current = None
                return
        wp = self._lookahead()
        heading = math.atan2(wp[1] - p.y, wp[0] - p.x)
        err = wrap_angle(heading - p.yaw)
        turn = max(-W_MAX * dt, min(W_MAX * dt, err))
        p.yaw = wrap_angle(p.yaw + turn)
        if abs(err) > 0.785:  # rotate to heading first, like RPP
            return
        v = V_MAX * max(0.3, math.cos(err))
        nx, ny = p.x + v * dt * math.cos(p.yaw), p.y + v * dt * math.sin(p.yaw)
        if self.robot.world.collides(nx, ny, p.x, p.y):
            self._path = None  # replan with the latest map
            self._blocked_since = self._blocked_since or now
            if now - self._blocked_since > 1.0:
                self._back_out(dt)  # stand-in for Nav2's backup/spin recoveries
            if now - self._blocked_since > 4.0:
                self.status[gid] = GoalStatus.FAILED
                self.current = None
            return
        self._blocked_since = None
        p.x, p.y = nx, ny
        self.robot.odometer += v * dt


    def _back_out(self, dt):
        """Recovery: creep up the clearance gradient (away from the nearest
        obstacle), the way Nav2's backup recovery frees a wedged robot."""
        p, world = self.robot.pose, self.robot.world
        e = world.truth.resolution
        gx = world._clear(p.x + e, p.y) - world._clear(p.x - e, p.y)
        gy = world._clear(p.x, p.y + e) - world._clear(p.x, p.y - e)
        n = math.hypot(gx, gy)
        if n < 1e-9:
            return
        step = 0.15 * dt
        p.x += step * gx / n
        p.y += step * gy / n


class SimRobot:
    def __init__(self, rid: str, spawn: tuple, world: "SimWorld"):
        self.id = rid
        self.world = world
        self.spawn = Pose2D(*spawn)
        self.pose = Pose2D(*spawn)
        # encoder-style odometry: the robot's map frame starts at its spawn
        self.tf_world_local = alignment_from_spawn(self.spawn, Pose2D(0.0, 0.0, 0.0))
        res = world.truth.resolution
        n = int(40.0 / res)
        self.local_map = GridMap(np.full((n, n), UNKNOWN, dtype=np.int8), res, -20.0, -20.0, f"{rid}/map")
        self.nav = SimNav(self)
        self.detect_streak = 0
        self.box_bias_px = float(world.rng.normal(0.0, BOX_BIAS_PX))
        self.footprint = None
        self.detections: list[Detection] = []
        self.odometer = 0.0
        self.trail: list[tuple[float, float]] = []

    def scan(self):
        truth = self.world.truth
        p = self.pose
        angles = p.yaw + np.linspace(-math.pi, math.pi, LIDAR_RAYS, endpoint=False)
        step = truth.resolution * 0.5
        dists = np.arange(step, LIDAR_RANGE + 1e-9, step)
        xs = p.x + np.cos(angles)[:, None] * dists[None, :]
        ys = p.y + np.sin(angles)[:, None] * dists[None, :]
        tc = np.floor((xs - truth.origin_x) / truth.resolution).astype(np.int64)
        tr = np.floor((ys - truth.origin_y) / truth.resolution).astype(np.int64)
        inside = (tr >= 0) & (tr < truth.height) & (tc >= 0) & (tc < truth.width)
        occ = np.zeros(xs.shape, dtype=bool)
        occ[inside] = truth.data[tr[inside], tc[inside]] >= OCC_THRESHOLD
        hit_any = occ.any(axis=1)
        first = np.where(hit_any, occ.argmax(axis=1), dists.size)
        idx = np.arange(dists.size)[None, :]
        free_pts = idx < first[:, None]
        hit_pts = (idx == first[:, None]) & hit_any[:, None]
        inv = inverse(self.tf_world_local)
        c, s = math.cos(inv.yaw), math.sin(inv.yaw)
        lm = self.local_map

        def write(mask, value):
            wx, wy = xs[mask], ys[mask]
            lx = inv.x + c * wx - s * wy
            ly = inv.y + s * wx + c * wy
            cc = np.floor((lx - lm.origin_x) / lm.resolution).astype(np.int64)
            rr = np.floor((ly - lm.origin_y) / lm.resolution).astype(np.int64)
            ok = (rr >= 0) & (rr < lm.height) & (cc >= 0) & (cc < lm.width)
            lm.data[rr[ok], cc[ok]] = value

        write(free_pts, 0)
        write(hit_pts, OCCUPIED)

    def camera(self, now: float, rng: np.random.Generator):
        """Detector model that reproduces the real error structure: a camera
        12 cm above the floor, head cut off within ~5 m, YOLOX box-edge noise
        plus a per-robot bias, small pitch jitter, ranges computed with the
        same core.victim_geometry code as the ROS detector."""
        vx, vy = self.world.victim
        p = self.pose
        rng_m = math.hypot(vx - p.x, vy - p.y)
        true_bearing = math.atan2(vy - p.y, vx - p.x)
        visible = (
            MIN_DETECT_RANGE <= rng_m <= CAM_RANGE
            and abs(wrap_angle(true_bearing - p.yaw)) <= CAM_FOV / 2
            and line_of_sight(self.world.truth, p.x, p.y, vx, vy)
            and rng.random() < detect_probability(rng_m)
        )
        if not visible:
            self.detect_streak = 0
            return
        self.detect_streak += 1
        if self.detect_streak < CONFIRM_FRAMES:
            return
        top, bottom = person_pixel_rows(rng_m, CAM_HEIGHT, TRUE_PERSON_HEIGHT, SIM_CAM)
        tilt = SIM_CAM.fy * rng.normal(0.0, PITCH_JITTER)
        top += tilt + rng.normal(0.0, BOX_NOISE_PX)
        bottom += tilt + self.box_bias_px + rng.normal(0.0, BOX_NOISE_PX)
        est = fuse_ranges(
            ground_range(bottom, SIM_CAM, CAM_HEIGHT, DETECTOR_PIXEL_SIGMA, DETECTOR_PITCH_SIGMA),
            height_range(top, bottom, SIM_CAM, ASSUMED_PERSON_HEIGHT, 0.06, DETECTOR_PIXEL_SIGMA),
        )
        if est is None:
            return
        b = true_bearing + rng.normal(0.0, BEARING_NOISE)
        d = min(est.d, 15.0)
        self.detections.append(
            Detection(p.x + d * math.cos(b), p.y + d * math.sin(b), d, 0.9, now,
                      cam_x=p.x, cam_y=p.y, sigma_r=est.sigma, sigma_b=bearing_sigma(SIM_CAM, DETECTOR_PIXEL_SIGMA))
        )


class SimWorld:
    def __init__(self, robots: dict | None = None, victim=VICTIM, seed: int = 0, timeout: float = 300.0):
        self.truth = make_house(0.05)
        self.clearance = _clearance(self.truth)
        self.victim = victim
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.robots = {rid: SimRobot(rid, sp, self) for rid, sp in (robots or SPAWNS).items()}
        self.canvas = GridCanvas(self.truth.resolution, pad=2.0)
        self.canvas.add_layer("map", UNKNOWN)
        self.canvas.add_layer("coverage", 0)
        self.merged: GridMap | None = None
        self.coverage: GridMap | None = None
        self.team_bus: list[tuple[float, TeamState]] = []
        self.team_latest: dict[str, TeamState] = {}
        self.victim_bus: list[tuple[float, VictimReport]] = []
        self.inboxes: dict[str, list[VictimReport]] = {rid: [] for rid in self.robots}
        self.judge = MissionJudge(list(self.robots), victim, 2.0, timeout)
        self.events: list[tuple[float, str, str]] = []
        self._next = {"scan": 0.0, "merge": 0.0, "coverage": 0.0, "camera": 0.0}

    def _clear(self, x, y) -> float:
        r, c = self.truth.world_to_cell(x, y)
        return float(self.clearance[r, c]) if self.truth.in_bounds(r, c) else 0.0

    def collides(self, x, y, from_x=None, from_y=None) -> bool:
        """Blocked if the body would overlap a wall, unless the move increases
        clearance (so a robot squeezed against furniture can always back out)."""
        c_new = self._clear(x, y)
        if c_new >= ROBOT_RADIUS:
            return False
        return from_x is None or c_new <= self._clear(from_x, from_y)

    def _merge(self):
        maps = {rid: (rb.local_map, rb.tf_world_local) for rid, rb in self.robots.items()}
        around = [(rb.pose.x, rb.pose.y) for rb in self.robots.values()]
        self.merged = merge_maps(self.canvas, maps, "map", keep_around=around, margin=CAM_RANGE)
        self.coverage = self.canvas.grid("coverage")

    def step(self, dt: float):
        self.t += dt
        t = self.t
        for rb in self.robots.values():
            rb.nav.step(dt, t)
            rb.trail.append((rb.pose.x, rb.pose.y))
        if t >= self._next["scan"]:
            self._next["scan"] = t + 0.2
            for rb in self.robots.values():
                rb.scan()
        if t >= self._next["merge"]:
            self._next["merge"] = t + 1.0
            self._merge()
        if t >= self._next["coverage"] and self.merged is not None:
            self._next["coverage"] = t + 0.5
            cov = self.canvas.layers["coverage"]
            for rb in self.robots.values():
                rb.footprint, _ = update_coverage(
                    cov, self.merged, rb.pose, CAM_FOV, COVERAGE_RANGE, COVERAGE_MIN_RANGE, rb.footprint
                )
            self.coverage = self.canvas.grid("coverage")
        if t >= self._next["camera"]:
            self._next["camera"] = t + 1.0 / DETECT_HZ
            for rb in self.robots.values():
                rb.camera(t, self.rng)
        # deliver messages
        due = [m for m in self.team_bus if m[0] <= t]
        self.team_bus = [m for m in self.team_bus if m[0] > t]
        for _, st in due:
            self.team_latest[st.robot_id] = st
        due = [m for m in self.victim_bus if m[0] <= t]
        self.victim_bus = [m for m in self.victim_bus if m[0] > t]
        for _, rep in due:
            for rid in self.robots:
                self.inboxes[rid].append(rep)
        # judge with ground truth
        ready = {rid: st.ready for rid, st in self.team_latest.items()}
        confirmed = {rid: st.confirmed for rid, st in self.team_latest.items()}
        positions = {rid: (rb.pose.x, rb.pose.y) for rid, rb in self.robots.items()}
        report = None
        for st in self.team_latest.values():
            if st.victim_known and st.victim is not None:
                report = (st.robot_id, st.victim[0], st.victim[1])
                break
        before = self.judge.state
        self.judge.update(t, positions, ready, confirmed, report)
        if self.judge.state != before:
            self.events.append((t, "judge", self.judge.state))

    def mission_status(self) -> MissionStatus:
        r = self.judge.result
        return MissionStatus(MissionState(r.state), r.start_time or 0.0, self.judge.elapsed(self.t))


class SimRobotIO(RobotIO):
    def __init__(self, world: SimWorld, robot_id: str, verbose: bool = False):
        self.world = world
        self.robot_id = robot_id
        self.robot = world.robots[robot_id]
        self.verbose = verbose
        self.last_debug = None

    def now(self):
        return self.world.t

    def get_map(self):
        return self.world.merged

    def get_coverage(self):
        return self.world.coverage

    def get_pose(self):
        p = self.robot.pose
        return Pose2D(p.x, p.y, p.yaw)

    def pop_detections(self):
        d, self.robot.detections = self.robot.detections, []
        return d

    def get_team(self):
        return dict(self.world.team_latest)

    def pop_victim_reports(self):
        box = self.world.inboxes[self.robot_id]
        out = list(box)
        box.clear()
        return out

    def get_mission(self):
        return self.world.mission_status()

    def nav_ready(self):
        return self.world.t > 1.0

    def send_nav_goal(self, x, y, yaw):
        return self.robot.nav.send_nav(x, y, yaw)

    def send_spin(self, angle):
        return self.robot.nav.send_spin(angle)

    def send_backup(self, distance, speed=0.1):
        return self.robot.nav.send_backup(distance, speed)

    def send_velocity(self, v, w):
        self.robot.nav.send_velocity(v, w)

    def goal_status(self, goal_id):
        return self.robot.nav.status.get(goal_id, GoalStatus.UNKNOWN)

    def cancel_goal(self, goal_id):
        self.robot.nav.cancel(goal_id)

    def cancel_all(self):
        self.robot.nav.cancel_all()

    def publish_state(self, state):
        self.world.team_bus.append((self.world.t + COMMS_LATENCY, state))

    def publish_victim(self, report):
        self.world.victim_bus.append((self.world.t + COMMS_LATENCY, report))

    def publish_debug(self, info):
        self.last_debug = info

    def log(self, msg, level="info"):
        self.world.events.append((self.world.t, self.robot_id, msg))
        if self.verbose:
            print(f"[{self.world.t:7.2f}s] [{self.robot_id}] {msg}")


def run_mission(
    seed: int = 0,
    timeout: float = 300.0,
    dt: float = 0.1,
    configs: dict | None = None,
    robots: dict | None = None,
    victim=VICTIM,
    verbose: bool = False,
    linger: float = 1.0,
    max_sim_time: float | None = None,
):
    """Run one mission; returns (summary dict, world, trees)."""
    import py_trees

    from ..bt.tree import create_tree

    py_trees.blackboard.Blackboard.clear()
    world = SimWorld(robots=robots, victim=victim, seed=seed, timeout=timeout)
    ids = list(world.robots)
    trees = {}
    for rid in ids:
        cfg = (configs or {}).get(rid) or RescueConfig(robot_id=rid, teammates=[o for o in ids if o != rid])
        cfg.mission_timeout = timeout
        io = SimRobotIO(world, rid, verbose)
        root, _ = create_tree(cfg, io)
        tree = py_trees.trees.BehaviourTree(root)
        tree.setup(timeout=1.0)
        trees[rid] = (tree, io)
    end_at = None
    limit = max_sim_time if max_sim_time is not None else timeout + 60.0
    wall0 = time.time()
    while world.t < limit:
        world.step(dt)
        for tree, _ in trees.values():
            tree.tick()
        if world.judge.finished and end_at is None:
            end_at = world.t + linger
        if end_at is not None and world.t >= end_at:
            break
    summary = world.judge.result.summary()
    summary["sim_time_s"] = round(world.t, 1)
    summary["wall_time_s"] = round(time.time() - wall0, 1)
    summary["distance_travelled_m"] = {rid: round(rb.odometer, 1) for rid, rb in world.robots.items()}
    return summary, world, trees


def plot(world: SimWorld, path: str, title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    t = world.truth
    ext = [t.origin_x, t.origin_x + t.width * t.resolution, t.origin_y, t.origin_y + t.height * t.resolution]
    ax.imshow((t.data >= OCC_THRESHOLD), origin="lower", extent=ext, cmap="Greys", alpha=0.9)
    if world.merged is not None:
        m = world.merged
        known = np.ma.masked_where(m.data < 0, np.ones_like(m.data, dtype=float))
        mext = [m.origin_x, m.origin_x + m.width * m.resolution, m.origin_y, m.origin_y + m.height * m.resolution]
        ax.imshow(known, origin="lower", extent=mext, cmap="Blues", alpha=0.15, vmin=0, vmax=3)
    colours = ["tab:orange", "tab:green", "tab:purple"]
    for (rid, rb), col in zip(world.robots.items(), colours):
        xs, ys = zip(*rb.trail)
        ax.plot(xs, ys, color=col, lw=1.8, label=rid)
        ax.plot(xs[0], ys[0], "o", color=col)
        ax.plot(xs[-1], ys[-1], "s", color=col, ms=8)
    vx, vy = world.victim
    ax.plot(vx, vy, "r*", ms=16, label="victim")
    ax.add_patch(plt.Circle((vx, vy), 2.0, fill=False, ls="--", color="r"))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--plot", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    results = []
    for k in range(a.runs):
        summary, world, _ = run_mission(seed=a.seed + k, timeout=a.timeout, verbose=a.verbose)
        results.append(summary)
        print(json.dumps(summary, indent=2))
        if a.plot:
            path = a.plot if a.runs == 1 else a.plot.replace(".png", f"_{k}.png")
            plot(world, path, f"seed {a.seed + k}: {summary['state']} in {summary['elapsed_s']} s")
    if a.runs > 1:
        ok = [r for r in results if r["state"] == "SUCCEEDED"]
        times = [r["time_to_success_s"] for r in ok]
        print(f"success {len(ok)}/{len(results)}; mean time {np.mean(times):.1f} s" if ok else "no successes")


if __name__ == "__main__":
    main()
