"""ROS 2 implementation of :class:`multi_rescue.bt.interfaces.RobotIO`.

Topics (robot namespace = node namespace, e.g. /tb3_0):
    /map                    nav_msgs/OccupancyGrid       merged map (map_merger), latched
    /camera_coverage        nav_msgs/OccupancyGrid       team camera coverage (map_merger), latched
    detections              rescue_interfaces/VictimDetection   own camera (victim_detector)
    /team/robot_state       rescue_interfaces/RobotState         pub + sub (all robots)
    /victim_found           rescue_interfaces/VictimReport       finder's call (A4 topic name), latched history
    /victim_confirmed       rescue_interfaces/VictimReport       responder's answer, latched history
    /mission/status         rescue_interfaces/MissionStatus      (mission_monitor), latched
    status                  project_status/Status        midterm-compatible summary (optional)
    explore/markers         visualization_msgs/MarkerArray
Actions: navigate_to_pose, spin (Nav2, namespaced).
TF: <global_frame> -> <robot>/base_footprint.
"""

from __future__ import annotations

import itertools
import math

from action_msgs.msg import GoalStatus as ActionStatus
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Twist
from nav2_msgs.action import BackUp, NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rescue_interfaces.msg import MissionStatus as MissionStatusMsg
from rescue_interfaces.msg import RobotState, VictimDetection
from rescue_interfaces.msg import VictimReport as VictimReportMsg

from ..bt.interfaces import (
    DebugInfo,
    Detection,
    GoalStatus,
    MissionState,
    MissionStatus,
    RobotIO,
    TeamState,
    VictimReport,
)
from ..core.grid import Pose2D
from .conversions import (
    LATCHED,
    LATCHED_HISTORY,
    RELIABLE,
    grid_from_msg,
    pose_from_transform,
    quaternion_from_yaw,
    stamp_to_sec,
)

try:  # midterm-compatible status message (optional)
    from project_status.msg import Status as MidtermStatus
except ImportError:  # pragma: no cover
    MidtermStatus = None


class _Goal:
    __slots__ = ("kind", "status", "handle", "cancel_requested")

    def __init__(self, kind: str):
        self.kind = kind
        self.status = GoalStatus.PENDING
        self.handle = None
        self.cancel_requested = False


class RosRobotIO(RobotIO):
    def __init__(self, robot_id: str, global_frame: str = "map", base_frame: str | None = None):
        self.robot_id = robot_id
        self.global_frame = global_frame
        self.base_frame = base_frame or f"{robot_id}/base_footprint"
        self.node = None
        self._map = None
        self._map_msg_id = None
        self._coverage = None
        self._coverage_msg = None
        self._map_msg = None
        self._detections: list[Detection] = []
        self._team: dict[str, TeamState] = {}
        self._reports: list[VictimReport] = []
        self._mission: MissionStatus | None = None
        self._goals: dict[int, _Goal] = {}
        self._ids = itertools.count(1)
        self._latest_nav: int | None = None
        self._nav_active = False
        self._lifecycle_future = None
        self._next_lifecycle_check = 0.0
        self._servers_seen_at = None
        self.lifecycle_fallback_s = 30.0

    # ------------------------------------------------------------ wiring
    def attach(self, node) -> None:
        """Create all ROS entities on ``node`` (the py_trees_ros tree node)."""
        self.node = node
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        node.create_subscription(OccupancyGrid, "/map", self._on_map, LATCHED)
        node.create_subscription(OccupancyGrid, "/camera_coverage", self._on_coverage, LATCHED)
        node.create_subscription(VictimDetection, "detections", self._on_detection, RELIABLE)
        node.create_subscription(RobotState, "/team/robot_state", self._on_team, RELIABLE)
        node.create_subscription(VictimReportMsg, "/victim_found", lambda m: self._on_report(m, True), LATCHED_HISTORY)
        node.create_subscription(VictimReportMsg, "/victim_confirmed", lambda m: self._on_report(m, False), LATCHED_HISTORY)
        node.create_subscription(MissionStatusMsg, "/mission/status", self._on_mission, LATCHED)
        self.state_pub = node.create_publisher(RobotState, "/team/robot_state", RELIABLE)
        self.found_pub = node.create_publisher(VictimReportMsg, "/victim_found", LATCHED_HISTORY)
        self.confirmed_pub = node.create_publisher(VictimReportMsg, "/victim_confirmed", LATCHED_HISTORY)
        self.marker_pub = node.create_publisher(MarkerArray, "explore/markers", 1)
        self.status_pub = node.create_publisher(MidtermStatus, "status", 10) if MidtermStatus else None
        self.nav_client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        self.spin_client = ActionClient(node, Spin, "spin")
        self.backup_client = ActionClient(node, BackUp, "backup")
        self.cmd_pub = node.create_publisher(Twist, "cmd_vel", 10)
        self.lifecycle_client = node.create_client(Trigger, "lifecycle_manager_navigation/is_active")

    # ------------------------------------------------------------ callbacks
    def _on_map(self, msg):
        self._map_msg = msg
        self._map = None  # converted lazily

    def _on_coverage(self, msg):
        self._coverage_msg = msg
        self._coverage = None

    def _on_detection(self, msg: VictimDetection):
        has_geo = msg.range_sigma > 0.0
        self._detections.append(
            Detection(
                msg.location.x, msg.location.y, float(msg.range), float(msg.score), stamp_to_sec(msg.header.stamp),
                cam_x=msg.camera.x if has_geo else None,
                cam_y=msg.camera.y if has_geo else None,
                sigma_r=float(msg.range_sigma) if has_geo else None,
                sigma_b=float(msg.bearing_sigma) if has_geo else None,
            )
        )

    def _on_team(self, msg: RobotState):
        self._team[msg.robot_id] = TeamState(
            robot_id=msg.robot_id,
            stamp=stamp_to_sec(msg.header.stamp),
            pose=Pose2D(msg.pose.x, msg.pose.y, msg.pose.theta),
            mode=msg.mode,
            ready=msg.ready,
            goal=(msg.goal.x, msg.goal.y) if msg.has_goal else None,
            victim_known=msg.victim_known,
            victim=(msg.victim.x, msg.victim.y) if msg.victim_known else None,
            at_victim=msg.at_victim,
            confirmed=msg.victim_confirmed,
        )

    def _on_report(self, msg: VictimReportMsg, is_call: bool):
        # the topic, not a message field, says whether this is a call or an answer
        self._reports.append(
            VictimReport(
                msg.reporter,
                stamp_to_sec(msg.header.stamp),
                msg.location.x,
                msg.location.y,
                float(msg.observation_range),
                is_call,
                tuple(float(c) for c in msg.covariance) if any(msg.covariance) else None,
            )
        )

    def _on_mission(self, msg: MissionStatusMsg):
        try:
            state = MissionState(msg.state)
        except ValueError:
            state = MissionState.ABORTED
        self._mission = MissionStatus(state, stamp_to_sec(msg.start_time), msg.elapsed)

    # ------------------------------------------------------------ sensing
    def now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def get_map(self):
        if self._map is None and self._map_msg is not None:
            self._map = grid_from_msg(self._map_msg)
        return self._map

    def get_coverage(self):
        if self._coverage is None and self._coverage_msg is not None:
            self._coverage = grid_from_msg(self._coverage_msg)
        return self._coverage

    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.global_frame, self.base_frame, Time())
        except TransformException:
            return None
        return pose_from_transform(tf)

    def pop_detections(self):
        out, self._detections = self._detections, []
        return out

    def get_team(self):
        return self._team

    def pop_victim_reports(self):
        out, self._reports = self._reports, []
        return out

    def get_mission(self):
        return self._mission

    # ------------------------------------------------------------ Nav2
    def nav_ready(self) -> bool:
        if not (self.nav_client.server_is_ready() and self.spin_client.server_is_ready()):
            return False
        if self._nav_active:
            return True
        # Action servers exist after "configure" but reject goals until
        # "activate"; ask the lifecycle manager (polled, never blocking).
        fut = self._lifecycle_future
        if fut is not None and fut.done():
            try:
                self._nav_active = bool(fut.result().success)
            except Exception:  # noqa: BLE001
                self._nav_active = False
            self._lifecycle_future = None
        now = self.now()
        if self._servers_seen_at is None:
            self._servers_seen_at = now
        if not self._nav_active and self._lifecycle_future is None and now >= self._next_lifecycle_check:
            self._next_lifecycle_check = now + 1.0
            if self.lifecycle_client.service_is_ready():
                self._lifecycle_future = self.lifecycle_client.call_async(Trigger.Request())
            elif now - self._servers_seen_at > self.lifecycle_fallback_s:
                self.log("lifecycle_manager_navigation/is_active not available; assuming Nav2 is active", "warn")
                self._nav_active = True
        return self._nav_active

    def _register(self, kind):
        gid = next(self._ids)
        self._goals[gid] = _Goal(kind)
        return gid

    def _send(self, gid, client, goal):
        rec = self._goals[gid]
        if not client.server_is_ready():
            rec.status = GoalStatus.FAILED
            return
        fut = client.send_goal_async(goal)
        fut.add_done_callback(lambda f, g=gid: self._on_accept(g, f))

    def _on_accept(self, gid, fut):
        rec = self._goals.get(gid)
        if rec is None:
            return
        try:
            handle = fut.result()
        except Exception:  # noqa: BLE001
            rec.status = GoalStatus.FAILED
            return
        if not handle.accepted:
            rec.status = GoalStatus.FAILED
            return
        rec.handle = handle
        rec.status = GoalStatus.ACTIVE
        if rec.cancel_requested:
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(lambda f, g=gid: self._on_result(g, f))

    def _on_result(self, gid, fut):
        rec = self._goals.get(gid)
        if rec is None:
            return
        try:
            status = fut.result().status
        except Exception:  # noqa: BLE001
            rec.status = GoalStatus.FAILED
            return
        rec.status = {
            ActionStatus.STATUS_SUCCEEDED: GoalStatus.SUCCEEDED,
            ActionStatus.STATUS_CANCELED: GoalStatus.CANCELED,
            ActionStatus.STATUS_ABORTED: GoalStatus.FAILED,
        }.get(status, GoalStatus.FAILED)

    def send_nav_goal(self, x, y, yaw):
        gid = self._register("nav")
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self.global_frame  # zero stamp = latest TF
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation = quaternion_from_yaw(float(yaw))
        self._latest_nav = gid
        self._send(gid, self.nav_client, goal)
        self._prune()
        return gid

    def send_spin(self, angle):
        gid = self._register("spin")
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        allowance = 5.0 + 2.0 * abs(angle)
        goal.time_allowance = DurationMsg(sec=int(allowance), nanosec=0)
        self._send(gid, self.spin_client, goal)
        return gid

    def send_velocity(self, v, w):
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def send_backup(self, distance, speed=0.1):
        if not self.backup_client.server_is_ready():
            return self.send_spin(math.pi)
        gid = self._register("backup")
        goal = BackUp.Goal()
        goal.target.x = float(abs(distance))
        goal.speed = float(abs(speed))
        goal.time_allowance = DurationMsg(sec=int(5.0 + 2.0 * abs(distance) / max(abs(speed), 0.02)), nanosec=0)
        self._send(gid, self.backup_client, goal)
        return gid

    def goal_status(self, goal_id):
        rec = self._goals.get(goal_id)
        return GoalStatus.UNKNOWN if rec is None else rec.status

    def _cancel(self, rec):
        if rec.status.done:
            return
        if rec.handle is not None:
            rec.handle.cancel_goal_async()
        else:
            rec.cancel_requested = True

    def cancel_goal(self, goal_id):
        rec = self._goals.get(goal_id)
        if rec is None:
            return
        if rec.kind == "nav" and goal_id != self._latest_nav:
            return  # a newer goal already preempted it inside Nav2
        self._cancel(rec)

    def cancel_all(self):
        for rec in self._goals.values():
            self._cancel(rec)

    def _prune(self, keep=200):
        if len(self._goals) > keep:
            for gid in sorted(self._goals)[: len(self._goals) - keep]:
                if self._goals[gid].status.done:
                    del self._goals[gid]

    # ------------------------------------------------------------ comms
    def publish_state(self, s: TeamState):
        msg = RobotState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.global_frame
        msg.robot_id = s.robot_id
        msg.mode = s.mode
        msg.ready = bool(s.ready)
        msg.pose.x, msg.pose.y, msg.pose.theta = float(s.pose.x), float(s.pose.y), float(s.pose.yaw)
        msg.has_goal = s.goal is not None
        if s.goal is not None:
            msg.goal.x, msg.goal.y = float(s.goal[0]), float(s.goal[1])
        msg.victim_known = bool(s.victim_known)
        if s.victim is not None:
            msg.victim.x, msg.victim.y = float(s.victim[0]), float(s.victim[1])
        msg.at_victim = bool(s.at_victim)
        msg.victim_confirmed = bool(s.confirmed)
        self.state_pub.publish(msg)
        if self.status_pub is not None:  # midterm-style per-robot status
            st = MidtermStatus()
            st.human_found = bool(s.victim_known)
            if s.victim is not None:
                st.human_location.x, st.human_location.y = float(s.victim[0]), float(s.victim[1])
            self.status_pub.publish(st)

    def publish_victim(self, r: VictimReport):
        msg = VictimReportMsg()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.global_frame
        msg.reporter = r.reporter
        msg.location.x, msg.location.y = float(r.x), float(r.y)
        msg.observation_range = float(r.range) if math.isfinite(r.range) else 99.0
        msg.request_assistance = bool(r.request_assistance)
        if r.cov is not None:
            msg.covariance = [float(c) for c in r.cov]
        (self.found_pub if r.request_assistance else self.confirmed_pub).publish(msg)

    def publish_debug(self, info: DebugInfo):
        if self.marker_pub.get_subscription_count() == 0:
            return
        stamp = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        def mk(mid, ns, mtype, x, y, scale, rgba, z=0.1):
            m = Marker()
            m.header.frame_id = self.global_frame
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = f"{self.robot_id}/{ns}", mid, mtype, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), z
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            return m

        cands = info.candidates or []
        if cands:
            lo, hi = min(c.score for c in cands), max(c.score for c in cands)
            for i, c in enumerate(cands):
                t = 0.0 if hi == lo else (c.score - lo) / (hi - lo)
                col = (1.0 - t, t, 0.2 if c.kind == "frontier" else 1.0, 0.8)
                arr.markers.append(mk(i, "candidates", Marker.SPHERE, c.x, c.y, 0.15, col))
        if info.target is not None:
            arr.markers.append(mk(0, "target", Marker.CYLINDER, info.target.x, info.target.y, 0.3, (0.1, 0.4, 1.0, 0.9)))
        if info.slot is not None:
            arr.markers.append(mk(0, "slot", Marker.CUBE, info.slot.x, info.slot.y, 0.3, (1.0, 0.6, 0.0, 0.9)))
        if info.victim is not None:
            arr.markers.append(mk(0, "victim_estimate", Marker.SPHERE, info.victim[0], info.victim[1], 0.4, (1.0, 0.0, 0.0, 0.9), z=0.3))
        self.marker_pub.publish(arr)

    def log(self, msg, level="info"):
        # rclpy refuses to log from one call site with different severities
        # ("Logger severity cannot be changed between calls"), so each
        # severity gets its own line.
        logger = self.node.get_logger()
        if level == "warn":
            logger.warning(msg)
        elif level == "error":
            logger.error(msg)
        else:
            logger.info(msg)
