"""Mission referee: starts the clock, checks the success criterion, logs results.

* Starts the mission (``/mission/status`` -> RUNNING) once every robot's BT
  reports ``ready`` (plus ``start_delay``), so setup time is not counted.
* SUCCEEDED as soon as *both* robots are within ``success_radius`` (2 m) of
  the ground-truth victim; TIMED_OUT after ``timeout`` (300 s). Robot
  positions come from Gazebo (``/gazebo/model_states``, needs the
  gazebo_ros_state plugin that the bundled world loads) and fall back to TF.
* Writes a JSON summary (time to find, time to success, who found it,
  estimate error...) to ``results_dir``.
"""

from __future__ import annotations

import json
import math
import os
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rescue_interfaces.msg import MissionStatus, RobotState, VictimReport

from ..core.mission import MissionJudge
from .conversions import LATCHED, LATCHED_HISTORY, RELIABLE

try:
    from gazebo_msgs.msg import ModelStates
except ImportError:  # pragma: no cover
    ModelStates = None


class MissionMonitor(Node):
    def __init__(self):
        super().__init__("mission_monitor")
        self.robots = list(self.declare_parameter("robots", ["tb3_0", "tb3_1"]).value)
        vx = float(self.declare_parameter("victim_x", 6.1).value)
        vy = float(self.declare_parameter("victim_y", -4.4).value)
        self.radius = float(self.declare_parameter("success_radius", 2.0).value)
        self.timeout = float(self.declare_parameter("timeout", 300.0).value)
        self.start_delay = float(self.declare_parameter("start_delay", 2.0).value)
        self.global_frame = self.declare_parameter("global_frame", "map").value
        self.use_gt = bool(self.declare_parameter("use_ground_truth", True).value)
        # seconds after the result before this node exits (the launch file then
        # stops everything); negative = keep running
        self.exit_after = float(self.declare_parameter("exit_after", 5.0).value)
        self.results_dir = os.path.expanduser(
            self.declare_parameter("results_dir", "~/.ros/multi_rescue_results").value
        )
        self.judge = MissionJudge(self.robots, (vx, vy), self.radius, self.timeout)

        self.states: dict[str, RobotState] = {}
        self.report = None
        self.confirmed_by: set[str] = set()
        self.gt: dict[str, tuple[float, float]] = {}
        self.gt_stamp = None
        self.all_ready_since = None
        self.wall_start = None
        self.written = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(RobotState, "/team/robot_state", self._on_state, RELIABLE)
        self.create_subscription(VictimReport, "/victim_found", self._on_report, LATCHED_HISTORY)
        self.create_subscription(VictimReport, "/victim_confirmed", self._on_confirmed, LATCHED_HISTORY)
        if ModelStates is not None and self.use_gt:
            self.create_subscription(ModelStates, "/gazebo/model_states", self._on_models, 1)
        self.status_pub = self.create_publisher(MissionStatus, "/mission/status", LATCHED)
        self.marker_pub = self.create_publisher(MarkerArray, "/mission/markers", LATCHED)
        self.create_timer(0.1, self._tick)
        self.create_timer(0.5, self._publish)
        self._publish_markers(vx, vy)
        self.get_logger().info(
            f"mission: robots {self.robots}, victim ({vx:.2f}, {vy:.2f}), success radius {self.radius} m, "
            f"timeout {self.timeout:.0f} s"
        )

    # ---------------------------------------------------------------- inputs
    def _on_state(self, msg):
        self.states[msg.robot_id] = msg

    def _on_report(self, msg):
        self.report = (msg.reporter, msg.location.x, msg.location.y)

    def _on_confirmed(self, msg):
        if msg.reporter not in self.confirmed_by:
            self.confirmed_by.add(msg.reporter)
            self.get_logger().info(f"{msg.reporter} confirmed the victim at ({msg.location.x:.2f}, {msg.location.y:.2f})")

    def _on_models(self, msg):
        for name, pose in zip(msg.name, msg.pose):
            if name in self.robots:
                self.gt[name] = (pose.position.x, pose.position.y)
        self.gt_stamp = self.now()

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _positions(self):
        if self.gt_stamp is not None and self.now() - self.gt_stamp < 2.0 and len(self.gt) == len(self.robots):
            return dict(self.gt)
        out = {}
        for r in self.robots:
            try:
                tf = self.tf_buffer.lookup_transform(self.global_frame, f"{r}/base_footprint", Time())
                out[r] = (tf.transform.translation.x, tf.transform.translation.y)
            except TransformException:
                pass
        return out

    # ---------------------------------------------------------------- logic
    def _tick(self):
        now = self.now()
        ready_now = bool(self.robots) and all(r in self.states and self.states[r].ready for r in self.robots)
        if self.judge.state == "WAITING":
            if ready_now:
                self.all_ready_since = self.all_ready_since if self.all_ready_since is not None else now
                if now - self.all_ready_since >= self.start_delay:
                    self.judge.start(now)
                    self.wall_start = time.time()
                    self.get_logger().info("all robots ready -> mission STARTED")
                    self._publish()
            else:
                self.all_ready_since = None
            return
        before = self.judge.state
        confirmed = {r: s.victim_confirmed or r in self.confirmed_by for r, s in self.states.items()}
        for r in self.confirmed_by:
            confirmed[r] = True
        self.judge.update(now, self._positions(), None, confirmed, self.report)
        res = self.judge.result
        if self.report is not None and res.first_report_time == now:
            self.get_logger().info(f"victim reported by {res.first_reporter} after {res.rel(now):.1f} s")
        if self.judge.state != before:
            self._publish()
            self._finish()

    def _finish(self):
        if self.written:
            return
        self.written = True
        s = self.judge.result.summary()
        s["wall_clock_elapsed_s"] = round(time.time() - (self.wall_start or time.time()), 1)
        s["victim_ground_truth"] = list(self.judge.victim)
        s["success_radius_m"] = self.radius
        s["timeout_s"] = self.timeout
        lines = [f"MISSION {s['state']}"]
        lines.append(f"  time to find     : {s['time_to_find_s']} s (by {s['found_by'] or '-'})")
        lines.append(f"  time to success  : {s['time_to_success_s']} s (sim), wall {s['wall_clock_elapsed_s']} s")
        lines.append(f"  final distances  : {s['final_distance_to_victim_m']}")
        lines.append(f"  confirmations    : {s['visual_confirmation_s']}")
        lines.append(f"  estimate error   : {s['victim_estimate_error_m']} m")
        if s["state"] == "SUCCEEDED":
            self.get_logger().info("\n".join(lines))
        else:
            self.get_logger().warning("\n".join(lines))
        try:
            os.makedirs(self.results_dir, exist_ok=True)
            path = os.path.join(self.results_dir, time.strftime("mission_%Y%m%d_%H%M%S.json"))
            with open(path, "w") as f:
                json.dump(s, f, indent=2)
            self.get_logger().info(f"results written to {path}")
        except OSError as e:
            self.get_logger().error(f"could not write results: {e}")
        if self.exit_after >= 0.0:
            self.get_logger().info(f"shutting the simulation down in {self.exit_after:.0f} s (exit_on_finish:=false to keep it running)")
            self._exit_timer = self.create_timer(max(self.exit_after, 0.1), self._exit, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _exit(self):
        raise SystemExit(0)

    # ---------------------------------------------------------------- output
    def _publish(self):
        r = self.judge.result
        msg = MissionStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.global_frame
        msg.state = r.state
        if r.start_time is not None:
            sec = int(r.start_time)
            msg.start_time.sec = sec
            msg.start_time.nanosec = int((r.start_time - sec) * 1e9)
        msg.elapsed = float(self.judge.elapsed(self.now()))
        msg.time_to_find = float(r.rel(r.first_report_time)) if r.first_report_time is not None else -1.0
        msg.time_to_success = float(r.rel(r.end_time)) if r.state == "SUCCEEDED" else -1.0
        msg.found_by = r.first_reporter
        msg.robot_ids = list(self.robots)
        msg.distances_to_victim = [float(r.final_distances.get(k, math.nan)) for k in self.robots]
        msg.robots_confirmed = [k in r.confirm_times for k in self.robots]
        self.status_pub.publish(msg)

    def _publish_markers(self, vx, vy):
        arr = MarkerArray()
        for i, (mtype, sz, a) in enumerate([(Marker.CYLINDER, 0.3, 0.9), (Marker.CYLINDER, 2 * self.radius, 0.15)]):
            m = Marker()
            m.header.frame_id = self.global_frame
            m.ns, m.id, m.type, m.action = "victim_ground_truth", i, mtype, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = vx, vy, 0.01 if i else 0.85
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = sz
            m.scale.z = 0.02 if i else 1.7
            m.color.r, m.color.a = 1.0, a
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = MissionMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
