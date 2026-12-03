"""Team map server: puts every robot in one ``map`` frame and merges maps.

1. Frame alignment (once per robot, while it still sits at its spawn pose):
   reads ``<r>/odom -> <r>/base_footprint`` and the configured spawn pose,
   and publishes the static transform ``map -> <r>/map``
   (see core.merge.alignment_from_spawn).  With this, the TF tree is

       map ─┬─ tb3_0/map ── tb3_0/odom ── tb3_0/base_footprint ── ...
            └─ tb3_1/map ── tb3_1/odom ── tb3_1/base_footprint ── ...

   so Nav2, the BTs and the detectors of both robots all work in ``map``.
2. Map merging: subscribes to ``/<r>/map`` (each robot's slam_toolbox) and
   publishes the fused grid on ``/map`` (latched). Both Nav2 global costmaps
   use it as their static layer, so a robot called to the victim can plan
   through rooms only its teammate has mapped.
3. Camera coverage: ray-casts each robot's camera view (2.5-5 m, where a
   low camera can detect a standing person) on the merged map and publishes
   ``/camera_coverage`` (visit counts) with the same geometry.
4. Teammate ghosts: each robot's LiDAR sees the other robot, so a SLAM map
   can keep an obstacle where the teammate once stood. Cells a robot body
   has swept through are forced free in the merged map.
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from rescue_interfaces.msg import VictimReport

from ..core.coverage import update_coverage
from ..core.grid import UNKNOWN, Pose2D
from ..core.merge import apply_keepout, GridCanvas, alignment_from_spawn, clear_swept, mark_swept, merge_maps
from .conversions import LATCHED, LATCHED_HISTORY, grid_from_msg, grid_to_msg, pose_from_transform, quaternion_from_yaw


class MapMerger(Node):
    def __init__(self):
        super().__init__("map_merger")
        self.robots = list(self.declare_parameter("robots", ["tb3_0", "tb3_1"]).value)
        self.global_frame = self.declare_parameter("global_frame", "map").value
        self.resolution = float(self.declare_parameter("resolution", 0.05).value)
        self.merge_rate = float(self.declare_parameter("merge_rate", 1.0).value)
        self.coverage_rate = float(self.declare_parameter("coverage_rate", 2.0).value)
        self.camera_fov = float(self.declare_parameter("camera_fov", 1.02974).value)
        self.camera_range = float(self.declare_parameter("camera_range", 5.0).value)
        self.camera_min_range = float(self.declare_parameter("camera_min_range", 2.5).value)
        self.canvas_margin = float(self.declare_parameter("canvas_margin", 7.0).value)
        self.align_from_odom = bool(self.declare_parameter("align_from_odom", True).value)
        self.swept_radius = float(self.declare_parameter("swept_radius", 0.15).value)
        self.spawn = {}
        for r in self.robots:
            xyz = self.declare_parameter(f"{r}.initial_pose", [0.0, 0.0, 0.0]).value
            self.spawn[r] = Pose2D(float(xyz[0]), float(xyz[1]), float(xyz[2]) if len(xyz) > 2 else 0.0)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.static_br = StaticTransformBroadcaster(self)
        self.alignment: dict[str, Pose2D] = {}
        self.local_maps = {}
        self.victim = None

        for r in self.robots:
            self.create_subscription(OccupancyGrid, f"/{r}/map", lambda m, r=r: self._on_map(r, m), LATCHED)
        self.create_subscription(VictimReport, "/victim_found", self._on_victim, LATCHED_HISTORY)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.cov_pub = self.create_publisher(OccupancyGrid, "/camera_coverage", LATCHED)

        self.canvas = GridCanvas(self.resolution, pad=2.0, frame_id=self.global_frame)
        self.canvas.add_layer("map", UNKNOWN)
        self.canvas.add_layer("coverage", 0)
        self.canvas.add_layer("swept", 0)
        flat = list(self.declare_parameter("keepout", [0.0]).value)
        n = len(flat) // 3
        self.keepout = [(float(flat[3 * i]), float(flat[3 * i + 1]), float(flat[3 * i + 2])) for i in range(n)]
        if self.keepout:
            self.get_logger().info(f"keep-out zones (x, y, r): {self.keepout}")
        self.merged = None
        self.last_pose = {}
        self.footprints = {}

        self.map_count = {r: 0 for r in self.robots}
        self.create_timer(10.0, self._report_maps)
        self.create_timer(0.5, self._align)
        self.create_timer(1.0 / self.merge_rate, self._merge)
        self.create_timer(1.0 / self.coverage_rate, self._coverage)
        self.get_logger().info(f"merging maps of {self.robots} into '{self.global_frame}'")

    # -------------------------------------------------------------- inputs
    def _on_map(self, robot, msg):
        try:
            self.local_maps[robot] = grid_from_msg(msg)
        except ValueError as e:
            self.get_logger().error(f"{robot}: {e}", throttle_duration_sec=5.0)
            return
        if self.map_count[robot] == 0:
            g = self.local_maps[robot]
            self.get_logger().info(f"first SLAM map from {robot}: {g.width}x{g.height}, {int(g.free_mask().sum())} free cells")
        self.map_count[robot] += 1

    def _report_maps(self):
        """Health line: SLAM maps received and free area per robot (diagnoses a stalled slam_toolbox)."""
        parts = []
        for r in self.robots:
            g = self.local_maps.get(r)
            free = 0.0 if g is None else float(g.free_mask().sum()) * g.resolution**2
            parts.append(f"{r}: {self.map_count[r]} maps, {free:.0f} m2 free")
        line = "maps: " + "; ".join(parts)
        if any(self.map_count[r] == 0 for r in self.robots):
            self.get_logger().warning(line + "  <- no SLAM map yet from some robot")
        else:
            self.get_logger().info(line)

    def _on_victim(self, msg):
        self.victim = (msg.location.x, msg.location.y)

    # -------------------------------------------------------------- alignment
    def _align(self):
        pending = [r for r in self.robots if r not in self.alignment]
        if not pending:
            return
        for r in pending:
            if self.align_from_odom:
                try:
                    tf = self.tf_buffer.lookup_transform(f"{r}/odom", f"{r}/base_footprint", Time())
                except TransformException as e:
                    self.get_logger().info(f"waiting for {r} odometry: {e}", throttle_duration_sec=5.0)
                    continue
                base_in_odom = pose_from_transform(tf)
            else:
                base_in_odom = Pose2D(0.0, 0.0, 0.0)
            a = alignment_from_spawn(self.spawn[r], base_in_odom)
            self.alignment[r] = a
            self.get_logger().info(
                f"aligned {r}: {self.global_frame} -> {r}/map = ({a.x:.3f}, {a.y:.3f}, {math.degrees(a.yaw):.1f} deg)"
            )
        self._publish_static()

    def _publish_static(self):
        now = self.get_clock().now().to_msg()
        tfs = []
        for r, a in self.alignment.items():
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = self.global_frame
            t.child_frame_id = f"{r}/map"
            t.transform.translation.x, t.transform.translation.y = a.x, a.y
            t.transform.rotation = quaternion_from_yaw(a.yaw)
            tfs.append(t)
        self.static_br.sendTransform(tfs)

    # -------------------------------------------------------------- merging
    def _robot_pose(self, r):
        try:
            return pose_from_transform(self.tf_buffer.lookup_transform(self.global_frame, f"{r}/base_footprint", Time()))
        except TransformException:
            return None

    def _merge(self):
        maps = {r: (self.local_maps[r], self.alignment[r]) for r in self.robots if r in self.local_maps and r in self.alignment}
        if not maps:
            return
        keep = [(p.x, p.y) for p in (self._robot_pose(r) for r in self.robots) if p is not None]
        if self.victim is not None:
            keep.append(self.victim)
        self.merged = merge_maps(self.canvas, maps, "map", keep_around=keep, margin=self.canvas_margin)
        if self.swept_radius > 0:
            self.merged.data = clear_swept(self.merged.data, self.canvas.layers["swept"])
        apply_keepout(self.merged, self.keepout)
        stamp = self.get_clock().now().to_msg()
        self.map_pub.publish(grid_to_msg(self.merged, stamp, self.global_frame))
        # coverage is published with the map so both always share a geometry
        self.cov_pub.publish(grid_to_msg(self.canvas.grid("coverage"), stamp, self.global_frame))

    def _coverage(self):
        if self.merged is None:
            return
        grid = self.canvas.grid("map")
        cov = self.canvas.layers["coverage"]
        for r in self.robots:
            p = self._robot_pose(r)
            if p is None:
                continue
            self.footprints[r], _ = update_coverage(
                cov, grid, p, self.camera_fov, self.camera_range, self.camera_min_range, self.footprints.get(r)
            )
            if self.swept_radius > 0:
                prev = self.last_pose.get(r, (p.x, p.y))
                if math.hypot(p.x - prev[0], p.y - prev[1]) < 1.0:  # ignore TF jumps
                    mark_swept(self.canvas.layers["swept"], grid, prev, (p.x, p.y), self.swept_radius)
                self.last_pose[r] = (p.x, p.y)


def main(args=None):
    rclpy.init(args=args)
    node = MapMerger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
