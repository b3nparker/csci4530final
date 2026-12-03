"""Victim detector for one robot, built on the midterm ``HumanDetector``.

The YOLOX pre/post-processing, NMS and ground-plane projection are the
midterm code, unchanged. This subclass adds what the two-robot setup needs:

* configurable frames (``camera_frame`` = ``<robot>/camera_rgb_optical_frame``,
  ``target_frame`` = the shared ``map``) and TF lookup at the image stamp,
* a rate limit (two YOLOX instances + Gazebo share one CPU),
* a continuous ``detections`` stream (rescue_interfaces/VictimDetection),
  because the teammate must be able to *re-detect* (confirm) the victim
  after the midterm node's one-shot ``human_location`` has fired. That
  latched topic is still published for compatibility.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import TransformException

from midterm.human_detector import HumanDetector
from rescue_interfaces.msg import VictimDetection

from ..core.victim_geometry import (
    CameraModel,
    RangeEstimate,
    bearing_sigma,
    fuse_ranges,
    ground_range_sigma,
    height_range,
)


class VictimDetector(HumanDetector):
    def __init__(self):
        super().__init__()
        self.camera_frame = self.declare_parameter("camera_frame", "camera_rgb_optical_frame").value
        self.target_frame = self.declare_parameter("target_frame", "map").value
        self.max_rate = float(self.declare_parameter("max_rate_hz", 4.0).value)
        self.confirm_frames = int(self.declare_parameter("confirm_frames", 3).value)
        self.max_range = float(self.declare_parameter("max_range", 8.0).value)
        self.person_height = float(self.declare_parameter("person_height", 1.75).value)
        self.pixel_sigma = float(self.declare_parameter("pixel_sigma", 5.0).value)
        self.pitch_sigma = float(self.declare_parameter("pitch_sigma", 0.005).value)
        self._img_w, self._img_h = 0, 0
        self._last_geo = None
        self.det_pub = self.create_publisher(VictimDetection, "detections", 10)
        self._last_t = None
        self._stamp = None
        self._streak: list[tuple[float, float, float, float]] = []  # x, y, range, score
        self._cam_xy = None
        self._last_score = 0.0
        self._stats = {"frames": 0, "people": 0, "located": 0, "published": 0, "best_score": 0.0}
        self.create_timer(10.0, self._heartbeat)
        self.get_logger().info(
            f"victim detector: {self.camera_frame} -> {self.target_frame}, <= {self.max_rate:.1f} Hz, "
            f"{self.confirm_frames} consecutive frames"
        )

    # ------------------------------------------------------------------ input
    def image_callback(self, msg):
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self._last_t is not None and 0.0 <= t - self._last_t < 1.0 / max(self.max_rate, 0.1):
            return
        self._last_t = t
        self._stamp = msg.header.stamp
        self._img_w, self._img_h = int(msg.width), int(msg.height)
        self._stats["frames"] += 1
        super().image_callback(msg)

    def _heartbeat(self):
        st = self._stats
        self.get_logger().info(
            f"detector: {st['frames']} frames, {st['people']} with a person "
            f"(best score {st['best_score']:.2f}), {st['located']} located, {st['published']} published"
        )
        self._stats = {k: 0 for k in st} | {"best_score": 0.0}

    def detect_people(self, img):
        people = super().detect_people(img)
        self._last_score = max((s for _, s in people), default=0.0)
        if people:
            self._stats["people"] += 1
            self._stats["best_score"] = max(self._stats["best_score"], self._last_score)
        return people

    # ------------------------------------------------------------------ geometry
    def _camera_tf(self):
        try:
            return self.tf_buffer.lookup_transform(self.target_frame, self.camera_frame, Time.from_msg(self._stamp))
        except TransformException:
            pass
        try:  # image stamp slightly ahead of / behind the TF buffer: use latest
            return self.tf_buffer.lookup_transform(self.target_frame, self.camera_frame, Time())
        except TransformException as e:
            self.get_logger().warn(f"no transform yet: {e}", throttle_duration_sec=2.0)
            return None

    def locate_person(self, box):
        """Bearing from the box column (accurate); range from the feet's ground
        contact and, when head and feet are both in view, from the apparent
        height, each with its own error model (core/victim_geometry.py)."""
        if self.K is None or self._stamp is None or not self._img_h:
            return None
        x, y, w, h = box
        u, v_bot, v_top = x + w / 2, y + h, y
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        cam_model = CameraModel(fx, fy, cx, cy, self._img_w, self._img_h)
        tf = self._camera_tf()
        if tf is None:
            return None
        a, b = PointStamped(), PointStamped()
        b.point.x, b.point.y, b.point.z = (u - cx) / fx, (v_bot - cy) / fy, 1.0
        pa, pb = do_transform_point(a, tf), do_transform_point(b, tf)
        cam = np.array([pa.point.x, pa.point.y, pa.point.z])
        direction = np.array([pb.point.x, pb.point.y, pb.point.z]) - cam
        horiz = np.hypot(direction[0], direction[1])
        if horiz < 1e-6:
            return None
        azimuth = (direction[0] / horiz, direction[1] / horiz)
        cam_h = float(cam[2])
        ground = None
        if v_bot < self._img_h - 3 and direction[2] < 0:
            d_g = float(cam_h / (-direction[2] / horiz))  # ray/floor intersection (uses the real camera pitch)
            ground = RangeEstimate(d_g, ground_range_sigma(d_g, cam_h, fy, self.pixel_sigma, self.pitch_sigma), "ground")
        tall = height_range(v_top, v_bot, cam_model, self.person_height, 0.15, self.pixel_sigma)
        est = fuse_ranges(ground, tall)
        if est is None or est.d > self.max_range:
            return None
        self._cam_xy = (float(cam[0]), float(cam[1]))
        self._last_geo = (est.d, est.sigma, bearing_sigma(cam_model, self.pixel_sigma))
        self._stats["located"] += 1
        return float(cam[0] + est.d * azimuth[0]), float(cam[1] + est.d * azimuth[1])

    # ------------------------------------------------------------------ output
    def confirm(self, loc):
        if loc is None:
            self._streak.clear()
        else:
            rng = math.hypot(loc[0] - self._cam_xy[0], loc[1] - self._cam_xy[1]) if self._cam_xy else 0.0
            sig_r, sig_b = (self._last_geo[1], self._last_geo[2]) if self._last_geo else (0.0, 0.0)
            self._streak.append((loc[0], loc[1], rng, self._last_score, sig_r, sig_b))
            self._streak = self._streak[-self.confirm_frames :]
            if len(self._streak) >= self.confirm_frames:
                xs, ys, rs, ss, srs, sbs = zip(*self._streak)
                msg = VictimDetection()
                msg.header.stamp = self._stamp
                msg.header.frame_id = self.target_frame
                msg.location.x, msg.location.y = float(np.mean(xs)), float(np.mean(ys))
                msg.range = float(rs[-1])
                msg.score = float(np.mean(ss))
                msg.consecutive_frames = len(self._streak)
                if self._cam_xy is not None:
                    msg.camera.x, msg.camera.y = self._cam_xy
                msg.range_sigma = float(np.mean(srs))
                msg.bearing_sigma = float(np.mean(sbs))
                self.det_pub.publish(msg)
                self._stats["published"] += 1
        super().confirm(loc)  # midterm one-shot latched human_location


def main(args=None):
    rclpy.init(args=args)
    node = VictimDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
