"""Monocular person localisation from a low camera, with honest uncertainty.

The TurtleBot3 Waffle camera is ~0.12 m above the floor. Two range cues exist:

* **Ground contact** (the midterm method): the ray through the bottom of the
  bounding box hits the floor at d = h_cam / tan(angle below horizon). The
  angle is tiny at range, so d is extremely sensitive to the pixel row:
  sigma_d ~= d^2 / h_cam * sigma_angle. That is ~0.16 m per pixel at 4 m, and
  is why the first Gazebo run reported the victim 1.7 m too far away.
* **Apparent height**: with the whole body in view, tan(top) + tan(bottom) =
  H_person / d for a level pinhole camera (independent of camera height), so
  the relative error stays ~7 %. The head is only in view beyond ~5 m with
  the Waffle's 35 deg vertical field of view, so this helps at long range.

The *bearing* (the image column) is accurate either way. Each detection
therefore becomes a 2-D Gaussian that is long along the line of sight and
thin across it; fusing views from different positions (the approaching
robot, the other robot) triangulates the victim. See core/victim.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @staticmethod
    def from_fov(width: int, height: int, hfov: float) -> "CameraModel":
        f = (width / 2.0) / math.tan(hfov / 2.0)
        return CameraModel(f, f, width / 2.0, height / 2.0, width, height)


@dataclass
class RangeEstimate:
    d: float
    sigma: float
    method: str


def ground_range_sigma(d: float, cam_height: float, fy: float, pixel_sigma: float, pitch_sigma: float) -> float:
    """1-sigma error of the ground-contact range at distance ``d``."""
    s_angle = math.hypot(pixel_sigma / fy, pitch_sigma)
    h = max(cam_height, 0.02)
    # d = h / tan(a)  ->  |dd/da| = h / sin(a)^2 = (h^2 + d^2) / h
    return (h * h + d * d) / h * s_angle


def ground_range(v_bottom: float, cam: CameraModel, cam_height: float, pixel_sigma: float = 5.0,
                 pitch_sigma: float = 0.005, margin: float = 3.0) -> RangeEstimate | None:
    """Range from the bottom edge of the box (level camera). None if the feet
    are cut off by the image border or the row is at/above the horizon."""
    if v_bottom >= cam.height - margin:
        return None
    tan_a = (v_bottom - cam.cy) / cam.fy
    if tan_a <= 1e-4:
        return None
    d = cam_height / tan_a
    return RangeEstimate(d, ground_range_sigma(d, cam_height, cam.fy, pixel_sigma, pitch_sigma), "ground")


def height_range(v_top: float, v_bottom: float, cam: CameraModel, person_height: float = 1.75,
                 height_rel_sigma: float = 0.15, pixel_sigma: float = 5.0, margin: float = 3.0) -> RangeEstimate | None:
    """Range from the apparent height; None unless head and feet are both in view."""
    if v_top <= margin or v_bottom >= cam.height - margin:
        return None
    s = (cam.cy - v_top) / cam.fy + (v_bottom - cam.cy) / cam.fy
    if s <= 1e-4:
        return None
    d = person_height / s
    h_px = s * cam.fy
    rel = math.hypot(height_rel_sigma, math.sqrt(2.0) * pixel_sigma / h_px)
    return RangeEstimate(d, d * rel, "height")


def fuse_ranges(*estimates: RangeEstimate | None) -> RangeEstimate | None:
    """Inverse-variance fusion of the available range cues."""
    est = [e for e in estimates if e is not None and math.isfinite(e.d) and e.sigma > 0]
    if not est:
        return None
    w = [1.0 / (e.sigma ** 2) for e in est]
    d = sum(wi * e.d for wi, e in zip(w, est)) / sum(w)
    return RangeEstimate(d, math.sqrt(1.0 / sum(w)), "+".join(e.method for e in est))


def bearing_sigma(cam: CameraModel, pixel_sigma: float = 5.0, extra: float = 0.02) -> float:
    """Column noise plus image/TF timing while the robot turns."""
    return math.hypot(pixel_sigma / cam.fx, extra)


def observation_cov(cam_xy, target_xy, sigma_r: float, sigma_b: float, floor: float = 0.05, range_floor: float = 0.3) -> np.ndarray:
    """2x2 covariance: sigma_r along the line of sight, d*sigma_b across it."""
    dx, dy = target_xy[0] - cam_xy[0], target_xy[1] - cam_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return np.eye(2) * max(sigma_r, floor) ** 2
    u = np.array([dx / d, dy / d])
    v = np.array([-u[1], u[0]])
    s_r = max(sigma_r, range_floor)  # a partly hidden person biases every range cue
    s_t = max(d * sigma_b, floor)
    return s_r ** 2 * np.outer(u, u) + s_t ** 2 * np.outer(v, v)


def person_pixel_rows(d: float, cam_height: float, person_height: float, cam: CameraModel) -> tuple[float, float]:
    """Where a person at horizontal distance d appears (level camera); for
    simulation and tests. Rows may fall outside the image (clipped)."""
    v_bottom = cam.cy + cam.fy * cam_height / d
    v_top = cam.cy - cam.fy * (person_height - cam_height) / d
    return v_top, v_bottom
