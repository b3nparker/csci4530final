"""Pure-Python helpers used by the launch file (and unit-tested).

Multi-robot TF strategy: one global ``/tf`` tree, every robot frame prefixed
with the robot name (``tb3_0/odom``, ``tb3_0/base_footprint``...).  That
needs

* the Gazebo plugins to publish prefixed frame ids  -> :func:`render_robot_sdf`
* robot_state_publisher with ``frame_prefix``       -> launch file
* slam_toolbox / Nav2 configured with prefixed frames and namespaced topics
                                                     -> :func:`render_nav2_params`, :func:`slam_params`
"""

from __future__ import annotations

import copy
import os
import tempfile
import xml.etree.ElementTree as ET

import yaml

TOKEN = "ROBOT"


# --------------------------------------------------------------------- SDF
def _set_child(parent: ET.Element, tag: str, text: str) -> None:
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.text = text


def render_robot_sdf(
    sdf_text: str,
    ns: str,
    camera_width: int | None = None,
    camera_height: int | None = None,
    camera_rate: float | None = None,
) -> str:
    """Prefix the frames published by the TurtleBot3 Gazebo plugins with
    ``ns/`` and optionally lighten the camera (two 1080p cameras at 30 Hz
    are a large share of Gazebo's CPU; YOLOX letterboxes to 640 px anyway).

    The ROS *namespace* of the plugins is set by spawn_entity.py
    (``-robot_namespace``), so topics become /ns/scan, /ns/odom, ...
    """
    root = ET.fromstring(sdf_text)
    seen = set()
    for plugin in root.iter("plugin"):
        fn = plugin.get("filename", "")
        if "diff_drive" in fn:
            _set_child(plugin, "odometry_frame", f"{ns}/odom")
            _set_child(plugin, "robot_base_frame", f"{ns}/base_footprint")
            seen.add("diff_drive")
        elif "ray_sensor" in fn:
            _set_child(plugin, "frame_name", f"{ns}/base_scan")
            seen.add("ray_sensor")
        elif "camera" in fn:
            _set_child(plugin, "frame_name", f"{ns}/camera_rgb_optical_frame")
            seen.add("camera")
        elif "imu" in fn:
            _set_child(plugin, "frame_name", f"{ns}/imu_link")
    missing = {"diff_drive", "ray_sensor"} - seen
    if missing:
        raise ValueError(f"robot SDF lacks expected Gazebo plugins: {sorted(missing)}")
    for sensor in root.iter("sensor"):
        if sensor.get("type") != "camera":
            continue
        if camera_rate:
            _set_child(sensor, "update_rate", f"{float(camera_rate):g}")
        image = sensor.find("camera/image")
        if image is not None:
            if camera_width:
                _set_child(image, "width", str(int(camera_width)))
            if camera_height:
                _set_child(image, "height", str(int(camera_height)))
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")


# --------------------------------------------------------------------- params
def _replace_token(obj, ns: str):
    if isinstance(obj, str):
        return obj.replace(TOKEN, ns)
    if isinstance(obj, list):
        return [_replace_token(v, ns) for v in obj]
    if isinstance(obj, dict):
        return {k: _replace_token(v, ns) for k, v in obj.items()}
    return obj


def render_nav2_params(template: dict, ns: str, use_sim_time: bool = True) -> dict:
    """Substitute ``ROBOT`` with the namespace and nest everything under the
    namespace key so the parameters match /<ns>/<node> (and the nested
    /<ns>/local_costmap/local_costmap, ...)."""
    data = _replace_token(copy.deepcopy(template), ns)

    def force_sim_time(d):
        if isinstance(d, dict):
            if "ros__parameters" in d and isinstance(d["ros__parameters"], dict):
                d["ros__parameters"]["use_sim_time"] = use_sim_time
            for v in d.values():
                force_sim_time(v)

    force_sim_time(data)
    return {ns: data}


def slam_params(template: dict, ns: str, use_sim_time: bool = True) -> dict:
    """Flat parameter dict for one namespaced slam_toolbox instance."""
    p = dict(template.get("slam_toolbox", {}).get("ros__parameters", template))
    p.update(
        {
            "odom_frame": f"{ns}/odom",
            "map_frame": f"{ns}/map",
            "base_frame": f"{ns}/base_footprint",
            "scan_topic": f"/{ns}/scan",
            "map_name": f"/{ns}/map",
            "use_sim_time": use_sim_time,
        }
    )
    return p


def write_temp_yaml(data: dict, prefix: str) -> str:
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
    return path


def write_temp_text(text: str, prefix: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def parse_robots(spec: str) -> list[tuple[str, float, float, float]]:
    """'tb3_0:-2.5,3.5,0;tb3_1:-2.0,-0.5,0' -> [(name, x, y, yaw), ...]"""
    out = []
    for item in filter(None, (s.strip() for s in spec.split(";"))):
        name, _, pose = item.partition(":")
        vals = [float(v) for v in pose.split(",")] if pose else []
        vals += [0.0] * (3 - len(vals))
        out.append((name.strip(), vals[0], vals[1], vals[2]))
    if len({r[0] for r in out}) != len(out):
        raise ValueError(f"duplicate robot names in '{spec}'")
    return out
