"""Tests for the launch helpers (no ROS needed)."""

import os
import xml.etree.ElementTree as ET

import pytest
import yaml

from multi_rescue.launch_utils import parse_robots, render_nav2_params, render_robot_sdf, slam_params

HERE = os.path.dirname(__file__)
CONFIG = os.path.join(HERE, "..", "config")

# Shape of turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf (Humble), trimmed.
WAFFLE_SDF = """<?xml version="1.0" ?>
<sdf version="1.5">
  <model name="turtlebot3_waffle">
    <link name="base_scan">
      <sensor name="hls_lfcd_lds" type="ray">
        <plugin name="turtlebot3_laserscan" filename="libgazebo_ros_ray_sensor.so">
          <ros><remapping>~/out:=scan</remapping></ros>
          <output_type>sensor_msgs/LaserScan</output_type>
          <frame_name>base_scan</frame_name>
        </plugin>
      </sensor>
    </link>
    <link name="camera_rgb_frame">
      <sensor name="camera" type="camera">
        <update_rate>30</update_rate>
        <camera name="intel_realsense_r200">
          <horizontal_fov>1.02974</horizontal_fov>
          <image><width>1920</width><height>1080</height><format>R8G8B8</format></image>
        </camera>
        <plugin name="camera_driver" filename="libgazebo_ros_camera.so"><ros></ros></plugin>
      </sensor>
    </link>
    <link name="imu_link">
      <sensor name="tb3_imu" type="imu">
        <plugin name="turtlebot3_imu" filename="libgazebo_ros_imu_sensor.so"><ros><remapping>~/out:=imu</remapping></ros></plugin>
      </sensor>
    </link>
    <plugin name="turtlebot3_diff_drive" filename="libgazebo_ros_diff_drive.so">
      <ros></ros>
      <odometry_frame>odom</odometry_frame>
      <robot_base_frame>base_footprint</robot_base_frame>
    </plugin>
    <plugin name="turtlebot3_joint_state" filename="libgazebo_ros_joint_state_publisher.so">
      <ros><remapping>~/out:=joint_states</remapping></ros>
    </plugin>
  </model>
</sdf>"""


def test_render_sdf_prefixes_frames_and_camera():
    out = ET.fromstring(render_robot_sdf(WAFFLE_SDF, "tb3_1", 960, 540, 15))
    plugins = {p.get("name"): p for p in out.iter("plugin")}
    assert plugins["turtlebot3_diff_drive"].find("odometry_frame").text == "tb3_1/odom"
    assert plugins["turtlebot3_diff_drive"].find("robot_base_frame").text == "tb3_1/base_footprint"
    assert plugins["turtlebot3_laserscan"].find("frame_name").text == "tb3_1/base_scan"
    assert plugins["camera_driver"].find("frame_name").text == "tb3_1/camera_rgb_optical_frame"
    assert plugins["turtlebot3_imu"].find("frame_name").text == "tb3_1/imu_link"
    cam = next(s for s in out.iter("sensor") if s.get("type") == "camera")
    assert cam.find("update_rate").text == "15"
    assert cam.find("camera/image/width").text == "960"
    assert cam.find("camera/horizontal_fov").text == "1.02974"  # FOV untouched


def test_render_sdf_rejects_unknown_model():
    with pytest.raises(ValueError):
        render_robot_sdf("<sdf><model name='x'/></sdf>", "tb3_0")


def test_nav2_params_are_namespaced():
    with open(os.path.join(CONFIG, "nav2_multi.yaml")) as f:
        tpl = yaml.safe_load(f)
    p = render_nav2_params(tpl, "tb3_0")
    assert list(p) == ["tb3_0"]
    r = p["tb3_0"]
    assert r["bt_navigator"]["ros__parameters"]["robot_base_frame"] == "tb3_0/base_link"
    assert r["bt_navigator"]["ros__parameters"]["global_frame"] == "map"
    lc = r["local_costmap"]["local_costmap"]["ros__parameters"]
    assert lc["global_frame"] == "tb3_0/odom" and lc["voxel_layer"]["scan"]["topic"] == "/tb3_0/scan"
    gc = r["global_costmap"]["global_costmap"]["ros__parameters"]
    assert gc["static_layer"]["map_topic"] == "/map"  # merged team map
    assert r["behavior_server"]["ros__parameters"]["global_frame"] == "tb3_0/odom"
    text = yaml.safe_dump(p)
    assert "ROBOT" not in text
    assert set(r["lifecycle_manager_navigation"]["ros__parameters"]["node_names"]) <= set(r)


def test_slam_params():
    with open(os.path.join(CONFIG, "slam_multi.yaml")) as f:
        tpl = yaml.safe_load(f)
    p = slam_params(tpl, "tb3_1")
    assert p["map_frame"] == "tb3_1/map" and p["odom_frame"] == "tb3_1/odom"
    assert p["base_frame"] == "tb3_1/base_footprint"
    assert p["scan_topic"] == "/tb3_1/scan" and p["map_name"] == "/tb3_1/map"
    assert p["do_loop_closing"] is False and p["resolution"] == 0.05


def test_parse_robots():
    assert parse_robots("tb3_0:-2.5,3.5,0.0;tb3_1:-2.0,-0.5") == [
        ("tb3_0", -2.5, 3.5, 0.0),
        ("tb3_1", -2.0, -0.5, 0.0),
    ]
    with pytest.raises(ValueError):
        parse_robots("a:0,0;a:1,1")


def test_rescue_yaml_matches_config_fields():
    """Every BT parameter in rescue.yaml must exist in RescueConfig (catches typos)."""
    from multi_rescue.bt.config import RescueConfig, flatten

    with open(os.path.join(CONFIG, "rescue.yaml")) as f:
        y = yaml.safe_load(f)
    params = y["/**/rescue_bt"]["ros__parameters"]

    def keys(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from keys(v, prefix + k + ".")
            else:
                yield prefix + k

    known = set(flatten(RescueConfig())) | {"use_sim_time", "print_tree", "global_frame", "base_frame"}
    unknown = [k for k in keys(params) if k not in known]
    assert unknown == []
