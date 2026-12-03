"""Small helpers shared by the ROS nodes."""

from __future__ import annotations

import array
import math

import numpy as np
from geometry_msgs.msg import Quaternion
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from ..core.grid import GridMap, Pose2D

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)
LATCHED_HISTORY = QoSProfile(
    depth=20,
    history=HistoryPolicy.KEEP_LAST,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)
RELIABLE = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quaternion_from_yaw(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def pose_from_transform(tf) -> Pose2D:
    t = tf.transform.translation
    return Pose2D(t.x, t.y, yaw_from_quaternion(tf.transform.rotation))


def grid_from_msg(msg: OccupancyGrid) -> GridMap:
    info = msg.info
    try:
        data = np.frombuffer(msg.data, dtype=np.int8)
    except TypeError:
        data = np.asarray(msg.data, dtype=np.int8)
    data = data.reshape(info.height, info.width).copy()
    yaw = yaw_from_quaternion(info.origin.orientation)
    if abs(yaw) > 1e-3:
        raise ValueError("rotated OccupancyGrid origins are not supported")
    return GridMap(
        data,
        float(info.resolution),
        float(info.origin.position.x),
        float(info.origin.position.y),
        msg.header.frame_id,
        stamp_to_sec(msg.header.stamp),
    )


def grid_to_msg(grid: GridMap, stamp_msg, frame_id: str) -> OccupancyGrid:
    msg = OccupancyGrid()
    msg.header.stamp = stamp_msg
    msg.header.frame_id = frame_id
    msg.info.map_load_time = stamp_msg
    msg.info.resolution = float(grid.resolution)
    msg.info.width = grid.width
    msg.info.height = grid.height
    msg.info.origin.position.x = float(grid.origin_x)
    msg.info.origin.position.y = float(grid.origin_y)
    msg.info.origin.orientation.w = 1.0
    msg.data = array.array("b", np.ascontiguousarray(grid.data, dtype=np.int8).tobytes())
    return msg
