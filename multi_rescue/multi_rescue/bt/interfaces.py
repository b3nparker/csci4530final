"""The boundary between the behaviour tree and the outside world.

Behaviours never touch rclpy directly; they call a :class:`RobotIO`. The ROS
implementation (``multi_rescue.ros.ros_io``) wraps topics, TF and Nav2
actions; the offline simulator (``multi_rescue.sim``) implements the same
interface so the identical tree can be tested without Gazebo.
"""

from __future__ import annotations

import math

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from ..core.grid import GridMap, Pose2D


class GoalStatus(Enum):
    PENDING = "pending"      # sent, not yet accepted
    ACTIVE = "active"
    SUCCEEDED = "succeeded"
    FAILED = "failed"        # rejected or aborted
    CANCELED = "canceled"
    UNKNOWN = "unknown"

    @property
    def done(self) -> bool:
        return self in (GoalStatus.SUCCEEDED, GoalStatus.FAILED, GoalStatus.CANCELED, GoalStatus.UNKNOWN)


class MissionState(str, Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    TIMED_OUT = "TIMED_OUT"
    ABORTED = "ABORTED"


@dataclass
class Detection:
    x: float
    y: float
    range: float
    score: float
    stamp: float
    cam_x: float | None = None     # camera position when detected (map frame)
    cam_y: float | None = None
    sigma_r: float | None = None   # 1-sigma range error (m), from core.victim_geometry
    sigma_b: float | None = None   # 1-sigma bearing error (rad)


@dataclass
class TeamState:
    robot_id: str
    stamp: float
    pose: Pose2D
    mode: str = "INIT"
    ready: bool = False
    goal: tuple[float, float] | None = None
    victim_known: bool = False
    victim: tuple[float, float] | None = None
    at_victim: bool = False
    confirmed: bool = False


@dataclass
class VictimReport:
    reporter: str
    stamp: float
    x: float
    y: float
    range: float
    request_assistance: bool = True
    cov: tuple | None = None       # (xx, xy, yy) m^2 of the reported location


@dataclass
class MissionStatus:
    state: MissionState
    start_time: float = 0.0
    elapsed: float = 0.0


@dataclass
class DebugInfo:
    candidates: list = field(default_factory=list)  # core.frontiers.Candidate
    target: object | None = None
    slot: object | None = None
    victim: tuple[float, float] | None = None


class RobotIO(ABC):
    robot_id: str

    # ------------------------------------------------------------ sensing
    @abstractmethod
    def now(self) -> float: ...

    @abstractmethod
    def get_map(self) -> GridMap | None: ...

    @abstractmethod
    def get_coverage(self) -> GridMap | None: ...

    @abstractmethod
    def get_pose(self) -> Pose2D | None: ...

    @abstractmethod
    def pop_detections(self) -> list[Detection]: ...

    @abstractmethod
    def get_team(self) -> dict[str, TeamState]: ...

    @abstractmethod
    def pop_victim_reports(self) -> list[VictimReport]: ...

    @abstractmethod
    def get_mission(self) -> MissionStatus | None: ...

    # ------------------------------------------------------------ acting
    @abstractmethod
    def nav_ready(self) -> bool: ...

    @abstractmethod
    def send_nav_goal(self, x: float, y: float, yaw: float) -> int: ...

    @abstractmethod
    def send_spin(self, angle: float) -> int: ...

    def send_velocity(self, v: float, w: float) -> None:
        """Raw velocity command that bypasses Nav2 and its costmaps (escape
        moves when the robot sits inside an inflated obstacle and every Nav2
        action refuses to start). Send (0, 0) to stop."""
        return None

    def send_backup(self, distance: float, speed: float = 0.1) -> int:
        """Reverse ``distance`` metres (Nav2 ``backup``). Default: a half turn."""
        return self.send_spin(math.pi)

    @abstractmethod
    def goal_status(self, goal_id: int) -> GoalStatus: ...

    @abstractmethod
    def cancel_goal(self, goal_id: int) -> None:
        """Cancel ``goal_id`` unless a newer navigation goal superseded it."""

    @abstractmethod
    def cancel_all(self) -> None: ...

    # ------------------------------------------------------------ comms
    @abstractmethod
    def publish_state(self, state: TeamState) -> None: ...

    @abstractmethod
    def publish_victim(self, report: VictimReport) -> None: ...

    def publish_debug(self, info: DebugInfo) -> None:  # optional
        return None

    def log(self, msg: str, level: str = "info") -> None:  # optional
        print(f"[{self.robot_id}] {level.upper()}: {msg}")
