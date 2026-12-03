"""Two TurtleBot3 Waffles search the house for the victim (ROS 2 Humble + Gazebo Classic).

    ros2 launch multi_rescue multi_rescue.launch.py              # everything, Gazebo GUI on
    ros2 launch multi_rescue multi_rescue.launch.py gui:=false rviz:=true

Started here:
  Gazebo (house + victim, gazebo_ros_state for scoring)
  per robot <r> in namespace /<r>:
    spawn_entity (frames prefixed "<r>/"), robot_state_publisher (frame_prefix),
    slam_toolbox, Nav2 (controller, planner, behaviors, bt_navigator, velocity smoother),
    victim_detector (midterm YOLOX), rescue_bt (py_trees_ros)
  map_merger (map -> <r>/map alignment, /map, /camera_coverage)
  mission_monitor (start, 2 m / 300 s criterion, results JSON)
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    Shutdown,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from multi_rescue.launch_utils import (
    parse_robots,
    render_nav2_params,
    render_robot_sdf,
    slam_params,
    write_temp_text,
    write_temp_yaml,
)

PKG = "multi_rescue"
NAV2_NODES = ["controller_server", "planner_server", "behavior_server", "bt_navigator", "velocity_smoother"]


def _find_urdf(model: str) -> str:
    candidates = []
    for pkg in ("turtlebot3_gazebo", "turtlebot3_description"):
        try:
            candidates.append(os.path.join(get_package_share_directory(pkg), "urdf", f"turtlebot3_{model}.urdf"))
        except Exception:  # noqa: BLE001
            pass
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"turtlebot3_{model}.urdf not found in {candidates}")


def _robot_actions(ctx, name, x, y, yaw, teammates, index, cfg):
    share = get_package_share_directory(PKG)
    tb3_share = get_package_share_directory("turtlebot3_gazebo")
    model = cfg["model"]
    use_sim_time = True

    # --- robot model with prefixed frames
    sdf_src = os.path.join(tb3_share, "models", f"turtlebot3_{model}", "model.sdf")
    with open(sdf_src) as f:
        sdf = render_robot_sdf(f.read(), name, cfg["cam_w"], cfg["cam_h"], cfg["cam_rate"])
    sdf_path = write_temp_text(sdf, f"{name}_", ".sdf")
    with open(_find_urdf(model)) as f:
        urdf = f.read()

    # --- per-robot SLAM / Nav2 parameters
    with open(os.path.join(share, "config", "slam_multi.yaml")) as f:
        slam_tpl = yaml.safe_load(f)
    slam = slam_params(slam_tpl, name, use_sim_time)
    with open(os.path.join(share, "config", "nav2_multi.yaml")) as f:
        nav_tpl = yaml.safe_load(f)
    nav_params = write_temp_yaml(render_nav2_params(nav_tpl, name, use_sim_time), f"nav2_{name}_")
    rescue_yaml = os.path.join(share, "config", "rescue.yaml")

    spawn = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        name=f"spawn_{name}",
        output="screen",
        arguments=[
            "-entity", name, "-file", sdf_path, "-robot_namespace", name,
            "-x", str(x), "-y", str(y), "-z", "0.01", "-Y", str(yaw), "-timeout", "120",
        ],
    )
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace=name,
        output="screen",
        parameters=[{"robot_description": urdf, "use_sim_time": use_sim_time, "frame_prefix": f"{name}/"}],
    )
    slam_node = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace=name,
        output="screen",
        parameters=[slam],
        # belt and braces in case this slam_toolbox build ignores map_name/scan_topic
        remappings=[("/map", f"/{name}/map"), ("/map_metadata", f"/{name}/map_metadata"), ("/scan", f"/{name}/scan")],
    )
    nav = [
        Node(
            package="nav2_controller", executable="controller_server", name="controller_server",
            namespace=name, output="screen",
            parameters=[nav_params], remappings=[("cmd_vel", "cmd_vel_nav")],
        ),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", namespace=name,
             output="screen", parameters=[nav_params]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", namespace=name,
             output="screen", parameters=[nav_params]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", namespace=name,
             output="screen", parameters=[nav_params]),
        Node(
            package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother",
            namespace=name, output="screen", parameters=[nav_params],
            remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")],
        ),
        Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
            namespace=name, output="screen", parameters=[nav_params],
        ),
    ]
    detector = Node(
        package=PKG,
        executable="victim_detector",
        name="victim_detector",
        namespace=name,
        output="screen",
        respawn=True,
        respawn_delay=2.0,
        parameters=[
            rescue_yaml,
            {
                "use_sim_time": use_sim_time,
                "camera_frame": f"{name}/camera_rgb_optical_frame",
                "show": cfg["show_camera"],
            },
        ],
    )
    # respawn: a restarted tree recovers the mission state and victim
    # reports from the latched /mission/status and /victim_* topics
    bt = Node(
        package=PKG,
        executable="rescue_bt",
        name="rescue_bt",
        namespace=name,
        output="screen",
        respawn=True,
        respawn_delay=2.0,
        parameters=[
            rescue_yaml,
            {
                "use_sim_time": use_sim_time,
                "robot_id": name,
                "teammates": teammates,
                "mission_timeout": cfg["timeout"],
                "print_tree": cfg["print_tree"],
            },
        ],
    )
    # stagger start-up a little: Gazebo spawns first, heavy nodes after
    delay = 2.0 * index
    return [
        TimerAction(period=delay, actions=[spawn, rsp]),
        TimerAction(period=delay + 4.0, actions=[slam_node] + nav),
        TimerAction(period=delay + 8.0, actions=[detector, bt]),
    ]


def _launch(ctx, *args, **kwargs):
    get = lambda n: LaunchConfiguration(n).perform(ctx)  # noqa: E731
    robots = parse_robots(get("robots"))
    if len(robots) < 2:
        raise RuntimeError("need at least two robots")
    cfg = {
        "model": get("model"),
        "cam_w": int(get("camera_width")) or None,
        "cam_h": int(get("camera_height")) or None,
        "cam_rate": float(get("camera_rate")) or None,
        "show_camera": get("show_camera").lower() == "true",
        "timeout": float(get("timeout")),
        "print_tree": get("print_tree").lower() == "true",
    }
    share = get_package_share_directory(PKG)
    rescue_yaml = os.path.join(share, "config", "rescue.yaml")
    names = [r[0] for r in robots]
    actions = []
    tb3_models = os.path.join(get_package_share_directory("turtlebot3_gazebo"), "models")
    if "GAZEBO_MODEL_DATABASE_URI" not in os.environ:
        # everything this world needs is installed locally; the online lookup
        # can stall gzserver start-up for a minute or more (notably on WSL)
        actions.append(SetEnvironmentVariable("GAZEBO_MODEL_DATABASE_URI", ""))
    model_path = os.environ.get("GAZEBO_MODEL_PATH", "")
    if tb3_models not in model_path.split(":"):
        actions.append(SetEnvironmentVariable("GAZEBO_MODEL_PATH", ":".join(filter(None, [model_path, tb3_models]))))

    gazebo = get_package_share_directory("gazebo_ros")
    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gazebo, "launch", "gzserver.launch.py")),
            launch_arguments={"world": get("world"), "verbose": "false"}.items(),
        )
    )
    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gazebo, "launch", "gzclient.launch.py")),
            condition=IfCondition(get("gui")),
        )
    )
    for i, (name, x, y, yaw) in enumerate(robots):
        actions += _robot_actions(ctx, name, x, y, yaw, [n for n in names if n != name], i, cfg)

    merger_params = {"use_sim_time": True, "robots": names}
    for name, x, y, yaw in robots:
        merger_params[f"{name}.initial_pose"] = [float(x), float(y), float(yaw)]
    actions.append(
        Node(package=PKG, executable="map_merger", name="map_merger", output="screen",
             parameters=[rescue_yaml, merger_params])
    )
    actions.append(
        Node(
            package=PKG, executable="mission_monitor", name="mission_monitor", output="screen",
            on_exit=Shutdown(reason="mission finished"),
            parameters=[
                rescue_yaml,
                {
                    "use_sim_time": True,
                    "robots": names,
                    "victim_x": float(get("victim_x")),
                    "victim_y": float(get("victim_y")),
                    "timeout": cfg["timeout"],
                    "exit_after": 5.0 if get("exit_on_finish").lower() in ("true", "1") else -1.0,
                },
            ],
        )
    )
    actions.append(
        Node(
            package="rviz2", executable="rviz2", name="rviz2", output="screen",
            arguments=["-d", os.path.join(share, "rviz", "multi_rescue.rviz")],
            parameters=[{"use_sim_time": True}],
            condition=IfCondition(get("rviz")),
        )
    )
    return actions


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription(
        [
            SetEnvironmentVariable("TURTLEBOT3_MODEL", "waffle"),
            SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"),
            DeclareLaunchArgument("world", default_value=os.path.join(share, "worlds", "turtlebot3_house_with_human.world")),
            DeclareLaunchArgument(
                "robots",
                default_value="tb3_0:-2.5,3.5,0.0;tb3_1:-2.0,1.0,0.0",
                description="name:x,y,yaw;name:x,y,yaw (spawn poses in the world frame)",
            ),
            DeclareLaunchArgument("model", default_value="waffle"),
            DeclareLaunchArgument("gui", default_value="true", description="Gazebo client window"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("show_camera", default_value="false", description="OpenCV windows with detections"),
            DeclareLaunchArgument("print_tree", default_value="false", description="print BT status every ~5 s"),
            DeclareLaunchArgument("timeout", default_value="300.0"),
            DeclareLaunchArgument("exit_on_finish", default_value="true", description="stop everything 5 s after the result"),
            DeclareLaunchArgument("victim_x", default_value="6.1", description="ground truth, scoring only"),
            DeclareLaunchArgument("victim_y", default_value="-4.4", description="ground truth, scoring only"),
            DeclareLaunchArgument("camera_width", default_value="960", description="0 = keep the model's 1920"),
            DeclareLaunchArgument("camera_height", default_value="540", description="0 = keep the model's 1080"),
            DeclareLaunchArgument("camera_rate", default_value="10.0", description="Hz, 0 = keep the model's 30"),
            OpaqueFunction(function=_launch),
        ]
    )
