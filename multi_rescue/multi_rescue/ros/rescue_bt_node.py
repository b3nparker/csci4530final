"""py_trees_ros entry point: one behaviour tree per robot.

    ros2 run multi_rescue rescue_bt --ros-args -r __ns:=/tb3_0 \
        -p robot_id:=tb3_0 -p teammates:="['tb3_1']" -p use_sim_time:=true

Watch the live tree with ``py-trees-tree-viewer`` (snapshots are published by
py_trees_ros on ``/<ns>/rescue_bt/snapshots``) or turn on
``print_tree:=true`` for a console dump.
"""

from __future__ import annotations

import inspect
import sys

import py_trees
import py_trees_ros
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter

from ..bt.config import RescueConfig, flatten, load
from ..bt.tree import create_tree
from .ros_io import RosRobotIO

NODE_NAME = "rescue_bt"


def read_config(node) -> tuple[RescueConfig, dict]:
    defaults = RescueConfig()
    # dynamic typing: "w_gain: 1" in YAML must not crash a float parameter;
    # config.load() casts every value to the field's type.
    dyn = ParameterDescriptor(dynamic_typing=True)
    for name, value in flatten(defaults).items():
        if not node.has_parameter(name):
            if isinstance(value, list) and value and not isinstance(value[0], str):
                value = [float(v) for v in value]
            node.declare_parameter(name, value, dyn)
    extra = {
        "global_frame": node.declare_parameter("global_frame", "map").value,
        "base_frame": node.declare_parameter("base_frame", "").value,
        "print_tree": node.declare_parameter("print_tree", False).value,
    }

    def get(name, default):
        p = node.get_parameter(name)
        return default if p.type_ == Parameter.Type.NOT_SET else p.value

    return load(get, defaults), extra


def main(args=None):
    rclpy.init(args=args)
    cfg_node = rclpy.create_node(NODE_NAME)
    cfg, extra = read_config(cfg_node)
    if not cfg.robot_id:
        cfg.robot_id = cfg_node.get_namespace().strip("/") or "tb3_0"
    io = RosRobotIO(cfg.robot_id, extra["global_frame"], extra["base_frame"] or None)
    root, _ = create_tree(cfg, io)
    tree = py_trees_ros.trees.BehaviourTree(root=root, unicode_tree_debug=False)

    # py_trees_ros >= 2.2 can reuse our node; older releases create their own.
    params = inspect.signature(tree.setup).parameters
    try:
        if "node" in params:
            tree.setup(node=cfg_node, timeout=15.0)
        else:
            cfg_node.destroy_node()
            kwargs = {"timeout": 15.0}
            if "node_name" in params:
                kwargs["node_name"] = NODE_NAME
            tree.setup(**kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"[rescue_bt] tree setup failed: {e}", file=sys.stderr)
        rclpy.try_shutdown()
        sys.exit(1)

    node = tree.node
    io.attach(node)
    log = node.get_logger()
    log.info(
        f"rescue BT for {cfg.robot_id} (teammates {cfg.teammates}), timeout {cfg.mission_timeout:.0f}s, "
        f"tick {cfg.tick_hz:.0f} Hz"
    )
    if extra["print_tree"]:
        log.info("\n" + py_trees.display.unicode_tree(root=root))

        def dump(t):
            if t.count % int(max(cfg.tick_hz, 1) * 5) == 0:  # every ~5 s
                print(py_trees.display.unicode_tree(root=t.root, show_status=True), flush=True)

        tree.add_post_tick_handler(dump)

    tree.tick_tock(period_ms=1000.0 / max(cfg.tick_hz, 1.0))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            io.cancel_all()
        except Exception:  # noqa: BLE001
            pass
        tree.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
