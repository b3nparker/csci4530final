#!/usr/bin/env bash
# Two-robot search and confirm (multi_rescue). Extra arguments are passed to
# the launch file, e.g.  ./run_multi.sh gui:=false rviz:=true print_tree:=true
# Results (time to find / confirm, distances) are printed by mission_monitor and
# written to ~/.ros/multi_rescue_results/. Ctrl-C stops everything.
set -e

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v ros2 >/dev/null; then
    if [[ ! -f /opt/ros/humble/setup.bash ]]; then
        echo "ROS 2 Humble is unavailable. Install it or source your ROS environment first." >&2
        exit 1
    fi
    source /opt/ros/humble/setup.bash
fi

OVERLAY="$WS/install/local_setup.bash"
if [[ ! -f "$OVERLAY" && "$(basename "$(dirname "$WS")")" == src ]]; then
    OVERLAY="$WS/../../install/local_setup.bash"
fi
if [[ -f "$OVERLAY" ]]; then
    source "$OVERLAY"
else
    echo "Workspace not built: run 'colcon build' first (see multi_rescue/README.md)." >&2
    exit 1
fi

export TURTLEBOT3_MODEL=waffle
exec ros2 launch multi_rescue multi_rescue.launch.py "$@"
