from glob import glob

from setuptools import find_packages, setup

package_name = "multi_rescue"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/worlds", glob("worlds/*.world")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ethan",
    maintainer_email="ewm58972@uga.edu",
    description="Two TurtleBot3s explore a house with behaviour trees, find a victim and confirm it together.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rescue_bt = multi_rescue.ros.rescue_bt_node:main",
            "map_merger = multi_rescue.ros.map_merger_node:main",
            "mission_monitor = multi_rescue.ros.mission_monitor_node:main",
            "victim_detector = multi_rescue.ros.victim_detector:main",
            "offline_sim = multi_rescue.sim.kinematic_sim:main",
        ],
    },
)
