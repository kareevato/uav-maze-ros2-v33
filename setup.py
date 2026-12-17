from glob import glob

from setuptools import find_packages, setup

package_name = "uav_maze_nav"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Kareieva Tetiana",
    maintainer_email="student@lpnu.ua",
    description="Autonomous UAV navigation in Gazebo maze (course project, variant 33)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "planner_node = uav_maze_nav.planner_node:main",
            "mission_node = uav_maze_nav.mission_node:main",
            "safety_monitor_node = uav_maze_nav.safety_monitor_node:main",
            "logger_node = uav_maze_nav.logger_node:main",
            "axis_test = uav_maze_nav.axis_test:main",
            "obstacle_spawner = uav_maze_nav.obstacle_spawner:main",
        ],
    },
)
