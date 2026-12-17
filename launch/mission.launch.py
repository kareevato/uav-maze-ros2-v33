import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

OVERRIDABLE = {
    "max_speed": (("mission_node",), "max_speed", float),
    "safe_margin": (("planner_node", "logger_node"), "safe_margin", float),
    "goal_tolerance": (("mission_node",), "goal_tolerance", float),
    "smoothing": (("planner_node",), "smoothing", str),
    "algorithm": (("planner_node",), "algorithm", str),
    "takeoff_altitude": (("mission_node",), "takeoff_altitude", float),
}


def build_nodes(context, *args, **kwargs):
    config = LaunchConfiguration("config").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    run_name = LaunchConfiguration("run_name").perform(context)
    studied = LaunchConfiguration("studied_parameter").perform(context)

    overrides = {n: {"use_sim_time": use_sim_time} for n in
                 ("planner_node", "mission_node", "safety_monitor_node", "logger_node")}
    studied_value = None
    for arg, (nodes, param, cast) in OVERRIDABLE.items():
        value = LaunchConfiguration(arg).perform(context)
        if value == "":
            continue
        for n in nodes:
            overrides[n][param] = cast(value)
        if arg == studied:
            studied_value = cast(value)
    if studied_value is None:
        studied_value = {"max_speed": 0.7, "safe_margin": 0.6, "goal_tolerance": 0.2}.get(studied, 0.0)
    overrides["logger_node"].update({"run_name": run_name, "studied_parameter": studied,
                                     "studied_value": float(studied_value)})

    def node(name):
        respawn = name in ("planner_node", "safety_monitor_node")
        return Node(package="uav_maze_nav", executable=name, name=name, output="screen",
                    parameters=[config, overrides[name]], respawn=respawn, respawn_delay=1.0)

    return [node("safety_monitor_node"), node("planner_node"), node("logger_node"),
            node("mission_node")]


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory("uav_maze_nav"), "config",
                                  "variant33.yaml")
    args = [
        DeclareLaunchArgument("config", default_value=default_config),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("run_name", default_value="run"),
        DeclareLaunchArgument("studied_parameter", default_value="max_speed"),
    ] + [DeclareLaunchArgument(a, default_value="", description=f"override {a}")
         for a in OVERRIDABLE]
    return LaunchDescription(args + [OpaqueFunction(function=build_nodes)])
