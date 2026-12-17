from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    maze = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("ardupilot_gz_bringup"), "launch", "iris_maze.launch.py"])),
        launch_arguments={"lidar_dim": "2"}.items())
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("ardupilot_cartographer"), "launch", "cartographer.launch.py"])))
    return LaunchDescription([
        DeclareLaunchArgument("slam_delay", default_value="20.0"),
        maze,
        TimerAction(period=LaunchConfiguration("slam_delay"), actions=[slam]),
    ])
