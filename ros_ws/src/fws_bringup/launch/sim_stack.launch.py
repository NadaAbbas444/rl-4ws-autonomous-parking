"""Full robot-side stack for the Isaac Sim scene.

    ros2 launch fws_bringup sim_stack.launch.py                         # drive manually via /cmd_4ws
    ros2 launch fws_bringup sim_stack.launch.py policy:=true run_dir:=/workspace/rl/runs/sac_4ws_s0

Starts robot_state_publisher, the 4WS controller, ORB-SLAM3 VIO + EKF and,
optionally, the trained parking policy and RViz.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = lambda pkg: FindPackageShare(pkg)  # noqa: E731
    sim = {"use_sim_time": True}
    robot_params = PathJoinSubstitution([share("fws_description"), "config", "robot_params.yaml"])

    return LaunchDescription([
        DeclareLaunchArgument("policy", default_value="false"),
        DeclareLaunchArgument("run_dir", default_value="/workspace/rl/runs/sac_4ws_s0"),
        DeclareLaunchArgument("layout_file", default_value="/workspace/runtime/layout.json"),
        DeclareLaunchArgument("rviz", default_value="false"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            PathJoinSubstitution([share("fws_description"), "launch", "description.launch.py"]))),
        Node(package="fws_control", executable="fws_controller", output="screen",
             parameters=[sim, {"robot_params": robot_params}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            PathJoinSubstitution([share("fws_localization"), "launch", "localization.launch.py"]))),
        Node(package="fws_policy", executable="fws_policy", output="screen",
             condition=IfCondition(LaunchConfiguration("policy")),
             parameters=[sim, {"run_dir": LaunchConfiguration("run_dir"),
                               "layout_file": LaunchConfiguration("layout_file")}]),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", PathJoinSubstitution([share("fws_bringup"), "rviz", "parking.rviz"])],
             parameters=[sim]),
    ])
