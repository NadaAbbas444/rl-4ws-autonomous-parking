"""ORB-SLAM3 stereo-inertial VIO + robot_localization EKF."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = PathJoinSubstitution([FindPackageShare("fws_localization"), "config"])
    sim = {"use_sim_time": LaunchConfiguration("use_sim_time")}
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("orb_settings", default_value=PathJoinSubstitution([cfg, "orbslam3_d455_sim.yaml"])),
        DeclareLaunchArgument("orb_viewer", default_value="false"),
        Node(
            package="fws_vio",
            executable="orbslam3_stereo_inertial_node",
            name="orbslam3_vio",
            output="screen",
            parameters=[sim, {"settings": LaunchConfiguration("orb_settings"),
                              "viewer": LaunchConfiguration("orb_viewer")}],
        ),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[PathJoinSubstitution([cfg, "ekf.yaml"]), sim],
        ),
    ])
