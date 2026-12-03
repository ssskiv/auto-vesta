"""Webots Vesta: VLP-16, one forward camera, GPS and IMU. No stereo chain."""
import os
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share('webots_ros2_suv'), 'launch', 'robot.launch.py')),
        launch_arguments={'gui': LaunchConfiguration('gui'), 'mode': LaunchConfiguration('mode'),
                          'world': LaunchConfiguration('world')}.items(),
        condition=IfCondition(LaunchConfiguration('start_sim')))
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='robocross.wbt'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('mode', default_value='realtime'),
        DeclareLaunchArgument('start_sim', default_value='true'),
        DeclareLaunchArgument('driver_odom_tf', default_value='1'),
        DeclareLaunchArgument('standin_tl', default_value='0'),
        SetEnvironmentVariable('VESTA_STANDIN_TL', LaunchConfiguration('standin_tl')),
        SetEnvironmentVariable('VESTA_PUBLISH_ODOM_TF', LaunchConfiguration('driver_odom_tf')),
        sim,
    ])
