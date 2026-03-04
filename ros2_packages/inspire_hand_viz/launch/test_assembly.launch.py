#!/usr/bin/env python3
"""Launch file to test the full assembly mesh alignment."""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory('inspire_hand_viz')

    # Test URDF with full assembly
    urdf_file = os.path.join(pkg_share, 'urdf', 'test_assembly.urdf')

    with open(urdf_file, 'r') as f:
        robot_description = f.read()

    rviz_config = os.path.join(pkg_share, 'rviz', 'hand.rviz')

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config]
    )

    return LaunchDescription([
        robot_state_publisher_node,
        rviz_node
    ])
