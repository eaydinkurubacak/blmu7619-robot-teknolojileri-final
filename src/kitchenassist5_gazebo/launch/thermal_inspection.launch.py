"""Launch file for KitchenAssist5 thermal inspection experiments (exp1..exp5).

Starts the single main Gazebo world (worlds/kitchen.world), KitchenAssist5 robot,
ros2_control controllers (sequenced to avoid startup races), dynamic experiment
objects from layout_expX.yaml, thermal_sensor_node, thermal_evaluation, and
thermal_decision_node.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def _launch_setup(context, *args, **kwargs):
    pkg_name = 'kitchenassist5_gazebo'
    pkg_share = get_package_share_directory(pkg_name)

    experiment = LaunchConfiguration('experiment').perform(context).strip()
    headless = LaunchConfiguration('headless').perform(context).strip().lower() == 'true'
    enable_monitor = (
        LaunchConfiguration('enable_monitor').perform(context).strip().lower() == 'true'
    )
    results_dir = os.path.expanduser(
        LaunchConfiguration('results_dir').perform(context).strip()
    )

    layout_file = os.path.join(pkg_share, 'config', f'layout_{experiment}.yaml')
    thermal_world_file = os.path.join(
        pkg_share, 'config', f'thermal_world_{experiment}.yaml'
    )
    sensor_cfg = os.path.join(pkg_share, 'config', 'thermal_sensor.yaml')
    decision_cfg = os.path.join(pkg_share, 'config', 'thermal_decision.yaml')
    eval_cfg = os.path.join(pkg_share, 'config', 'evaluation.yaml')
    controllers_yaml = os.path.join(pkg_share, 'config', 'controllers.yaml')
    gui_config = os.path.join(pkg_share, 'config', 'thermal_monitor_gui.config')
    world_file = os.path.join(pkg_share, 'worlds', 'kitchen.world')
    output_json = os.path.join(results_dir, f'result_{experiment}.json')

    if not os.path.isfile(layout_file):
        raise FileNotFoundError(f"Experiment layout not found: {layout_file}")
    if not os.path.isfile(thermal_world_file):
        raise FileNotFoundError(f"Thermal world config not found: {thermal_world_file}")

    xacro_file = os.path.join(pkg_share, 'urdf', 'kitchenassist5.urdf.xacro')
    robot_description_raw = xacro.process_file(xacro_file).toxml()

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_raw, 'use_sim_time': True}],
    )

    if headless:
        gz_args_str = f'-r -s {world_file}'
    elif enable_monitor:
        gz_args_str = f'-r --gui-config {gui_config} {world_file}'
    else:
        gz_args_str = f'-r {world_file}'

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(
                get_package_share_directory('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py',
            )
        ]),
        launch_arguments={'gz_args': gz_args_str}.items(),
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'kitchen',
            '-topic', 'robot_description',
            '-name', 'kitchenassist5',
            '-z', '0.0',
        ],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/world/kitchen/model/kitchenassist5/link/gripper_link/sensor/kitchen_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/kitchen/model/kitchenassist5/link/gripper_link/sensor/kitchen_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        ],
        output='screen',
        remappings=[
            (
                '/world/kitchen/model/kitchenassist5/link/gripper_link/sensor/kitchen_camera/image',
                '/kitchen_camera/image_raw',
            ),
            (
                '/world/kitchen/model/kitchenassist5/link/gripper_link/sensor/kitchen_camera/camera_info',
                '/kitchen_camera/camera_info',
            ),
        ],
    )

    spawn_jsb = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            '--param-file', controllers_yaml,
            '--controller-manager-timeout', '60',
            '--switch-timeout', '15',
            '--service-call-timeout', '30',
        ],
        output='screen',
    )

    spawn_arm = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'arm_controller',
            '--param-file', controllers_yaml,
            '--controller-manager-timeout', '60',
            '--switch-timeout', '15',
            '--service-call-timeout', '30',
        ],
        output='screen',
    )

    end_effector = Node(
        package=pkg_name,
        executable='end_effector_publisher.py',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    spawn_objects = Node(
        package=pkg_name,
        executable='spawn_experiment_objects.py',
        arguments=['--layout', layout_file, '--world', 'kitchen'],
        output='screen',
    )

    thermal_sensor = Node(
        package=pkg_name,
        executable='thermal_sensor_node.py',
        output='screen',
        parameters=[
            sensor_cfg,
            {
                'layout_file': layout_file,
                'thermal_world_file': thermal_world_file,
            },
        ],
    )

    thermal_evaluation = Node(
        package=pkg_name,
        executable='thermal_evaluation.py',
        output='screen',
        parameters=[
            eval_cfg,
            {
                'layout_file': layout_file,
                'thermal_world_file': thermal_world_file,
                'output_json_path': output_json,
            },
        ],
    )

    thermal_decision = Node(
        package=pkg_name,
        executable='thermal_decision_node.py',
        output='screen',
        parameters=[
            decision_cfg,
            {
                'layout_file': layout_file,
            },
        ],
    )

    # Strict startup sequence to eliminate Gazebo/controller_manager startup races:
    # spawn_robot -> (3s settle for first gz_ros2_control tick) -> spawn_jsb ->
    # spawn_arm -> spawn_objects -> thermal_decision
    jsb_after_robot = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_robot,
            on_exit=lambda event, ctx: [
                TimerAction(period=3.0, actions=[spawn_jsb])
            ] if event.returncode == 0 else [],
        )
    )
    arm_after_jsb = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_jsb,
            on_exit=lambda event, ctx: [spawn_arm] if event.returncode == 0 else [],
        )
    )
    post_arm_actions = [spawn_objects]
    if enable_monitor:
        monitor_bridge = Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='monitor_image_bridge',
            arguments=[
                '/thermal_monitor/panel_image@sensor_msgs/msg/Image]gz.msgs.Image',
            ],
            parameters=[{'lazy': True}],
            output='screen',
        )
        thermal_monitor = Node(
            package=pkg_name,
            executable='thermal_monitor_node.py',
            output='screen',
            parameters=[
                {
                    'layout_file': layout_file,
                    'publish_rate': 3.0,
                    'dominance_threshold': 0.70,
                    'T_cold_th': 24.0,
                    'T_hot_th': 80.0,
                },
            ],
        )
        post_arm_actions.extend([monitor_bridge, thermal_monitor])

    objects_after_arm = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_arm,
            on_exit=lambda event, ctx: post_arm_actions if event.returncode == 0 else [],
        )
    )
    decision_after_objects = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_objects,
            on_exit=lambda event, ctx: [thermal_decision] if event.returncode == 0 else [],
        )
    )

    actions = [
        robot_state_publisher,
        gazebo,
        spawn_robot,
        bridge,
        jsb_after_robot,
        arm_after_jsb,
        objects_after_arm,
        end_effector,
        thermal_sensor,
        thermal_evaluation,
        decision_after_objects,
    ]

    return actions


def generate_launch_description():
    default_results_dir = os.path.expanduser('~/RobotTeknolojileri/final_ws/results')
    return LaunchDescription([
        DeclareLaunchArgument(
            'experiment',
            default_value='exp1',
            description='Experiment identifier (exp1, exp2, exp3, exp4, exp5)',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo server headless (-r -s) when true',
        ),
        DeclareLaunchArgument(
            'enable_monitor',
            default_value='true',
            description='Enable real-time docked Thermal Monitor panel and ROS->GZ image bridge',
        ),
        DeclareLaunchArgument(
            'results_dir',
            default_value=default_results_dir,
            description='Directory where result_<experiment>.json will be saved',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
