#!/usr/bin/env python3
"""Virtual MLX90614ACC IR thermal sensor ROS 2 node for KitchenAssist5.

Combines scene geometry/thermal loading, 3D FOV ray-casting with S(theta)
angular sensitivity, reflection-corrected Stefan-Boltzmann radiometry, and
thermopile voltage/noise transduction in a single ROS 2 node, publishing
atomic ThermalMeasurement messages on /thermal_sensor/temperature.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from tf2_ros import Buffer, TransformException, TransformListener

from kitchenassist5_interfaces.msg import ThermalMeasurement
from kitchenassist5_gazebo.fov_radiometry import FovRadiometryModel
from kitchenassist5_gazebo.scene_provider import SceneProvider
from kitchenassist5_gazebo.thermopile_model import ThermopileModel


def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


class ThermalSensorNode(Node):
    """Publishes virtual MLX90614ACC ThermalMeasurement at measurement_rate Hz."""

    def __init__(self):
        super().__init__('thermal_sensor_node')

        # Declare parameters (overridden via config/thermal_sensor.yaml & launch)
        self.declare_parameter('sensor_model', 'MLX90614')
        self.declare_parameter('reference_variant', 'ACC')
        self.declare_parameter('fov_50_deg', 35.0)
        self.declare_parameter('fov_cutoff_deg', 30.0)
        self.declare_parameter('num_rays', 512)
        self.declare_parameter('d_max', 0.15)
        self.declare_parameter('dominance_threshold', 0.70)
        self.declare_parameter('die_temperature', 25.0)
        self.declare_parameter('emissivity_setting', 1.0)
        self.declare_parameter('sensitivity_A', 1.0e-14)
        self.declare_parameter('voltage_noise_stddev', 2.70e-7)
        self.declare_parameter('measurement_rate', 10.0)
        self.declare_parameter('temp_min_c', -70.0)
        self.declare_parameter('temp_max_c', 380.0)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('sensor_frame', 'thermal_sensor_link')
        self.declare_parameter('layout_file', '')
        self.declare_parameter('thermal_world_file', '')
        self.declare_parameter('random_seed', -1)

        sensor_model = str(self.get_parameter('sensor_model').value)
        ref_variant = str(self.get_parameter('reference_variant').value)
        self._base_frame = str(self.get_parameter('base_frame').value)
        self._sensor_frame = str(self.get_parameter('sensor_frame').value)
        layout_file = str(self.get_parameter('layout_file').value)
        world_file = str(self.get_parameter('thermal_world_file').value)
        rate_hz = float(self.get_parameter('measurement_rate').value)
        seed = int(self.get_parameter('random_seed').value)

        if not layout_file or not world_file:
            raise RuntimeError(
                "Parameters 'layout_file' and 'thermal_world_file' must be set."
            )
        if rate_hz <= 0.0:
            raise ValueError(f"measurement_rate must be positive, got {rate_hz}")

        # 1. Scene provider (geometry + ground-truth thermal properties)
        self._scene_provider = SceneProvider.from_files(layout_file, world_file)

        # 2. 3D FOV ray-casting & reflection-corrected radiometry model
        self._fov_model = FovRadiometryModel(
            fov_50_deg=float(self.get_parameter('fov_50_deg').value),
            fov_cutoff_deg=float(self.get_parameter('fov_cutoff_deg').value),
            num_rays=int(self.get_parameter('num_rays').value),
            d_max=float(self.get_parameter('d_max').value),
            dominance_threshold=float(self.get_parameter('dominance_threshold').value),
        )

        # 3. Thermopile transduction & FIR-512 noise model
        rng = np.random.default_rng(seed) if seed >= 0 else np.random.default_rng()
        self._thermopile = ThermopileModel(
            die_temperature_c=float(self.get_parameter('die_temperature').value),
            emissivity_setting=float(self.get_parameter('emissivity_setting').value),
            sensitivity_a=float(self.get_parameter('sensitivity_A').value),
            voltage_noise_stddev=float(self.get_parameter('voltage_noise_stddev').value),
            temp_min_c=float(self.get_parameter('temp_min_c').value),
            temp_max_c=float(self.get_parameter('temp_max_c').value),
            rng=rng,
        )

        # TF2 listener for base_link -> thermal_sensor_link
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_warned = False

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self._pub = self.create_publisher(
            ThermalMeasurement, '/thermal_sensor/temperature', qos
        )
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)

        self.get_logger().info(
            f"ThermalSensorNode started ({sensor_model}{ref_variant}, "
            f"{rate_hz:.1f} Hz, {len(self._scene_provider.scene.objects)} objects, "
            f"frame={self._base_frame}->{self._sensor_frame})"
        )

    def _on_timer(self) -> None:
        try:
            tf_msg = self._tf_buffer.lookup_transform(
                self._base_frame, self._sensor_frame, rclpy.time.Time()
            )
            if self._tf_warned:
                self.get_logger().info(
                    f"TF transform {self._base_frame} -> {self._sensor_frame} available."
                )
                self._tf_warned = False
        except TransformException as exc:
            if not self._tf_warned:
                self.get_logger().warning(
                    f"Waiting for TF {self._base_frame} -> {self._sensor_frame}: {exc}"
                )
                self._tf_warned = True
            return

        t = tf_msg.transform.translation
        q = tf_msg.transform.rotation
        sensor_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        sensor_rot = _quat_to_rot_matrix(q.x, q.y, q.z, q.w)

        fov_res = self._fov_model.evaluate(
            sensor_pos, sensor_rot, self._scene_provider.scene
        )
        meas = self._thermopile.measure(
            irradiance_w_m2=fov_res.irradiance_w_m2,
            fov_valid=fov_res.fov_valid,
            target_id=fov_res.target_id,
            dominance=fov_res.dominance,
            add_noise=True,
        )

        msg = ThermalMeasurement()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._sensor_frame
        msg.temperature = meas.temperature_c
        msg.variance = meas.variance
        msg.valid = meas.valid
        msg.target_id = meas.target_id
        msg.dominance = meas.dominance
        self._pub.publish(msg)


def main():
    rclpy.init()
    node = ThermalSensorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
