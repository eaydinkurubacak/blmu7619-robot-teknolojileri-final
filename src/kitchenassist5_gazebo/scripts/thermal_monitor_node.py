#!/usr/bin/env python3
"""Read-only real-time visual monitor panel ROS 2 node for KitchenAssist5.

Subscribes exclusively to existing runtime topics:
  - /thermal_sensor/temperature (ThermalMeasurement)
  - /thermal_decision/state (std_msgs/String)
  - /thermal_decision/alert (std_msgs/String)
  - /thermal_decision/classification_result (std_msgs/String, JSON)
  - /end_effector_position (geometry_msgs/PointStamped)
  - /joint_states (sensor_msgs/JointState)

Reads only the neutral layout_file (experiment name & inspection order).
Never accesses ground-truth thermal world YAML files or evaluation configs.

Publishes a 560x800 rgb8 dashboard image at ~5 Hz on /thermal_monitor/panel_image.
"""

from collections import deque
import json
import math
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from kitchenassist5_interfaces.msg import ThermalMeasurement
from kitchenassist5_gazebo.ik_solver import JOINT_NAMES
from kitchenassist5_gazebo.monitor_renderer import (
    HistorySample,
    MonitorSnapshot,
    ObjectResultRow,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    render_monitor_panel,
)
from kitchenassist5_gazebo.scene_provider import load_layout


class ThermalMonitorNode(Node):
    """Publishes real-time visual thermal inspection dashboard frames."""

    def __init__(self):
        super().__init__('thermal_monitor_node')

        self.declare_parameter('layout_file', '')
        self.declare_parameter('publish_rate', 5.0)
        self.declare_parameter('history_length', 100)
        self.declare_parameter('dominance_threshold', 0.70)
        self.declare_parameter('T_cold_th', 24.0)
        self.declare_parameter('T_hot_th', 80.0)

        layout_file = str(self.get_parameter('layout_file').value)
        self._publish_rate = max(0.5, float(self.get_parameter('publish_rate').value))
        history_len = max(10, int(self.get_parameter('history_length').value))
        self._dom_th = float(self.get_parameter('dominance_threshold').value)
        self._t_cold_th = float(self.get_parameter('T_cold_th').value)
        self._t_hot_th = float(self.get_parameter('T_hot_th').value)

        self._experiment_name = 'live'
        self._inspection_order: List[str] = []
        if layout_file:
            _, order, meta = load_layout(layout_file)
            self._experiment_name = str(meta.get('experiment_name', 'live'))
            self._inspection_order = list(order)

        # Runtime telemetry state
        self._sim_time_sec: float = 0.0
        self._sample_seq: int = 0
        self._fsm_state: str = 'IDLE'
        self._last_alert: str = 'Waiting for mission start...'

        self._has_sensor_data: bool = False
        self._temp_c: float = float('nan')
        self._variance_c2: float = -1.0
        self._valid: bool = False
        self._target_id: str = ''
        self._dominance: float = 0.0
        self._valid_count: int = 0
        self._mixed_count: int = 0
        self._invalid_count: int = 0

        self._history: deque = deque(maxlen=history_len)
        self._results: Dict[str, ObjectResultRow] = {
            oid: ObjectResultRow(target_id=oid) for oid in self._inspection_order
        }
        self._ee_xyz: Optional[Tuple[float, float, float]] = None
        self._joint_deg: Optional[List[float]] = None

        # QoS profiles matching publishers
        stream_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.create_subscription(
            ThermalMeasurement, '/thermal_sensor/temperature', self._on_sensor, stream_qos
        )
        self.create_subscription(
            String, '/thermal_decision/state', self._on_state, latched_qos
        )
        self.create_subscription(
            String, '/thermal_decision/alert', self._on_alert, stream_qos
        )
        self.create_subscription(
            String, '/thermal_decision/classification_result', self._on_result, latched_qos
        )
        self.create_subscription(
            PointStamped, '/end_effector_position', self._on_ee, stream_qos
        )
        self.create_subscription(
            JointState, '/joint_states', self._on_joints, stream_qos
        )

        self._pub_image = self.create_publisher(
            Image, '/thermal_monitor/panel_image', image_qos
        )

        # Use wall/steady clock so GUI panel refreshes smoothly even before /clock starts
        # or if Gazebo simulation is paused/running below real-time factor.
        self._wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._timer = self.create_timer(
            1.0 / self._publish_rate,
            self._on_render_timer,
            clock=self._wall_clock,
        )

        self.get_logger().info(
            f"ThermalMonitorNode started for '{self._experiment_name}' "
            f"({PANEL_WIDTH}x{PANEL_HEIGHT} rgb8 @ {self._publish_rate:.1f} Hz -> "
            f"/thermal_monitor/panel_image)"
        )

    def _update_sim_time(self, sec: int, nanosec: int) -> None:
        t = float(sec) + float(nanosec) * 1e-9
        if t > 0.0:
            self._sim_time_sec = t
        else:
            now_s = self.get_clock().now().nanoseconds * 1e-9
            if now_s > 0.0:
                self._sim_time_sec = now_s

    def _on_sensor(self, msg: ThermalMeasurement) -> None:
        self._update_sim_time(msg.header.stamp.sec, msg.header.stamp.nanosec)
        self._has_sensor_data = True
        self._sample_seq += 1
        self._temp_c = float(msg.temperature)
        self._variance_c2 = float(msg.variance)
        self._valid = bool(msg.valid)
        self._target_id = str(msg.target_id)
        self._dominance = float(msg.dominance)

        if self._target_id == 'mixed':
            status = 'MIXED'
            self._mixed_count += 1
        elif self._valid and math.isfinite(self._temp_c) and self._target_id:
            status = 'VALID'
            self._valid_count += 1
        else:
            status = 'INVALID'
            self._invalid_count += 1

        self._history.append(
            HistorySample(
                sim_time=self._sim_time_sec,
                temp_c=self._temp_c,
                status=status,
                dominance=self._dominance,
            )
        )

    def _on_state(self, msg: String) -> None:
        self._fsm_state = str(msg.data).strip() or 'IDLE'

    def _on_alert(self, msg: String) -> None:
        text = str(msg.data).strip()
        if text:
            self._last_alert = text

    def _on_result(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        oid = str(data.get('target_id', '')).strip()
        if not oid:
            return
        source = str(data.get('source', 'planned'))
        existing = self._results.get(oid)
        # Prefer planned classification over earlier opportunistic entry
        if existing is not None and existing.source == 'planned' and source == 'opportunistic':
            return
        self._results[oid] = ObjectResultRow(
            target_id=oid,
            predicted_class=str(data.get('predicted_class', 'UNKNOWN')),
            measured_temp_c=(
                float(data['measured_temp_c'])
                if data.get('measured_temp_c') is not None
                else None
            ),
            dominance=(
                float(data['dominance'])
                if data.get('dominance') is not None
                else None
            ),
            sample_std_c=(
                float(data['sample_std_c'])
                if data.get('sample_std_c') is not None
                else None
            ),
            source=source,
        )
        if oid not in self._inspection_order:
            self._inspection_order.append(oid)

    def _on_ee(self, msg: PointStamped) -> None:
        self._ee_xyz = (
            float(msg.point.x),
            float(msg.point.y),
            float(msg.point.z),
        )

    def _on_joints(self, msg: JointState) -> None:
        if not msg.name or not msg.position:
            return
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(jn in name_to_pos for jn in JOINT_NAMES):
            self._joint_deg = [math.degrees(float(name_to_pos[jn])) for jn in JOINT_NAMES]

    def _on_render_timer(self) -> None:
        snap = MonitorSnapshot(
            experiment_name=self._experiment_name,
            sim_time_sec=self._sim_time_sec,
            sample_seq=self._sample_seq,
            fsm_state=self._fsm_state,
            last_alert=self._last_alert,
            has_sensor_data=self._has_sensor_data,
            temp_c=self._temp_c,
            variance_c2=self._variance_c2,
            valid=self._valid,
            target_id=self._target_id,
            dominance=self._dominance,
            valid_count=self._valid_count,
            mixed_count=self._mixed_count,
            invalid_count=self._invalid_count,
            dominance_threshold=self._dom_th,
            t_cold_th=self._t_cold_th,
            t_hot_th=self._t_hot_th,
            history=list(self._history),
            inspection_order=list(self._inspection_order),
            results=dict(self._results),
            ee_xyz=self._ee_xyz,
            joint_deg=self._joint_deg,
        )
        rgb = render_monitor_panel(snap)

        out = Image()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'thermal_monitor_panel'
        out.height = PANEL_HEIGHT
        out.width = PANEL_WIDTH
        out.encoding = 'rgb8'
        out.is_bigendian = 0
        out.step = PANEL_WIDTH * 3
        out.data = rgb.tobytes()
        self._pub_image.publish(out)


def main():
    rclpy.init()
    node = ThermalMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
