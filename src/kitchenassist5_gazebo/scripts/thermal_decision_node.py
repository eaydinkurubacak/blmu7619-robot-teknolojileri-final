#!/usr/bin/env python3
"""Thermal decision & 6-state FSM ROS 2 node for KitchenAssist5.

Subscribes exclusively to /thermal_sensor/temperature (ThermalMeasurement)
and reads only geometric/plan info from layout_file (never accesses ground-truth
object temperatures or thermal_world YAML files).

State machine:
    IDLE -> APPROACH -> MEASURE -> CLASSIFY -> REACT -> NEXT_OR_DONE (-> DONE)
"""

from collections import deque
from dataclasses import dataclass
import json
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from kitchenassist5_interfaces.msg import ThermalMeasurement
from kitchenassist5_gazebo.ik_solver import IKSolver, JOINT_NAMES, Q_START
from kitchenassist5_gazebo.scene_provider import GeometryObject, load_layout

# URDF joint velocity limits (rad/s) for velocity-safe trajectory timing
JOINT_VEL_LIMITS = [2.0, 2.0, 2.5, 3.0, 3.5]


@dataclass(frozen=True)
class StableReading:
    """Validated, noise-filtered thermal reading ready for classification."""
    target_id: str
    thermal_class: str
    filtered_temp_c: float
    sample_std_c: float
    mean_dominance: float
    sample_count: int


class ThermalDecisionFilter:
    """Noise-resistant measurement filter with debounce, window std, and hysteresis."""

    def __init__(
        self,
        t_cold_th: float = 24.0,
        t_hot_th: float = 80.0,
        hysteresis: float = 2.0,
        stable_window_n: int = 10,
        std_max: float = 1.0,
        valid_debounce: int = 2,
    ):
        self.t_cold_th = float(t_cold_th)
        self.t_hot_th = float(t_hot_th)
        self.hysteresis = float(hysteresis)
        self.stable_window_n = max(1, int(stable_window_n))
        self.std_max = float(std_max)
        self.valid_debounce = max(1, int(valid_debounce))

        self._temps: deque = deque(maxlen=self.stable_window_n)
        self._doms: deque = deque(maxlen=self.stable_window_n)
        self._active_target_id: str = ''
        self._consec_valid: int = 0
        self._consec_invalid: int = 0
        self._last_class: Optional[str] = None

    @property
    def active_target_id(self) -> str:
        return self._active_target_id

    @property
    def buffer_size(self) -> int:
        return len(self._temps)

    @property
    def last_class(self) -> Optional[str]:
        return self._last_class

    def reset_buffer(self) -> None:
        """Clear measurement window & debounce counters (preserves hysteresis state)."""
        self._temps.clear()
        self._doms.clear()
        self._active_target_id = ''
        self._consec_valid = 0
        self._consec_invalid = 0

    def classify(self, temp_c: float) -> str:
        """Classify filtered temperature into COLD / WARM / HOT with hysteresis."""
        h = self.hysteresis
        prev = self._last_class

        if prev == 'COLD':
            if temp_c >= self.t_hot_th + h:
                cls = 'HOT'
            elif temp_c >= self.t_cold_th + h:
                cls = 'WARM'
            else:
                cls = 'COLD'
        elif prev == 'HOT':
            if temp_c <= self.t_cold_th - h:
                cls = 'COLD'
            elif temp_c <= self.t_hot_th - h:
                cls = 'WARM'
            else:
                cls = 'HOT'
        elif prev == 'WARM':
            if temp_c <= self.t_cold_th - h:
                cls = 'COLD'
            elif temp_c >= self.t_hot_th + h:
                cls = 'HOT'
            else:
                cls = 'WARM'
        else:
            if temp_c < self.t_cold_th:
                cls = 'COLD'
            elif temp_c > self.t_hot_th:
                cls = 'HOT'
            else:
                cls = 'WARM'

        self._last_class = cls
        return cls

    def push(
        self,
        valid: bool,
        temperature: float,
        target_id: str,
        dominance: float,
    ) -> Optional[StableReading]:
        """Process one ThermalMeasurement; return StableReading when window is stable."""
        is_usable = (
            bool(valid)
            and math.isfinite(temperature)
            and bool(target_id)
            and target_id != 'mixed'
        )

        if not is_usable:
            self._consec_valid = 0
            self._consec_invalid += 1
            if self._consec_invalid >= self.valid_debounce:
                self._temps.clear()
                self._doms.clear()
                self._active_target_id = ''
            return None

        self._consec_invalid = 0
        self._consec_valid += 1
        if self._consec_valid < self.valid_debounce:
            return None

        # Reset history immediately when dominant target changes
        if target_id != self._active_target_id:
            self._temps.clear()
            self._doms.clear()
            self._active_target_id = target_id

        self._temps.append(float(temperature))
        self._doms.append(float(dominance))

        if len(self._temps) < self.stable_window_n:
            return None

        arr = np.asarray(self._temps, dtype=np.float64)
        sample_std = float(np.std(arr))
        if sample_std > self.std_max:
            return None

        filtered_temp = float(np.median(arr))
        mean_dom = float(np.mean(self._doms))
        cls = self.classify(filtered_temp)
        return StableReading(
            target_id=target_id,
            thermal_class=cls,
            filtered_temp_c=filtered_temp,
            sample_std_c=sample_std,
            mean_dominance=mean_dom,
            sample_count=len(self._temps),
        )


class ThermalDecisionNode(Node):
    """6-state thermal inspection decision node controlling KitchenAssist5."""

    def __init__(self):
        super().__init__('thermal_decision_node')

        self.declare_parameter('T_cold_th', 24.0)
        self.declare_parameter('T_hot_th', 80.0)
        self.declare_parameter('hysteresis', 2.0)
        self.declare_parameter('stable_window_N', 10)
        self.declare_parameter('std_max', 1.0)
        self.declare_parameter('valid_debounce', 2)
        self.declare_parameter('timeout_sec', 5.0)
        self.declare_parameter('measure_height_h', 0.07)
        self.declare_parameter('move_duration_sec', 3.0)
        self.declare_parameter('layout_file', '')

        layout_file = str(self.get_parameter('layout_file').value)
        if not layout_file:
            raise RuntimeError("Parameter 'layout_file' must be set.")

        # Load ONLY geometry & inspection plan (never ground-truth temperatures)
        geom_objects, self._inspection_order, self._meta = load_layout(layout_file)
        self._objects_by_id: Dict[str, GeometryObject] = {
            o.obj_id: o for o in geom_objects
        }

        self._measure_h = float(self.get_parameter('measure_height_h').value)
        self._move_dur = float(self.get_parameter('move_duration_sec').value)
        self._timeout_sec = float(self.get_parameter('timeout_sec').value)

        self._ik = IKSolver()
        self._filter = ThermalDecisionFilter(
            t_cold_th=float(self.get_parameter('T_cold_th').value),
            t_hot_th=float(self.get_parameter('T_hot_th').value),
            hysteresis=float(self.get_parameter('hysteresis').value),
            stable_window_n=int(self.get_parameter('stable_window_N').value),
            std_max=float(self.get_parameter('std_max').value),
            valid_debounce=int(self.get_parameter('valid_debounce').value),
        )

        # Runtime state
        self._state: str = 'IDLE'
        self._current_plan_id: str = ''
        self._sensor_received: bool = False
        self._latest_stable: Optional[StableReading] = None
        self._opportunistic_logged: Set[str] = set()
        self._last_cmd_q: List[float] = list(Q_START)

        # QoS profiles
        sensor_qos = QoSProfile(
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

        self._sub_temp = self.create_subscription(
            ThermalMeasurement,
            '/thermal_sensor/temperature',
            self._on_measurement,
            sensor_qos,
        )
        self._pub_state = self.create_publisher(
            String, '/thermal_decision/state', latched_qos
        )
        self._pub_alert = self.create_publisher(
            String, '/thermal_decision/alert', sensor_qos
        )
        self._pub_result = self.create_publisher(
            String, '/thermal_decision/classification_result', latched_qos
        )
        self._action_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory'
        )

        self.get_logger().info(
            f"ThermalDecisionNode initialized for '{self._meta['experiment_name']}' "
            f"with plan={self._inspection_order}"
        )

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, new_state: str) -> None:
        self._state = new_state
        msg = String()
        msg.data = new_state
        self._pub_state.publish(msg)
        self.get_logger().info(f"[STATE] {new_state}")

    def _publish_alert(self, text: str, level: str = 'info') -> None:
        msg = String()
        msg.data = text
        self._pub_alert.publish(msg)
        if level == 'warn':
            self.get_logger().warning(f"[ALERT] {text}")
        else:
            self.get_logger().info(f"[ALERT] {text}")

    def _publish_result(self, payload: Dict) -> None:
        msg = String()
        msg.data = json.dumps(payload, sort_keys=True)
        self._pub_result.publish(msg)

    def _on_measurement(self, msg: ThermalMeasurement) -> None:
        self._sensor_received = True
        reading = self._filter.push(
            valid=msg.valid,
            temperature=msg.temperature,
            target_id=msg.target_id,
            dominance=msg.dominance,
        )
        if reading is None:
            return

        if self._state == 'MEASURE':
            if self._latest_stable is None:
                self._latest_stable = reading
        elif self._state == 'APPROACH':
            # Opportunistic detection during motion if a non-target object is stably observed
            if (
                reading.target_id != self._current_plan_id
                and reading.target_id not in self._opportunistic_logged
            ):
                self._opportunistic_logged.add(reading.target_id)
                self._publish_result({
                    'target_id': reading.target_id,
                    'planned_target_id': self._current_plan_id,
                    'predicted_class': reading.thermal_class,
                    'source': 'opportunistic',
                    'measured_temp_c': round(reading.filtered_temp_c, 4),
                    'sample_std_c': round(reading.sample_std_c, 4),
                    'dominance': round(reading.mean_dominance, 4),
                    'sample_count': reading.sample_count,
                    'sim_time_sec': round(self._sim_now(), 3),
                })
                self._publish_alert(
                    f"OPPORTUNISTIC {reading.target_id}: {reading.thermal_class} "
                    f"({reading.filtered_temp_c:.1f} C, dom={reading.mean_dominance:.2f})"
                )

    def _spin_for(self, sim_duration_sec: float) -> None:
        t0 = self._sim_now()
        while rclpy.ok() and (self._sim_now() - t0) < sim_duration_sec:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _send_trajectory(
        self, waypoints: List[Tuple[List[float], float]]
    ) -> bool:
        """Send a multi-point FollowJointTrajectory with velocity-safe timing."""
        if not waypoints:
            return True

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(JOINT_NAMES)
        t_cum = 0.0
        n_joints = len(JOINT_NAMES)
        prev_q = list(self._last_cmd_q)
        for positions, duration_sec in waypoints:
            pos_f = [float(p) for p in positions]
            # Ensure even spline peak velocity (<= 2.2 * dq / dt) stays below URDF v_max
            min_safe_dur = max(
                2.2 * abs(pos_f[i] - prev_q[i]) / JOINT_VEL_LIMITS[i]
                for i in range(n_joints)
            )
            seg_dur = max(0.1, float(duration_sec), min_safe_dur)
            t_cum += seg_dur
            pt = JointTrajectoryPoint()
            pt.positions = pos_f
            pt.velocities = [0.0] * n_joints
            sec = int(t_cum)
            nsec = int(round((t_cum - sec) * 1e9))
            if nsec >= 1_000_000_000:
                sec += 1
                nsec -= 1_000_000_000
            pt.time_from_start = Duration(sec=sec, nanosec=nsec)
            goal.trajectory.points.append(pt)
            prev_q = pos_f

        if not self._action_client.wait_for_server(timeout_sec=15.0):
            self.get_logger().error(
                "Action server /arm_controller/follow_joint_trajectory unavailable."
            )
            return False

        send_future = self._action_client.send_goal_async(goal)
        while rclpy.ok() and not send_future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f"Trajectory goal rejected ({len(waypoints)} points)")
            return False

        result_future = goal_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        self._last_cmd_q = list(prev_q)
        return True

    def _send_goal(self, positions: List[float], duration_sec: float) -> bool:
        return self._send_trajectory([(positions, duration_sec)])

    def run_mission(self) -> None:
        """Execute the complete thermal inspection mission over inspection_order."""
        self._set_state('IDLE')
        self.get_logger().info("Waiting for action server and initial sensor heartbeat...")
        while rclpy.ok() and not self._action_client.wait_for_server(timeout_sec=0.5):
            rclpy.spin_once(self, timeout_sec=0.1)
        while rclpy.ok() and (not self._sensor_received or self._sim_now() <= 0.0):
            rclpy.spin_once(self, timeout_sec=0.05)

        self._publish_alert(
            f"Mission started: {self._meta['experiment_name']} "
            f"({len(self._inspection_order)} objects)"
        )

        for idx, obj_id in enumerate(self._inspection_order, 1):
            if not rclpy.ok():
                break
            if obj_id not in self._objects_by_id:
                self.get_logger().error(f"Object '{obj_id}' not found in layout; skipping.")
                continue

            obj = self._objects_by_id[obj_id]
            self._current_plan_id = obj_id
            z_sens_target = obj.z_max + self._measure_h
            sol = self._ik.solve_sensor_down(obj.x, obj.y, z_sens_target)
            if sol is None:
                self._publish_alert(
                    f"IK FAILED for {obj_id} at ({obj.x:.2f}, {obj.y:.2f}, {z_sens_target:.2f})",
                    level='warn',
                )
                self._publish_result({
                    'target_id': obj_id,
                    'planned_target_id': obj_id,
                    'predicted_class': 'IK_FAILED',
                    'source': 'planned',
                    'measured_temp_c': None,
                    'sample_std_c': None,
                    'dominance': 0.0,
                    'sample_count': 0,
                    'sim_time_sec': round(self._sim_now(), 3),
                })
                continue

            # 1. APPROACH: single continuous multi-point trajectory (safe-above -> descend)
            self._set_state('APPROACH')
            self._filter.reset_buffer()
            q_above = self._ik.safe_above_pose(sol.positions[0])
            self._send_trajectory([
                (q_above, max(2.0, self._move_dur * 0.7)),
                (sol.positions, self._move_dur),
            ])
            self._spin_for(0.5)

            # 2. MEASURE: fresh stable window collection with timeout
            self._latest_stable = None
            self._filter.reset_buffer()
            self._set_state('MEASURE')
            t_meas_start = self._sim_now()
            while (
                rclpy.ok()
                and self._latest_stable is None
                and (self._sim_now() - t_meas_start) < self._timeout_sec
            ):
                rclpy.spin_once(self, timeout_sec=0.05)

            if self._latest_stable is None:
                self._publish_alert(
                    f"TIMEOUT measuring {obj_id} after {self._timeout_sec:.1f}s "
                    f"(buffer={self._filter.buffer_size}/{self._filter.stable_window_n})",
                    level='warn',
                )
                self._publish_result({
                    'target_id': obj_id,
                    'planned_target_id': obj_id,
                    'predicted_class': 'TIMEOUT',
                    'source': 'planned',
                    'measured_temp_c': None,
                    'sample_std_c': None,
                    'dominance': 0.0,
                    'sample_count': self._filter.buffer_size,
                    'sim_time_sec': round(self._sim_now(), 3),
                })
                self._set_state('NEXT_OR_DONE')
                self._send_goal(q_above, 1.5)
                self._spin_for(0.5)
                continue

            # 3. CLASSIFY
            reading = self._latest_stable
            self._set_state('CLASSIFY')
            self._publish_result({
                'target_id': reading.target_id,
                'planned_target_id': obj_id,
                'predicted_class': reading.thermal_class,
                'source': 'planned',
                'measured_temp_c': round(reading.filtered_temp_c, 4),
                'sample_std_c': round(reading.sample_std_c, 4),
                'dominance': round(reading.mean_dominance, 4),
                'sample_count': reading.sample_count,
                'sim_time_sec': round(self._sim_now(), 3),
            })

            if reading.thermal_class == 'HOT':
                self._publish_alert(
                    f"[{idx}/{len(self._inspection_order)}] HOT ALERT on {reading.target_id}: "
                    f"{reading.filtered_temp_c:.1f} C (std={reading.sample_std_c:.2f}, dom={reading.mean_dominance:.2f}) -> RECOIL",
                    level='warn',
                )
            elif reading.thermal_class == 'COLD':
                self._publish_alert(
                    f"[{idx}/{len(self._inspection_order)}] COLD WARNING on {reading.target_id}: "
                    f"{reading.filtered_temp_c:.1f} C (std={reading.sample_std_c:.2f}, dom={reading.mean_dominance:.2f}) -> COLD ZONE",
                    level='warn',
                )
            else:
                self._publish_alert(
                    f"[{idx}/{len(self._inspection_order)}] WARM OK on {reading.target_id}: "
                    f"{reading.filtered_temp_c:.1f} C (std={reading.sample_std_c:.2f}, dom={reading.mean_dominance:.2f}) -> WRIST WAVE"
                )

            # 4. REACT: execute visually distinct class behavior as one continuous trajectory
            self._set_state('REACT')
            react_wps = self._ik.reaction_trajectory(
                reading.thermal_class, sol.positions
            )
            self._send_trajectory(react_wps)
            self._spin_for(0.5)

            # 5. NEXT_OR_DONE
            self._set_state('NEXT_OR_DONE')

        # Return cleanly to q_start and finalize
        self._send_goal(Q_START, self._move_dur)
        self._spin_for(0.5)
        self._publish_alert(f"Mission completed: {self._meta['experiment_name']}")
        self._set_state('DONE')
        # Keep spinning briefly so latched /state and /classification_result reach late subscribers
        self._spin_for(1.0)


def main():
    rclpy.init()
    node = ThermalDecisionNode()
    try:
        node.run_mission()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
