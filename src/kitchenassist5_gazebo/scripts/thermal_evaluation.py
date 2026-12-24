#!/usr/bin/env python3
"""Independent evaluation ROS 2 node for KitchenAssist5 thermal experiments.

Reads ground-truth object temperatures from thermal_world_file and thresholds
from evaluation.yaml (cold_max, hot_min), observes /thermal_sensor/temperature,
/thermal_decision/state, and /thermal_decision/classification_result, and writes
a structured JSON evaluation report upon mission completion (state == DONE).
"""

import json
import math
import os
import time
from typing import Dict, List, Optional
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import String

from kitchenassist5_interfaces.msg import ThermalMeasurement
from kitchenassist5_gazebo.scene_provider import load_layout, load_thermal_world


def ground_truth_class(temp_c: float, cold_max: float = 15.0, hot_min: float = 100.0) -> str:
    """Map true object temperature T_obj (°C) to ground-truth class."""
    if temp_c <= cold_max:
        return 'COLD'
    if temp_c >= hot_min:
        return 'HOT'
    return 'WARM'


class ThermalEvaluationNode(Node):
    """Evaluates thermal classification accuracy, stability, dominance, and duration."""

    def __init__(self):
        super().__init__('thermal_evaluation')

        self.declare_parameter('cold_max', 15.0)
        self.declare_parameter('hot_min', 100.0)
        self.declare_parameter('layout_file', '')
        self.declare_parameter('thermal_world_file', '')
        self.declare_parameter('output_json_path', '')
        self.declare_parameter('exit_on_done', True)

        self._cold_max = float(self.get_parameter('cold_max').value)
        self._hot_min = float(self.get_parameter('hot_min').value)
        layout_file = str(self.get_parameter('layout_file').value)
        world_file = str(self.get_parameter('thermal_world_file').value)
        self._output_path = str(self.get_parameter('output_json_path').value)
        self._exit_on_done = bool(self.get_parameter('exit_on_done').value)

        if not layout_file or not world_file:
            raise RuntimeError(
                "Parameters 'layout_file' and 'thermal_world_file' must be set."
            )

        geom_objects, self._inspection_order, self._meta = load_layout(layout_file)
        bg_temp_c, thermal_map = load_thermal_world(world_file)
        self._bg_temp_c = bg_temp_c

        self._ground_truth: Dict[str, Dict] = {}
        for obj in geom_objects:
            tp = thermal_map[obj.obj_id]
            gt_cls = ground_truth_class(tp['temperature'], self._cold_max, self._hot_min)
            self._ground_truth[obj.obj_id] = {
                'true_temperature_c': tp['temperature'],
                'emissivity': tp['emissivity'],
                'true_class': gt_cls,
            }

        # Telemetry counters
        self._total_sensor_msgs: int = 0
        self._invalid_msgs: int = 0
        self._mixed_msgs: int = 0
        self._valid_target_msgs: int = 0
        self._sensor_dominances: List[float] = []

        self._planned_records: List[Dict] = []
        self._opportunistic_records: List[Dict] = []
        self._states_seen: List[str] = []

        self._mission_start_sim: Optional[float] = None
        self._mission_end_sim: Optional[float] = None
        self._mission_start_wall: Optional[float] = None
        self._mission_end_wall: Optional[float] = None
        self._finalized: bool = False
        self._should_shutdown: bool = False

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

        self.create_subscription(
            ThermalMeasurement,
            '/thermal_sensor/temperature',
            self._on_sensor,
            sensor_qos,
        )
        self.create_subscription(
            String,
            '/thermal_decision/state',
            self._on_state,
            latched_qos,
        )
        self.create_subscription(
            String,
            '/thermal_decision/classification_result',
            self._on_result,
            latched_qos,
        )

        self.get_logger().info(
            f"ThermalEvaluationNode ready for '{self._meta['experiment_name']}' "
            f"(gt thresholds: cold_max={self._cold_max}, hot_min={self._hot_min}, "
            f"output='{self._output_path}')"
        )

    @property
    def should_shutdown(self) -> bool:
        return self._should_shutdown

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_sensor(self, msg: ThermalMeasurement) -> None:
        if self._finalized:
            return
        self._total_sensor_msgs += 1
        if (not msg.valid) or (not math.isfinite(msg.temperature)):
            self._invalid_msgs += 1
        elif msg.target_id == 'mixed' or not msg.target_id:
            self._mixed_msgs += 1
        else:
            self._valid_target_msgs += 1
            self._sensor_dominances.append(float(msg.dominance))

    def _on_state(self, msg: String) -> None:
        state = msg.data.strip()
        self._states_seen.append(state)

        if state == 'APPROACH' and self._mission_start_sim is None:
            self._mission_start_sim = self._sim_now()
            self._mission_start_wall = time.monotonic()

        if state == 'DONE' and not self._finalized:
            self._mission_end_sim = self._sim_now()
            self._mission_end_wall = time.monotonic()
            self.finalize_and_save()
            if self._exit_on_done:
                self._should_shutdown = True

    def _on_result(self, msg: String) -> None:
        if self._finalized:
            return
        try:
            rec = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().error(f"Invalid classification_result JSON: {exc}")
            return

        tid = str(rec.get('target_id', ''))
        gt = self._ground_truth.get(tid)
        rec['true_class'] = gt['true_class'] if gt else 'UNKNOWN'
        rec['true_temperature_c'] = gt['true_temperature_c'] if gt else None
        rec['emissivity'] = gt['emissivity'] if gt else None
        rec['correct'] = bool(gt is not None and rec.get('predicted_class') == gt['true_class'])

        source = rec.get('source', 'planned')
        if source == 'opportunistic':
            self._opportunistic_records.append(rec)
        else:
            self._planned_records.append(rec)

    def build_report(self) -> Dict:
        """Assemble complete experiment evaluation metrics dictionary."""
        planned_total = len(self._inspection_order)
        planned_by_id = {r['planned_target_id']: r for r in self._planned_records}

        planned_correct = sum(1 for r in planned_by_id.values() if r['correct'])
        planned_timeouts = sum(
            1 for r in planned_by_id.values() if r.get('predicted_class') == 'TIMEOUT'
        )
        planned_ik_failed = sum(
            1 for r in planned_by_id.values() if r.get('predicted_class') == 'IK_FAILED'
        )
        planned_misclassified = sum(
            1
            for r in planned_by_id.values()
            if (not r['correct'])
            and r.get('predicted_class') not in ('TIMEOUT', 'IK_FAILED')
        )

        # Per-class accuracy across planned objects
        per_class: Dict[str, Dict] = {}
        for cls_name in ('COLD', 'WARM', 'HOT'):
            gt_ids = [
                oid for oid in self._inspection_order
                if self._ground_truth.get(oid, {}).get('true_class') == cls_name
            ]
            corr = sum(
                1 for oid in gt_ids
                if oid in planned_by_id and planned_by_id[oid]['correct']
            )
            per_class[cls_name] = {
                'total': len(gt_ids),
                'correct': corr,
                'accuracy': round(corr / len(gt_ids), 4) if gt_ids else None,
            }

        # Opportunistic detections summary
        opp_total = len(self._opportunistic_records)
        opp_correct = sum(1 for r in self._opportunistic_records if r['correct'])

        # Dominance & measurement stability across classified planned readings
        cls_doms = [
            float(r['dominance'])
            for r in planned_by_id.values()
            if r.get('dominance') is not None and r.get('predicted_class') not in ('TIMEOUT', 'IK_FAILED')
        ]
        cls_stds = [
            float(r['sample_std_c'])
            for r in planned_by_id.values()
            if r.get('sample_std_c') is not None
        ]

        sim_duration = (
            round(self._mission_end_sim - self._mission_start_sim, 3)
            if (self._mission_start_sim is not None and self._mission_end_sim is not None)
            else None
        )
        wall_duration = (
            round(self._mission_end_wall - self._mission_start_wall, 3)
            if (self._mission_start_wall is not None and self._mission_end_wall is not None)
            else None
        )

        invalid_ratio = (
            round(self._invalid_msgs / self._total_sensor_msgs, 4)
            if self._total_sensor_msgs > 0
            else None
        )

        return {
            'experiment_name': self._meta['experiment_name'],
            'description': self._meta.get('description', ''),
            'ground_truth_thresholds_c': {
                'cold_max': self._cold_max,
                'hot_min': self._hot_min,
            },
            'background_temperature_c': self._bg_temp_c,
            'summary': {
                'planned_objects_total': planned_total,
                'planned_classified_correct': planned_correct,
                'overall_accuracy': round(planned_correct / planned_total, 4) if planned_total > 0 else 0.0,
                'misclassified_count': planned_misclassified,
                'timeout_count': planned_timeouts,
                'ik_failed_count': planned_ik_failed,
                'per_class_accuracy': per_class,
                'opportunistic_detections_total': opp_total,
                'opportunistic_detections_correct': opp_correct,
                'mission_duration_sim_sec': sim_duration,
                'mission_duration_wall_sec': wall_duration,
            },
            'sensor_statistics': {
                'total_measurements': self._total_sensor_msgs,
                'valid_target_measurements': self._valid_target_msgs,
                'invalid_measurements': self._invalid_msgs,
                'invalid_ratio': invalid_ratio,
                'mixed_measurements': self._mixed_msgs,
                'classified_dominance_mean': round(float(np.mean(cls_doms)), 4) if cls_doms else None,
                'classified_dominance_min': round(float(np.min(cls_doms)), 4) if cls_doms else None,
                'sensor_valid_dominance_mean': round(float(np.mean(self._sensor_dominances)), 4) if self._sensor_dominances else None,
                'measurement_stability_std_mean_c': round(float(np.mean(cls_stds)), 4) if cls_stds else None,
                'measurement_stability_std_max_c': round(float(np.max(cls_stds)), 4) if cls_stds else None,
            },
            'planned_results': self._planned_records,
            'opportunistic_results': self._opportunistic_records,
            'ground_truth': self._ground_truth,
        }

    def finalize_and_save(self) -> Dict:
        """Finalize metrics, log summary, and write JSON report if path provided."""
        self._finalized = True
        report = self.build_report()
        s = report['summary']
        st = report['sensor_statistics']

        self.get_logger().info('================ EVALUATION SUMMARY ================')
        self.get_logger().info(
            f"Experiment: {report['experiment_name']} | "
            f"Accuracy: {s['planned_classified_correct']}/{s['planned_objects_total']} "
            f"({s['overall_accuracy'] * 100.0:.1f}%) | "
            f"Misclassified: {s['misclassified_count']} | Timeouts: {s['timeout_count']}"
        )
        self.get_logger().info(
            f"Per-class: COLD={s['per_class_accuracy']['COLD']['correct']}/{s['per_class_accuracy']['COLD']['total']}, "
            f"WARM={s['per_class_accuracy']['WARM']['correct']}/{s['per_class_accuracy']['WARM']['total']}, "
            f"HOT={s['per_class_accuracy']['HOT']['correct']}/{s['per_class_accuracy']['HOT']['total']}"
        )
        self.get_logger().info(
            f"Duration: sim={s['mission_duration_sim_sec']} s, wall={s['mission_duration_wall_sec']} s | "
            f"Sensor msgs={st['total_measurements']} (invalid={st['invalid_measurements']}, mixed={st['mixed_measurements']})"
        )
        self.get_logger().info(
            f"Dominance mean={st['classified_dominance_mean']} (min={st['classified_dominance_min']}) | "
            f"Stability std mean={st['measurement_stability_std_mean_c']} C (max={st['measurement_stability_std_max_c']} C) | "
            f"Opportunistic={s['opportunistic_detections_correct']}/{s['opportunistic_detections_total']}"
        )

        if self._output_path:
            out_dir = os.path.dirname(os.path.abspath(self._output_path))
            os.makedirs(out_dir, exist_ok=True)
            with open(self._output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, sort_keys=False)
            self.get_logger().info(f"Saved JSON report to: {self._output_path}")

        return report


def main():
    rclpy.init()
    node = ThermalEvaluationNode()
    try:
        while rclpy.ok() and not node.should_shutdown:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
