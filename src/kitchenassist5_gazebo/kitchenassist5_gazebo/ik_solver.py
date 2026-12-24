"""Analytical 5-DoF Inverse Kinematics and motion profiles for KitchenAssist5.

Matches the updated URDF (joint4 in [-180, 0] deg, joint5 rpy="-90 0 0",
thermal_sensor_link at gripper_link xyz=(0, +0.02, 0.05), optical axis +Z).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

DEG2RAD = math.pi / 180.0

# Exact KitchenAssist5 link dimensions (m) from kitchenassist5.urdf.xacro
Z_J1 = 0.04
L1 = 0.60
Z_SHOULDER = Z_J1 + L1  # 0.64 m
L2 = 0.30
L3 = 0.25
D5 = 0.05
SENSOR_OFFSET_Y = 0.02  # thermal_sensor_link y = +0.02 m on gripper_link
SENSOR_OFFSET_Z = D5    # flush at gripper_link front face z = 0.05 m

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']
JOINT_LIMITS: List[Tuple[float, float]] = [
    (-90.0 * DEG2RAD,   90.0 * DEG2RAD),   # joint1
    (-90.0 * DEG2RAD,   60.0 * DEG2RAD),   # joint2
    (-60.0 * DEG2RAD,   30.0 * DEG2RAD),   # joint3
    (-180.0 * DEG2RAD,   0.0),             # joint4
    (-180.0 * DEG2RAD, 180.0 * DEG2RAD),   # joint5
]
Q_START = [0.0, 0.0, 0.2618, 0.0, 0.0]


@dataclass(frozen=True)
class IKSolution:
    """Verified analytical IK solution for vertical-down sensor placement."""
    positions: List[float]
    min_limit_margin_rad: float
    shoulder_wrist_distance: float


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0,   c,  -s, 0.0],
        [0.0,   s,   c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([
        [  c,  -s, 0.0, 0.0],
        [  s,   c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _txyz(x: float, y: float, z: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[0, 3], t[1, 3], t[2, 3] = x, y, z
    return t


def fk_links(q: List[float]) -> Dict[str, np.ndarray]:
    """Compute exact 4x4 homogeneous transforms for key robot frames in base_link."""
    t1 = _txyz(0.0, 0.0, Z_J1) @ _rz(q[0])
    t2 = t1 @ _txyz(0.0, 0.0, L1) @ _rx(-math.pi / 2.0) @ _rz(q[1])
    t3 = t2 @ _txyz(L2, 0.0, 0.0) @ _rz(q[2])
    t4 = t3 @ _txyz(L3, 0.0, 0.0) @ _rz(q[3])
    t5 = t4 @ _rx(-math.pi / 2.0) @ _rz(q[4])
    t_tool = t5 @ _txyz(0.0, 0.0, D5)
    t_sensor = t5 @ _txyz(0.0, SENSOR_OFFSET_Y, SENSOR_OFFSET_Z)
    return {
        'j1': t1,
        'shoulder': t2,
        'elbow': t3,
        'wrist': t4,
        'gripper': t5,
        'tool': t_tool,
        'sensor': t_sensor,
    }


def fk_sensor(q: List[float]) -> np.ndarray:
    """Return 4x4 transform of thermal_sensor_link in base_link."""
    return fk_links(q)['sensor']


def within_limits(q: List[float], eps: float = 1e-9) -> bool:
    """Check whether all 5 joint positions lie within URDF limits."""
    return len(q) == 5 and all(
        (lo - eps) <= v <= (hi + eps) for v, (lo, hi) in zip(q, JOINT_LIMITS)
    )


def clamp_to_limits(q: List[float]) -> List[float]:
    """Clamp joint positions to exact URDF joint limits."""
    return [
        max(lo, min(hi, float(v))) for v, (lo, hi) in zip(q, JOINT_LIMITS)
    ]


class IKSolver:
    """Analytical vertical-down IK solver compensating thermal_sensor_link offset."""

    def __init__(
        self,
        sensor_offset_y: float = SENSOR_OFFSET_Y,
        sensor_offset_z: float = SENSOR_OFFSET_Z,
    ):
        self.sensor_offset_y = float(sensor_offset_y)
        self.sensor_offset_z = float(sensor_offset_z)

    def solve_sensor_down(
        self,
        xs: float,
        ys: float,
        zs: float,
        q5: float = 0.0,
    ) -> Optional[IKSolution]:
        """Solve 5-DoF IK placing thermal_sensor_link at (xs, ys, zs) pointing -Z0.

        With q2 + q3 + q4 = 0 and q5 = 0, gripper_link +Z points straight down (-Z0)
        and local +Y offset (sy) shifts sensor tangentially:
            xs = r * cos(q1) + sy * sin(q1)
            ys = r * sin(q1) - sy * cos(q1)
        => r = sqrt(xs^2 + ys^2 - sy^2),  q1 = atan2(ys, xs) + atan2(sy, r).
        """
        sy = self.sensor_offset_y
        rho2 = xs * xs + ys * ys
        if rho2 <= sy * sy + 1e-12:
            return None

        r = math.sqrt(rho2 - sy * sy)
        q1 = math.atan2(ys, xs) + math.atan2(sy, r)
        q1 = math.atan2(math.sin(q1), math.cos(q1))

        dz_down = Z_SHOULDER - (zs + self.sensor_offset_z)
        d_sw = math.hypot(r, dz_down)
        cos_q3 = (r * r + dz_down * dz_down - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
        if abs(cos_q3) > 1.0 + 1e-9:
            return None
        cos_q3 = max(-1.0, min(1.0, cos_q3))

        target_pos = np.array([xs, ys, zs], dtype=np.float64)
        target_z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        best: Optional[IKSolution] = None

        for sign in (+1.0, -1.0):
            sin_q3 = sign * math.sqrt(max(0.0, 1.0 - cos_q3 * cos_q3))
            q3 = math.atan2(sin_q3, cos_q3)
            q2 = math.atan2(dz_down, r) - math.atan2(L3 * sin_q3, L2 + L3 * cos_q3)
            q4 = -(q2 + q3)
            q = [q1, q2, q3, q4, float(q5)]

            if not within_limits(q):
                continue

            q_clamped = clamp_to_limits(q)
            t_sens = fk_sensor(q_clamped)
            pos_err = float(np.linalg.norm(t_sens[:3, 3] - target_pos))
            ax_err = float(np.linalg.norm(t_sens[:3, 2] - target_z))
            if pos_err > 1e-6 or ax_err > 1e-6:
                continue

            margin = min(
                min(v - lo, hi - v) for v, (lo, hi) in zip(q_clamped, JOINT_LIMITS)
            )
            if best is None or margin > best.min_limit_margin_rad:
                best = IKSolution(
                    positions=q_clamped,
                    min_limit_margin_rad=float(margin),
                    shoulder_wrist_distance=float(d_sw),
                )

        return best

    @staticmethod
    def safe_above_pose(q1: float) -> List[float]:
        """High, collision-free vertical-down transit posture at yaw q1 (z_sens ~ 0.525 m)."""
        return clamp_to_limits([float(q1), 0.0, 0.2618, -0.2618, 0.0])

    @staticmethod
    def reaction_trajectory(
        thermal_class: str,
        q_measure: List[float],
    ) -> List[Tuple[List[float], float]]:
        """Return visually distinct, limit-safe reaction waypoints (positions, sec).

        - HOT:  Fast upward recoil reflex to high safe altitude, then settle.
        - COLD: Lift cleanly, swing left (+q1) to dedicated cold-alert zone, hold.
        - WARM: Controlled lift above object, distinct wrist-roll (joint5) approval
                wave (+1.3 -> -1.3 -> 0.0 rad), then lift to safe transit.
        """
        q1 = float(q_measure[0])
        cls = thermal_class.upper()
        above = IKSolver.safe_above_pose(q1)

        if cls == 'HOT':
            recoil = clamp_to_limits([q1, -0.35, 0.0, -0.40, 0.0])
            return [
                (recoil, 1.5),
                (above, 1.5),
            ]

        if cls == 'COLD':
            cold_zone = clamp_to_limits([1.30, -0.10, 0.15, -0.30, 0.0])
            return [
                (above, 1.5),
                (cold_zone, 2.5),
                (above, 2.0),
            ]

        if cls == 'WARM':
            hover = clamp_to_limits([q1, 0.15, 0.10, -0.25, 0.0])
            wave_pos = clamp_to_limits([q1, 0.15, 0.10, -0.25, 1.30])
            wave_neg = clamp_to_limits([q1, 0.15, 0.10, -0.25, -1.30])
            return [
                (hover, 1.5),
                (wave_pos, 1.0),
                (wave_neg, 1.2),
                (hover, 1.0),
                (above, 1.5),
            ]

        return [(above, 1.5)]
