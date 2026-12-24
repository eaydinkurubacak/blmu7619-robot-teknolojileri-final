"""Pure-Python OpenCV dashboard renderer for KitchenAssist5 thermal monitoring.

Produces a crisp 560x800 RGB8 image displaying real-time IR sensor telemetry,
FOV dominance, validity/mixed status, 6-state FSM progress, live temperature
sparkline, per-object classification table, and robot joint/EE summary.

This module is strictly read-only and has zero access to ground-truth thermal
world data or evaluation thresholds.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


PANEL_WIDTH = 560
PANEL_HEIGHT = 800

# Dark slate theme (RGB byte order!)
BG_COLOR = (18, 22, 30)
HEADER_BG = (12, 16, 23)
CARD_BG = (27, 34, 46)
CARD_ALT = (33, 41, 55)
BORDER_COLOR = (48, 59, 78)
GRID_COLOR = (40, 49, 66)

TEXT_PRIMARY = (241, 245, 249)
TEXT_SECONDARY = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)

COLOR_ACCENT = (96, 165, 250)
COLOR_HOT = (239, 68, 68)
COLOR_HOT_BG = (76, 24, 28)
COLOR_COLD = (56, 189, 248)
COLOR_COLD_BG = (18, 54, 76)
COLOR_WARM = (245, 158, 11)
COLOR_WARM_BG = (74, 50, 14)
COLOR_VALID = (34, 197, 94)
COLOR_VALID_BG = (18, 64, 34)
COLOR_MIXED = (168, 85, 247)
COLOR_MIXED_BG = (54, 26, 82)
COLOR_INVALID = (100, 116, 139)
COLOR_INVALID_BG = (40, 48, 62)

FSM_STEPS = [
    ('IDLE', 'IDLE'),
    ('APPROACH', 'APPR'),
    ('MEASURE', 'MEAS'),
    ('CLASSIFY', 'CLAS'),
    ('REACT', 'REAC'),
    ('DONE', 'DONE'),
]

FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class HistorySample:
    """Single sensor sample stored for the live temperature sparkline."""
    sim_time: float
    temp_c: float          # NaN if invalid
    status: str            # 'VALID', 'MIXED', or 'INVALID'
    dominance: float


@dataclass
class ObjectResultRow:
    """Latest classification record received from thermal_decision_node."""
    target_id: str
    predicted_class: str = 'PENDING'
    measured_temp_c: Optional[float] = None
    dominance: Optional[float] = None
    sample_std_c: Optional[float] = None
    source: str = ''       # 'planned' or 'opportunistic'


@dataclass
class MonitorSnapshot:
    """Immutable-style snapshot of live ROS telemetry for one rendered frame."""
    experiment_name: str = 'unknown'
    sim_time_sec: float = 0.0
    sample_seq: int = 0

    # Decision state & alerts
    fsm_state: str = 'IDLE'
    last_alert: str = 'Waiting for mission start...'

    # Latest ThermalMeasurement
    has_sensor_data: bool = False
    temp_c: float = float('nan')
    variance_c2: float = -1.0
    valid: bool = False
    target_id: str = ''
    dominance: float = 0.0

    # Running sensor counters
    valid_count: int = 0
    mixed_count: int = 0
    invalid_count: int = 0

    # Thresholds (mirroring sensor/decision config, NOT ground truth)
    dominance_threshold: float = 0.70
    t_cold_th: float = 24.0
    t_hot_th: float = 80.0

    # Sparkline history & object table
    history: Sequence[HistorySample] = field(default_factory=list)
    inspection_order: Sequence[str] = field(default_factory=list)
    results: Dict[str, ObjectResultRow] = field(default_factory=dict)

    # Robot telemetry
    ee_xyz: Optional[Tuple[float, float, float]] = None
    joint_deg: Optional[List[float]] = None


def _draw_card(
    img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
    fill: Tuple[int, int, int] = CARD_BG,
    border: Tuple[int, int, int] = BORDER_COLOR,
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), border, 1)


def _draw_badge(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
    fg: Tuple[int, int, int],
    bg: Tuple[int, int, int],
    scale: float = 0.44,
    thickness: int = 1,
) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), fg, 1)
    (tw, th), _ = cv2.getTextSize(label, FONT, scale, thickness)
    tx = x + max(2, (w - tw) // 2)
    ty = y + (h + th) // 2
    cv2.putText(img, label, (tx, ty), FONT, scale, fg, thickness, cv2.LINE_AA)


def _class_colors(cls_name: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    upper = cls_name.upper()
    if upper == 'HOT':
        return COLOR_HOT, COLOR_HOT_BG
    if upper == 'COLD':
        return COLOR_COLD, COLOR_COLD_BG
    if upper == 'WARM':
        return COLOR_WARM, COLOR_WARM_BG
    if upper in ('TIMEOUT', 'IK_FAILED', 'IK_FAIL'):
        return COLOR_MIXED, COLOR_MIXED_BG
    return TEXT_SECONDARY, CARD_ALT


def _sensor_status(snap: MonitorSnapshot) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]:
    if not snap.has_sensor_data:
        return 'NO DATA', TEXT_SECONDARY, COLOR_INVALID_BG
    if snap.target_id == 'mixed':
        return 'MIXED', COLOR_MIXED, COLOR_MIXED_BG
    if snap.valid and math.isfinite(snap.temp_c) and snap.target_id:
        return 'VALID', COLOR_VALID, COLOR_VALID_BG
    return 'INVALID', COLOR_INVALID, COLOR_INVALID_BG


def _temp_color(temp_c: float, snap: MonitorSnapshot) -> Tuple[int, int, int]:
    if not math.isfinite(temp_c):
        return TEXT_MUTED
    if temp_c > snap.t_hot_th:
        return COLOR_HOT
    if temp_c < snap.t_cold_th:
        return COLOR_COLD
    return COLOR_WARM


def _alert_colors(alert_text: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    u = alert_text.upper()
    if 'HOT' in u or 'FAILED' in u:
        return COLOR_HOT, COLOR_HOT_BG
    if 'COLD' in u:
        return COLOR_COLD, COLOR_COLD_BG
    if 'WARM' in u:
        return COLOR_WARM, COLOR_WARM_BG
    if 'TIMEOUT' in u or 'OPPORTUNISTIC' in u:
        return COLOR_MIXED, COLOR_MIXED_BG
    if 'COMPLETED' in u:
        return COLOR_VALID, COLOR_VALID_BG
    return COLOR_ACCENT, (22, 34, 54)


def _wrap_text(text: str, max_chars: int = 58, max_lines: int = 2) -> List[str]:
    clean = ' '.join(str(text).split())
    if len(clean) <= max_chars:
        return [clean]
    lines: List[str] = []
    words = clean.split(' ')
    cur = ''
    for w in words:
        cand = f'{cur} {w}'.strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    break
            cur = w[:max_chars]
    if len(lines) < max_lines and cur:
        lines.append(cur)
    if len(lines) == max_lines and len(' '.join(lines)) < len(clean):
        lines[-1] = lines[-1][: max(0, max_chars - 3)] + '...'
    return lines


def _draw_dashed_hline(
    img: np.ndarray, x1: int, x2: int, y: int,
    color: Tuple[int, int, int], dash: int = 6, gap: int = 4,
) -> None:
    x = x1
    while x < x2:
        cv2.line(img, (x, y), (min(x + dash, x2), y), color, 1)
        x += dash + gap


def render_monitor_panel(snap: MonitorSnapshot) -> np.ndarray:
    """Render a 560x800 RGB8 monitor dashboard image from a MonitorSnapshot."""
    img = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), BG_COLOR, dtype=np.uint8)

    # ------------------------------------------------------------------
    # 1. Header Bar (y = 0..52)
    # ------------------------------------------------------------------
    cv2.rectangle(img, (0, 0), (PANEL_WIDTH, 52), HEADER_BG, -1)
    cv2.line(img, (0, 52), (PANEL_WIDTH, 52), COLOR_ACCENT, 2)
    cv2.putText(
        img, 'KITCHENASSIST5 THERMAL MONITOR',
        (14, 23), FONT, 0.56, TEXT_PRIMARY, 2, cv2.LINE_AA,
    )
    cv2.putText(
        img, f'Sensor: MLX90614ACC   |   Experiment: {snap.experiment_name}',
        (14, 43), FONT, 0.40, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    t_str = f't = {snap.sim_time_sec:6.1f} s'
    cv2.putText(
        img, t_str, (438, 22), FONT, 0.44, COLOR_ACCENT, 1, cv2.LINE_AA,
    )
    cv2.putText(
        img, f'samples: {snap.sample_seq}',
        (438, 42), FONT, 0.38, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )

    # ------------------------------------------------------------------
    # 2. FSM Stepper Card (y = 60..124)
    # ------------------------------------------------------------------
    _draw_card(img, 14, 60, 546, 124)
    cv2.putText(
        img, 'DECISION STATE MACHINE',
        (24, 78), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    state_fg = COLOR_VALID if snap.fsm_state == 'DONE' else COLOR_ACCENT
    state_bg = COLOR_VALID_BG if snap.fsm_state == 'DONE' else (22, 40, 68)
    _draw_badge(img, 392, 65, 146, 20, snap.fsm_state, state_fg, state_bg, scale=0.40)

    # 6 step pills across x = 24..536 (width 512)
    pill_w = 78
    pill_gap = 8
    pill_y = 92
    pill_h = 24
    # Map NEXT_OR_DONE visually onto REACT/DONE transition highlight
    active_key = snap.fsm_state
    step_keys = [k for k, _ in FSM_STEPS]
    active_idx = step_keys.index(active_key) if active_key in step_keys else (
        4 if active_key == 'NEXT_OR_DONE' else 0
    )

    for idx, (full_name, short_label) in enumerate(FSM_STEPS):
        px = 24 + idx * (pill_w + pill_gap)
        is_current = (
            full_name == active_key
            or (active_key == 'NEXT_OR_DONE' and full_name == 'REACT')
        )
        if is_current:
            fg = COLOR_VALID if full_name == 'DONE' else TEXT_PRIMARY
            bg = COLOR_VALID_BG if full_name == 'DONE' else (37, 99, 235)
            border_c = COLOR_VALID if full_name == 'DONE' else COLOR_ACCENT
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), bg, -1)
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), border_c, 2)
        elif idx < active_idx or active_key == 'DONE':
            fg = COLOR_VALID
            bg = (20, 44, 34)
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), bg, -1)
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), (34, 110, 60), 1)
        else:
            fg = TEXT_MUTED
            bg = CARD_ALT
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), bg, -1)
            cv2.rectangle(img, (px, pill_y), (px + pill_w, pill_y + pill_h), BORDER_COLOR, 1)

        (tw, th), _ = cv2.getTextSize(short_label, FONT, 0.42, 1)
        cv2.putText(
            img, short_label,
            (px + (pill_w - tw) // 2, pill_y + (pill_h + th) // 2),
            FONT, 0.42, fg, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # 3. Alert Banner (y = 132..176)
    # ------------------------------------------------------------------
    a_fg, a_bg = _alert_colors(snap.last_alert)
    _draw_card(img, 14, 132, 546, 176, fill=a_bg, border=a_fg)
    cv2.rectangle(img, (14, 132), (19, 176), a_fg, -1)
    alert_lines = _wrap_text(snap.last_alert, max_chars=58, max_lines=2)
    if len(alert_lines) == 1:
        cv2.putText(img, alert_lines[0], (28, 159), FONT, 0.43, TEXT_PRIMARY, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, alert_lines[0], (28, 150), FONT, 0.40, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(img, alert_lines[1], (28, 168), FONT, 0.40, TEXT_PRIMARY, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 4. Live Sensor Card (y = 184..326)
    # ------------------------------------------------------------------
    _draw_card(img, 14, 184, 546, 326)
    cv2.putText(
        img, 'LIVE IR THERMOPILE READING',
        (24, 204), FONT, 0.43, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    status_label, st_fg, st_bg = _sensor_status(snap)
    _draw_badge(img, 428, 190, 108, 24, status_label, st_fg, st_bg, scale=0.46, thickness=2)

    # Big temperature readout
    if snap.has_sensor_data and math.isfinite(snap.temp_c):
        temp_str = f'{snap.temp_c:6.1f} C'
        t_col = _temp_color(snap.temp_c, snap)
    else:
        temp_str = '  --.- C'
        t_col = TEXT_MUTED
    cv2.putText(img, temp_str, (22, 258), FONT, 1.32, t_col, 3, cv2.LINE_AA)

    # Right column sensor metadata
    if snap.has_sensor_data and snap.variance_c2 >= 0.0 and math.isfinite(snap.variance_c2):
        sigma_str = f'+/- {math.sqrt(snap.variance_c2):.2f} C'
    else:
        sigma_str = 'N/A'
    target_disp = snap.target_id if snap.target_id else 'none'
    target_col = (
        COLOR_MIXED if target_disp == 'mixed'
        else (TEXT_PRIMARY if target_disp != 'none' else TEXT_MUTED)
    )
    cv2.putText(img, f'Sigma_T : {sigma_str}', (262, 232), FONT, 0.44, TEXT_PRIMARY, 1, cv2.LINE_AA)
    cv2.putText(img, 'Target  :', (262, 252), FONT, 0.44, TEXT_SECONDARY, 1, cv2.LINE_AA)
    cv2.putText(img, target_disp, (342, 252), FONT, 0.48, target_col, 2, cv2.LINE_AA)
    cv2.putText(
        img, f'Counts  : V:{snap.valid_count}  M:{snap.mixed_count}  I:{snap.invalid_count}',
        (262, 272), FONT, 0.40, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )

    # Dominance progress bar
    dom = max(0.0, min(1.0, float(snap.dominance))) if math.isfinite(snap.dominance) else 0.0
    dom_pct = dom * 100.0
    th_pct = snap.dominance_threshold * 100.0
    cv2.putText(
        img, f'FOV DOMINANCE: {dom_pct:5.1f}%   (threshold: {th_pct:.0f}%)',
        (24, 293), FONT, 0.40, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    bar_x1, bar_y1, bar_x2, bar_y2 = 24, 300, 536, 316
    bar_w = bar_x2 - bar_x1
    cv2.rectangle(img, (bar_x1, bar_y1), (bar_x2, bar_y2), HEADER_BG, -1)
    fill_w = int(round(bar_w * dom))
    if fill_w > 0:
        bar_col = COLOR_VALID if dom >= snap.dominance_threshold else COLOR_MIXED
        cv2.rectangle(img, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_col, -1)
    cv2.rectangle(img, (bar_x1, bar_y1), (bar_x2, bar_y2), BORDER_COLOR, 1)
    th_x = bar_x1 + int(round(bar_w * snap.dominance_threshold))
    cv2.line(img, (th_x, bar_y1 - 3), (th_x, bar_y2 + 3), TEXT_PRIMARY, 2)

    # ------------------------------------------------------------------
    # 5. Live Temperature Sparkline (y = 334..486)
    # ------------------------------------------------------------------
    _draw_card(img, 14, 334, 546, 486)
    cv2.putText(
        img, 'TEMPERATURE HISTORY  (last 100 samples)',
        (24, 353), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    cv2.putText(img, f'HOT>{snap.t_hot_th:.0f}C', (382, 353), FONT, 0.36, COLOR_HOT, 1, cv2.LINE_AA)
    cv2.putText(img, f'COLD<{snap.t_cold_th:.0f}C', (458, 353), FONT, 0.36, COLOR_COLD, 1, cv2.LINE_AA)

    px1, py1, px2, py2 = 64, 362, 536, 472
    pw, ph = px2 - px1, py2 - py1
    cv2.rectangle(img, (px1, py1), (px2, py2), HEADER_BG, -1)

    finite_temps = [s.temp_c for s in snap.history if math.isfinite(s.temp_c)]
    y_min = min(-10.0, min(finite_temps) - 10.0) if finite_temps else -10.0
    y_max = max(250.0, max(finite_temps) + 15.0) if finite_temps else 250.0
    y_span = max(1.0, y_max - y_min)

    def _ty(val: float) -> int:
        frac = (val - y_min) / y_span
        return int(round(py2 - max(0.0, min(1.0, frac)) * ph))

    # Grid lines & Y-axis ticks
    for tick in (0, 80, 160, 240):
        if y_min <= tick <= y_max:
            gy = _ty(float(tick))
            cv2.line(img, (px1, gy), (px2, gy), GRID_COLOR, 1)
            cv2.putText(img, f'{tick:3d}', (26, gy + 4), FONT, 0.36, TEXT_MUTED, 1, cv2.LINE_AA)

    # Decision threshold lines
    _draw_dashed_hline(img, px1, px2, _ty(snap.t_hot_th), COLOR_HOT)
    _draw_dashed_hline(img, px1, px2, _ty(snap.t_cold_th), COLOR_COLD)

    # Plot samples
    n_hist = len(snap.history)
    if n_hist > 0:
        max_pts = max(100, n_hist)
        prev_pt: Optional[Tuple[int, int]] = None
        for i, sample in enumerate(snap.history):
            sx = px1 + int(round((i + (max_pts - n_hist)) / max(1, max_pts - 1) * pw))
            if math.isfinite(sample.temp_c):
                sy = _ty(sample.temp_c)
                col = COLOR_MIXED if sample.status == 'MIXED' else _temp_color(sample.temp_c, snap)
                if prev_pt is not None:
                    cv2.line(img, prev_pt, (sx, sy), col, 2, cv2.LINE_AA)
                else:
                    cv2.circle(img, (sx, sy), 2, col, -1)
                prev_pt = (sx, sy)
            else:
                # Invalid sample marker along bottom edge
                cv2.line(img, (sx, py2 - 4), (sx, py2 - 1), COLOR_INVALID, 1)
                prev_pt = None
    else:
        cv2.putText(
            img, 'Waiting for sensor stream...',
            (px1 + 135, (py1 + py2) // 2 + 4), FONT, 0.45, TEXT_MUTED, 1, cv2.LINE_AA,
        )
    cv2.rectangle(img, (px1, py1), (px2, py2), BORDER_COLOR, 1)

    # ------------------------------------------------------------------
    # 6. Object Classification Table (y = 494..714)
    # ------------------------------------------------------------------
    _draw_card(img, 14, 494, 546, 714)
    order = list(snap.inspection_order)
    for extra_id in snap.results:
        if extra_id not in order:
            order.append(extra_id)
    classified_n = sum(
        1 for oid in order
        if oid in snap.results and snap.results[oid].predicted_class not in ('PENDING', '')
    )
    cv2.putText(
        img, f'OBJECT CLASSIFICATION TABLE   ({classified_n}/{len(order)} classified)',
        (24, 513), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )

    # Table header
    cv2.rectangle(img, (22, 521), (538, 541), HEADER_BG, -1)
    cv2.putText(img, 'OBJECT', (30, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, 'CLASS', (120, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, 'TEMP (C)', (224, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, 'DOM', (326, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, 'STD', (396, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, 'SRC', (468, 535), FONT, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)

    row_h = 27
    for r_idx, oid in enumerate(order[:6]):
        ry1 = 543 + r_idx * row_h
        ry2 = ry1 + row_h - 1
        row_bg = CARD_ALT if (r_idx % 2 == 1) else CARD_BG
        is_focused = (oid == snap.target_id and snap.valid)
        if is_focused:
            row_bg = (30, 48, 72)
        cv2.rectangle(img, (22, ry1), (538, ry2), row_bg, -1)
        if is_focused:
            cv2.rectangle(img, (22, ry1), (26, ry2), COLOR_ACCENT, -1)

        rec = snap.results.get(oid, ObjectResultRow(target_id=oid))
        mid_y = ry1 + 18
        cv2.putText(
            img, oid, (32, mid_y), FONT, 0.43,
            TEXT_PRIMARY if is_focused else TEXT_SECONDARY,
            2 if is_focused else 1, cv2.LINE_AA,
        )

        cls_disp = 'IK_FAIL' if rec.predicted_class == 'IK_FAILED' else rec.predicted_class
        c_fg, c_bg = _class_colors(cls_disp)
        _draw_badge(img, 114, ry1 + 3, 84, 20, cls_disp, c_fg, c_bg, scale=0.39)

        t_txt = f'{rec.measured_temp_c:6.1f} C' if rec.measured_temp_c is not None else '   --'
        d_txt = f'{rec.dominance * 100.0:5.1f}%' if rec.dominance is not None else '  --'
        s_txt = f'{rec.sample_std_c:4.2f}' if rec.sample_std_c is not None else ' --'
        src_txt = (
            'plan' if rec.source == 'planned'
            else ('opp' if rec.source == 'opportunistic' else '--')
        )
        cv2.putText(img, t_txt, (220, mid_y), FONT, 0.42, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(img, d_txt, (320, mid_y), FONT, 0.42, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(img, s_txt, (394, mid_y), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)
        src_col = COLOR_MIXED if src_txt == 'opp' else TEXT_SECONDARY
        cv2.putText(img, src_txt, (468, mid_y), FONT, 0.40, src_col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 7. Robot Telemetry Footer (y = 722..790)
    # ------------------------------------------------------------------
    _draw_card(img, 14, 722, 546, 790)
    cv2.putText(
        img, 'ROBOT TELEMETRY  (KitchenAssist5)',
        (24, 740), FONT, 0.40, TEXT_SECONDARY, 1, cv2.LINE_AA,
    )
    if snap.ee_xyz is not None:
        ex, ey, ez = snap.ee_xyz
        ee_str = f'End-Effector:  X={ex:+.3f} m   Y={ey:+.3f} m   Z={ez:+.3f} m'
        ee_col = TEXT_PRIMARY
    else:
        ee_str = 'End-Effector:  waiting for /end_effector_position ...'
        ee_col = TEXT_MUTED
    cv2.putText(img, ee_str, (24, 761), FONT, 0.41, ee_col, 1, cv2.LINE_AA)

    if snap.joint_deg is not None and len(snap.joint_deg) >= 5:
        q = snap.joint_deg
        j_str = (
            f'Joints (deg):  q1={q[0]:+5.0f}  q2={q[1]:+5.0f}  '
            f'q3={q[2]:+5.0f}  q4={q[3]:+5.0f}  q5={q[4]:+5.0f}'
        )
        j_col = TEXT_PRIMARY
    else:
        j_str = 'Joints (deg):  waiting for /joint_states ...'
        j_col = TEXT_MUTED
    cv2.putText(img, j_str, (24, 781), FONT, 0.40, j_col, 1, cv2.LINE_AA)

    return img
