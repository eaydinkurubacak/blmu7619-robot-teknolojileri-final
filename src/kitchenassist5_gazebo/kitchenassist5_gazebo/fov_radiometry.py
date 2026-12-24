"""3D FOV ray-casting and reflection-corrected Stefan-Boltzmann radiometry.

Implements the approved MLX90614ACC (35 deg FWHM) soft angular sensitivity
model S(theta) with 512 Fibonacci-sphere solid-angle rays, analytic ray-box
and ray-cylinder occlusion, d_max range cutoff, and opaque-surface ambient
reflection:

    E_in = sigma * [ sum_i(f_i * eps_i * T_i^4) + (1 - sum_i(f_i * eps_i)) * T_bg^4 ]
"""

from dataclasses import dataclass
import math
from typing import Dict, List
import numpy as np

from kitchenassist5_gazebo.scene_provider import ThermalObject, ThermalScene

SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant [W / (m^2 * K^4)]


@dataclass(frozen=True)
class FovRadiometryResult:
    """Output of one 3D FOV ray-casting radiometry evaluation."""
    fov_valid: bool
    irradiance_w_m2: float
    target_id: str
    dominance: float
    background_fraction: float
    object_weights: Dict[str, float]
    min_hit_distance: float


def _ray_cylinder_intersect(
    orig: np.ndarray,
    dirs: np.ndarray,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
) -> np.ndarray:
    """Vectorized ray intersection with a vertical finite cylinder [z0, z1]."""
    ox = orig[0] - cx
    oy = orig[1] - cy
    oz = orig[2]
    dx = dirs[:, 0]
    dy = dirs[:, 1]
    dz = dirs[:, 2]

    t_best = np.full(dirs.shape[0], np.inf, dtype=np.float64)

    # Side wall: (ox + t*dx)^2 + (oy + t*dy)^2 = R^2
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius * radius
    disc = b * b - 4.0 * a * c
    valid_a = (a > 1e-12) & (disc >= 0.0)
    safe_2a = np.where(valid_a, 2.0 * a, 1.0)
    sqrt_disc = np.sqrt(np.maximum(0.0, disc))

    for sign in (-1.0, 1.0):
        t = np.where(valid_a, (-b + sign * sqrt_disc) / safe_2a, np.inf)
        z_hit = oz + t * dz
        ok = (t > 1e-6) & (z_hit >= z0) & (z_hit <= z1)
        t_best = np.where(ok & (t < t_best), t, t_best)

    # Top and bottom circular caps
    nz = np.abs(dz) > 1e-12
    safe_dz = np.where(nz, dz, 1.0)
    r2 = radius * radius
    for z_cap in (z0, z1):
        t = np.where(nz, (z_cap - oz) / safe_dz, np.inf)
        xh = ox + t * dx
        yh = oy + t * dy
        ok = (t > 1e-6) & (xh * xh + yh * yh <= r2)
        t_best = np.where(ok & (t < t_best), t, t_best)

    return t_best


def _ray_box_intersect(
    orig: np.ndarray,
    dirs: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> np.ndarray:
    """Vectorized slab-method ray intersection with an axis-aligned box."""
    n = dirs.shape[0]
    t_enter = np.full(n, -np.inf, dtype=np.float64)
    t_exit = np.full(n, np.inf, dtype=np.float64)

    for ax in range(3):
        d = dirs[:, ax]
        par = np.abs(d) <= 1e-12
        safe_d = np.where(par, 1.0, d)
        t1 = (bmin[ax] - orig[ax]) / safe_d
        t2 = (bmax[ax] - orig[ax]) / safe_d
        tmin = np.minimum(t1, t2)
        tmax = np.maximum(t1, t2)

        inside = (orig[ax] >= bmin[ax]) and (orig[ax] <= bmax[ax])
        if inside:
            tmin = np.where(par, -np.inf, tmin)
            tmax = np.where(par, np.inf, tmax)
        else:
            tmin = np.where(par, np.inf, tmin)
            tmax = np.where(par, -np.inf, tmax)

        t_enter = np.maximum(t_enter, tmin)
        t_exit = np.minimum(t_exit, tmax)

    ok = (t_exit >= np.maximum(t_enter, 1e-6)) & (t_enter > 1e-6)
    return np.where(ok, t_enter, np.inf)


class FovRadiometryModel:
    """Conical FOV radiometry model with soft MLX90614xCC angular sensitivity."""

    def __init__(
        self,
        fov_50_deg: float = 35.0,
        fov_cutoff_deg: float = 30.0,
        num_rays: int = 512,
        d_max: float = 0.15,
        dominance_threshold: float = 0.70,
    ):
        if fov_50_deg <= 0.0 or fov_cutoff_deg <= 0.0:
            raise ValueError("FOV angles must be positive.")
        if num_rays < 16:
            raise ValueError("num_rays must be >= 16.")
        if d_max <= 0.0:
            raise ValueError("d_max must be positive.")

        self.fov_50_deg = float(fov_50_deg)
        self.fov_cutoff_deg = float(fov_cutoff_deg)
        self.num_rays = int(num_rays)
        self.d_max = float(d_max)
        self.dominance_threshold = float(dominance_threshold)

        # Precompute Fibonacci-sphere solid-angle rays around local +Z optical axis
        cos_cut = math.cos(math.radians(self.fov_cutoff_deg))
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        idx = np.arange(self.num_rays, dtype=np.float64) + 0.5
        cos_th = 1.0 - (idx / self.num_rays) * (1.0 - cos_cut)
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = golden_angle * idx

        self._local_dirs = np.stack(
            [sin_th * np.cos(phi), sin_th * np.sin(phi), cos_th], axis=1
        )
        thetas_deg = np.degrees(np.arccos(np.clip(cos_th, -1.0, 1.0)))

        # Approximate MLX90614xCC angular sensitivity S(theta) (Datasheet Fig. 30, p. 38)
        # S(0) = 1.0, S(fov_50/2) = 0.5, tapers smoothly near 0 at 30 deg
        half_fov = 0.5 * self.fov_50_deg
        raw_weights = np.exp(-math.log(2.0) * (thetas_deg / half_fov) ** 4)
        self._ray_weights = raw_weights / np.sum(raw_weights)

    def evaluate(
        self,
        sensor_pos: np.ndarray,
        sensor_rot: np.ndarray,
        scene: ThermalScene,
    ) -> FovRadiometryResult:
        """Evaluate FOV fractions, occlusion, dominance, and incoming irradiance.

        Args:
            sensor_pos: (3,) position of thermal_sensor_link in base_link [m].
            sensor_rot: (3, 3) rotation matrix of thermal_sensor_link in base_link
                (column 2 is the +Z optical axis).
            scene: ThermalScene containing static objects and background temp.
        """
        orig = np.asarray(sensor_pos, dtype=np.float64).reshape(3)
        rot = np.asarray(sensor_rot, dtype=np.float64).reshape(3, 3)
        world_dirs = self._local_dirs @ rot.T

        objs: List[ThermalObject] = scene.objects
        n_objs = len(objs)
        if n_objs == 0:
            return FovRadiometryResult(
                fov_valid=False,
                irradiance_w_m2=float('nan'),
                target_id='',
                dominance=0.0,
                background_fraction=1.0,
                object_weights={},
                min_hit_distance=float('inf'),
            )

        t_all = np.full((self.num_rays, n_objs), np.inf, dtype=np.float64)
        for j, obj in enumerate(objs):
            g = obj.geom
            if g.shape == 'cylinder':
                t_all[:, j] = _ray_cylinder_intersect(
                    orig, world_dirs, g.x, g.y, g.z_min, g.z_max, g.radius
                )
            elif g.shape == 'box':
                bmin = np.array([g.x - 0.5 * g.sx, g.y - 0.5 * g.sy, g.z_min])
                bmax = np.array([g.x + 0.5 * g.sx, g.y + 0.5 * g.sy, g.z_max])
                t_all[:, j] = _ray_box_intersect(orig, world_dirs, bmin, bmax)

        # Apply d_max detection range cutoff per ray (no empirical w(d) or d0)
        t_all = np.where(t_all <= self.d_max, t_all, np.inf)

        # Nearest hit per ray handles multi-object occlusion automatically
        min_t = np.min(t_all, axis=1)
        valid_hit = np.isfinite(min_t)
        hit_idx = np.where(valid_hit, np.argmin(t_all, axis=1), -1)

        f = np.zeros(n_objs, dtype=np.float64)
        for j in range(n_objs):
            f[j] = float(np.sum(self._ray_weights[hit_idx == j]))

        total_obj_f = float(np.sum(f))
        f_bg = max(0.0, 1.0 - total_obj_f)
        obj_weights = {objs[j].obj_id: float(f[j]) for j in range(n_objs)}

        if total_obj_f <= 0.0:
            return FovRadiometryResult(
                fov_valid=False,
                irradiance_w_m2=float('nan'),
                target_id='',
                dominance=0.0,
                background_fraction=1.0,
                object_weights=obj_weights,
                min_hit_distance=float('inf'),
            )

        # Reflection-corrected Stefan-Boltzmann incoming irradiance (W/m^2)
        t_bg4 = scene.background_temperature_k ** 4
        sum_fe_t4 = 0.0
        sum_fe = 0.0
        for j, obj in enumerate(objs):
            if f[j] > 0.0:
                fe = f[j] * obj.emissivity
                sum_fe += fe
                sum_fe_t4 += fe * (obj.temperature_k ** 4)

        irradiance = SIGMA_SB * (sum_fe_t4 + (1.0 - sum_fe) * t_bg4)

        dom_idx = int(np.argmax(f))
        dominance = float(f[dom_idx])
        target_id = (
            objs[dom_idx].obj_id
            if dominance >= self.dominance_threshold
            else 'mixed'
        )
        min_hit_dist = float(np.min(min_t[valid_hit]))

        return FovRadiometryResult(
            fov_valid=True,
            irradiance_w_m2=float(irradiance),
            target_id=target_id,
            dominance=dominance,
            background_fraction=f_bg,
            object_weights=obj_weights,
            min_hit_distance=min_hit_dist,
        )
