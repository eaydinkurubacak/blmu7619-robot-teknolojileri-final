"""Simplified MLX90614ACC thermopile transduction, noise, and inverse model.

Follows Datasheet Rev. 021 Section 4.1.8 (p. 29):
    V_IR = A * (T_rad^4 - T_die^4)
    V_measured = V_IR + eta_V,  eta_V ~ N(0, sigma_V^2)
    T_measured = (T_die^4 + V_measured / (eps_set * A))^(1/4)

Single-sample variance is propagated analytically via first-order derivative:
    sigma_T^2 = [ sigma_V / (4 * eps_set * A * T_measured^3) ]^2
"""

from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

from kitchenassist5_gazebo.fov_radiometry import SIGMA_SB


@dataclass(frozen=True)
class ThermopileMeasurement:
    """Final thermopile output mapped directly to ThermalMeasurement.msg."""
    temperature_c: float
    variance: float
    valid: bool
    target_id: str
    dominance: float
    v_ir: float = float('nan')
    v_measured: float = float('nan')


class ThermopileModel:
    """Thermopile electrical transduction and FIR-512 voltage noise model."""

    def __init__(
        self,
        die_temperature_c: float = 25.0,
        emissivity_setting: float = 1.0,
        sensitivity_a: float = 1.0e-14,
        voltage_noise_stddev: float = 2.70e-7,
        temp_min_c: float = -70.0,
        temp_max_c: float = 380.0,
        rng: Optional[np.random.Generator] = None,
    ):
        if sensitivity_a <= 0.0:
            raise ValueError("sensitivity_a must be positive.")
        if not (0.1 <= emissivity_setting <= 1.0):
            raise ValueError("emissivity_setting must lie in [0.1, 1.0].")
        if voltage_noise_stddev < 0.0:
            raise ValueError("voltage_noise_stddev must be non-negative.")

        self.die_temperature_c = float(die_temperature_c)
        self.die_temperature_k = self.die_temperature_c + 273.15
        self.t_die4 = self.die_temperature_k ** 4
        self.emissivity_setting = float(emissivity_setting)
        self.sensitivity_a = float(sensitivity_a)
        self.voltage_noise_stddev = float(voltage_noise_stddev)
        self.temp_min_c = float(temp_min_c)
        self.temp_max_c = float(temp_max_c)
        self._rng = rng if rng is not None else np.random.default_rng()

    @staticmethod
    def _invalid() -> ThermopileMeasurement:
        return ThermopileMeasurement(
            temperature_c=float('nan'),
            variance=-1.0,
            valid=False,
            target_id='',
            dominance=0.0,
            v_ir=float('nan'),
            v_measured=float('nan'),
        )

    def measure(
        self,
        irradiance_w_m2: float,
        fov_valid: bool,
        target_id: str,
        dominance: float,
        add_noise: bool = True,
    ) -> ThermopileMeasurement:
        """Convert incoming irradiance (W/m^2) into a noisy temperature measurement."""
        if (
            not fov_valid
            or not math.isfinite(irradiance_w_m2)
            or irradiance_w_m2 < 0.0
        ):
            return self._invalid()

        t_rad4 = irradiance_w_m2 / SIGMA_SB
        v_ir = self.sensitivity_a * (t_rad4 - self.t_die4)

        if add_noise and self.voltage_noise_stddev > 0.0:
            noise_v = float(self._rng.normal(0.0, self.voltage_noise_stddev))
        else:
            noise_v = 0.0
        v_measured = v_ir + noise_v

        radicand = self.t_die4 + v_measured / (self.emissivity_setting * self.sensitivity_a)
        if not math.isfinite(radicand) or radicand <= 0.0:
            return self._invalid()

        t_measured_k = radicand ** 0.25
        t_c = t_measured_k - 273.15
        if not math.isfinite(t_c) or t_c < self.temp_min_c or t_c > self.temp_max_c:
            return self._invalid()

        # First-order analytical error propagation for single-sample temperature variance
        denom = 4.0 * self.emissivity_setting * self.sensitivity_a * (t_measured_k ** 3)
        sigma_t = self.voltage_noise_stddev / denom
        variance = sigma_t * sigma_t

        return ThermopileMeasurement(
            temperature_c=float(t_c),
            variance=float(variance),
            valid=True,
            target_id=target_id,
            dominance=float(dominance),
            v_ir=float(v_ir),
            v_measured=float(v_measured),
        )
