"""Configuration bridge dataclass linking OO components with JAX functions."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from .components import CameraSensor, LEDMatrix, ObjectiveLens


@dataclass(frozen=True)
class FPMConfig:
    """Immutable system configuration parameters container for JAX compilation."""

    na: float = 0.12
    wavelength: float = 532e-9
    pixel_size_lr: float = 0.65e-6  # Effective pixel pitch at object plane
    fill_factor: float = 0.85
    sr_factor: int = 4
    led_rows: int = 7
    led_cols: int = 7
    led_gap: float = 4e-3
    led_height: float = 90e-3
    noise_std: float = 0.005
    led_positions: Optional[Tuple[Tuple[float, float, float], ...]] = None

    def __post_init__(self) -> None:
        """Ensures led_positions is stored as an immutable, hashable tuple for JAX JIT."""
        if self.led_positions is not None:
            coords_arr = np.asarray(self.led_positions, dtype=float)
            if coords_arr.ndim != 2 or coords_arr.shape[0] == 0 or coords_arr.shape[1] != 3:
                raise ValueError(
                    f"'led_positions' must be a non-empty sequence of (x, y, z) coordinates, "
                    f"got shape {coords_arr.shape}."
                )
            frozen_positions = tuple(
                (float(x), float(y), float(z)) for x, y, z in coords_arr
            )
            object.__setattr__(self, "led_positions", frozen_positions)

    @property
    def k0(self) -> float:
        """Calculates wavevector magnitude in vacuum."""
        return 2.0 * np.pi / self.wavelength

    @property
    def pixel_size_hr(self) -> float:
        """High-resolution pixel size at the object plane."""
        return self.pixel_size_lr / self.sr_factor

    @property
    def num_leds(self) -> int:
        """Total count of LEDs in the illumination matrix."""
        if self.led_positions is not None:
            return len(self.led_positions)
        return self.led_rows * self.led_cols

    @classmethod
    def from_components(
        cls,
        lens: ObjectiveLens,
        source: LEDMatrix,
        sensor: CameraSensor,
        sr_factor: int = 4,
    ) -> "FPMConfig":
        """Factory method to generate FPMConfig from OO hardware component objects."""
        effective_pixel_pitch = sensor.pixel_pitch / lens.magnification

        return cls(
            na=lens.na,
            wavelength=source.wavelength,
            pixel_size_lr=effective_pixel_pitch,
            fill_factor=sensor.fill_factor,
            sr_factor=sr_factor,
            led_rows=source.rows,
            led_cols=source.cols,
            led_gap=source.pitch,
            led_height=source.height,
            noise_std=sensor.noise_std,
            led_positions=source.positions,
        )