"""Configuration bridge dataclass linking OO components with JAX functions."""

from dataclasses import dataclass
import numpy as np

from .components import CameraSensor, LEDMatrix, ObjectiveLens


@dataclass(frozen=True)
class FPMConfig:
    """Immutable system configuration parameters container for JAX compilation."""
    na: float = 0.1
    wavelength: float = 532e-9
    pixel_size_lr: float = 6.5e-6
    sr_factor: int = 4
    led_rows: int = 7
    led_cols: int = 7
    led_gap: float = 4e-3
    led_height: float = 90e-3
    noise_std: float = 0.005

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / self.wavelength

    @property
    def pixel_size_hr(self) -> float:
        return self.pixel_size_lr / self.sr_factor

    @property
    def num_leds(self) -> int:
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
        return cls(
            na=lens.na,
            wavelength=lens.wavelength,
            pixel_size_lr=sensor.pixel_size,
            sr_factor=sr_factor,
            led_rows=source.rows,
            led_cols=source.cols,
            led_gap=source.pitch,
            led_height=source.height,
            noise_std=sensor.noise_std,
        )