"""Configuration bridge dataclass linking OO components with JAX functions."""

from dataclasses import dataclass
import numpy as np

from .components import CameraSensor, LEDMatrix, ObjectiveLens


@dataclass(frozen=True)
class FPMConfig:
    """Immutable system configuration parameters container for JAX compilation."""
    na: float = 0.12
    wavelength: float = 532e-9
    pixel_size_lr: float = 0.65e-6  # Effective pixel size at object plane
    sr_factor: int = 4
    led_rows: int = 7
    led_cols: int = 7
    led_gap: float = 4e-3
    led_height: float = 90e-3
    noise_std: float = 0.005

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
        return self.led_rows * self.led_cols

    @classmethod
    def from_components(
        cls,
        lens: ObjectiveLens,
        source: LEDMatrix,
        sensor: CameraSensor,
        sr_factor: int = 4,
    ) -> "FPMConfig":
        """Factory method to generate FPMConfig from OO hardware component objects.

        Correctly scales sensor physical pixel size using objective magnification.
        """
        # Pixel pitch at the sample surface = Sensor physical pixel / Magnification
        effective_pixel_size_lr = sensor.pixel_size / lens.magnification

        return cls(
            na=lens.na,
            wavelength=lens.wavelength,
            pixel_size_lr=effective_pixel_size_lr,
            sr_factor=sr_factor,
            led_rows=source.rows,
            led_cols=source.cols,
            led_gap=source.pitch,
            led_height=source.height,
            noise_std=sensor.noise_std,
        )