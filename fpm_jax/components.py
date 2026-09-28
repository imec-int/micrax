"""Modular hardware components representing physical microscope parameters."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ObjectiveLens:
    """Represents the optical objective lens."""
    na: float = 0.1
    wavelength: float = 532e-9  # 532 nm (Green LED)
    magnification: float = 10.0

    @property
    def k0(self) -> float:
        """Calculates wavevector magnitude in vacuum."""
        return 2.0 * np.pi / self.wavelength


@dataclass(frozen=True)
class LEDMatrix:
    """Represents the 3D spatial LED array source."""
    rows: int = 7
    cols: int = 7
    pitch: float = 4e-3    # Distance between LED centers (4 mm)
    height: float = 90e-3   # Distance to sample plane (90 mm)

    @property
    def num_leds(self) -> int:
        """Total count of LEDs in the array."""
        return self.rows * self.cols


@dataclass(frozen=True)
class CameraSensor:
    """Represents the CMOS/CCD digital sensor specifications."""
    pixel_size: float = 6.5e-6  # Low-resolution sensor pixel pitch (6.5 um)
    noise_std: float = 0.005    # Gaussian read/thermal noise standard deviation