"""Modular hardware components representing physical microscope parameters."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ObjectiveLens:
    """Represents the optical objective lens."""
    na: float = 0.1
    magnification: float = 10.0




@dataclass(frozen=True)
class LEDMatrix:
    """Represents the 3D spatial LED array source."""
    rows: int = 7
    cols: int = 7
    pitch: float = 4e-3    # Distance between LED centers (4 mm)
    height: float = 90e-3   # Distance to sample plane (90 mm)
    wavelength: float = 532e-9  # 532 nm (Green LED)

    @property
    def num_leds(self) -> int:
        """Total count of LEDs in the array."""
        return self.rows * self.cols
        
    @property
    def k0(self) -> float:
        """Calculates wavevector magnitude in vacuum."""
        return 2.0 * np.pi / self.wavelength

@dataclass(frozen=True)
class CameraSensor:
    """Represents CMOS/CCD digital sensor specifications including physics-based sampling."""

    pixel_pitch: float = 6.5e-6  # Physical distance between pixel centers (m)
    fill_factor: float = 0.85    # Active area fraction (0.85 = 85% with microlenses)
    noise_std: float = 0.005     # Read/thermal noise standard deviation

    @property
    def active_pixel_size(self) -> float:
        """Physical width of the light-sensitive active area."""
        return self.pixel_pitch * np.sqrt(self.fill_factor)

    @property
    def pixel_size(self) -> float:
        """Backward compatibility alias for pixel pitch."""
        return self.pixel_pitch