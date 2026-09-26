from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FPMConfig:
    """Configuration dataclass holding all physical and geometric system parameters."""

    # --- Optical Properties ---
    wavelength: float = 532e-9  # Illumination wavelength (532 nm, green)
    na: float = 0.1  # Objective lens numerical aperture
    pixel_size_lr: float = 2.0e-6  # Camera sensor pixel size in meters (2.0 µm)
    sr_factor: int = (
        4  # Super-resolution scaling factor (HR resolution / LR resolution ratio)
    )

    # --- LED Array Geometry ---
    led_rows: int = 7  # Number of LED matrix rows
    led_cols: int = 7  # Number of LED matrix columns
    led_gap: float = 4.0e-3  # Pitch / distance between adjacent LEDs in meters (4.0 mm)
    led_height: float = (
        35.0e-3  # Distance from LED array to sample plane in meters (35.0 mm)
    )

    # --- Camera & Sensor Noise ---
    noise_std: float = 0.01  # Gaussian noise standard deviation

    # --- Derived Physical Properties ---
    @property
    def num_leds(self) -> int:
        """Total number of LEDs in the array."""
        return self.led_rows * self.led_cols

    @property
    def pixel_size_hr(self) -> float:
        """High-resolution pixel size in sample space."""
        return self.pixel_size_lr / self.sr_factor

    @property
    def k0(self) -> float:
        """Central wavevector magnitude (2 * pi / lambda)."""
        return 2.0 * np.pi / self.wavelength

    @property
    def max_k_na(self) -> float:
        """Cutoff spatial frequency in Fourier space defined by the objective NA."""
        return self.k0 * self.na