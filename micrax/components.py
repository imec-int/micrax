"""Modular hardware components representing physical microscope parameters."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union
import numpy as np


@dataclass(frozen=True)
class ObjectiveLens:
    """Represents the optical objective lens."""

    na: float = 0.1
    magnification: float = 10.0


@dataclass(frozen=True)
class LEDMatrix:
    """Represents the 3D spatial LED array source (uniform grid or custom coordinates)."""

    rows: int = 7
    cols: int = 7
    pitch: float = 4e-3       # Distance between LED centers (4 mm)
    height: float = 90e-3     # Distance to sample plane (90 mm)
    wavelength: float = 532e-9  # 532 nm (Green LED)
    positions: Optional[Tuple[Tuple[float, float, float], ...]] = None

    def __post_init__(self) -> None:
        """Validates parameters and freezes custom coordinates into hashable float tuples."""
        if self.positions is not None:
            coords_arr = np.asarray(self.positions, dtype=float)
            if coords_arr.ndim != 2 or coords_arr.shape[0] == 0 or coords_arr.shape[1] != 3:
                raise ValueError(
                    f"'positions' must be a non-empty sequence of (x, y, z) coordinates, "
                    f"got shape {coords_arr.shape}."
                )
            frozen_positions = tuple(
                (float(x), float(y), float(z)) for x, y, z in coords_arr
            )
            object.__setattr__(self, "positions", frozen_positions)
        else:
            if self.rows <= 0 or self.cols <= 0:
                raise ValueError("'rows' and 'cols' must be positive integers.")

    @classmethod
    def from_coordinates(
        cls,
        coordinates: Union[Sequence[Sequence[float]], np.ndarray],
        wavelength: float = 532e-9,
        default_height: Optional[float] = None,
    ) -> "LEDMatrix":
        """Creates an LEDMatrix from explicit 2D (x, y) or 3D (x, y, z) LED coordinates.

        Args:
            coordinates: Array-like of shape (N, 3) in meters, or (N, 2) if default_height is set.
            wavelength: Illumination wavelength in meters.
            default_height: Z-plane height in meters used when coordinates have shape (N, 2).

        Returns:
            LEDMatrix instance with immutable 3D positions.
        """
        coords_arr = np.asarray(coordinates, dtype=float)
        if coords_arr.ndim != 2 or coords_arr.shape[0] == 0:
            raise ValueError(
                f"Expected a non-empty 2D array of coordinates, got shape {coords_arr.shape}."
            )

        if coords_arr.shape[1] == 2:
            if default_height is None:
                raise ValueError(
                    "'default_height' must be provided when passing 2D (x, y) coordinates."
                )
            z_col = np.full((coords_arr.shape[0], 1), float(default_height), dtype=float)
            coords_arr = np.hstack((coords_arr, z_col))
        elif coords_arr.shape[1] != 3:
            raise ValueError(
                f"Coordinates must have 2 (x, y) or 3 (x, y, z) columns, got {coords_arr.shape[1]}."
            )

        frozen_positions = tuple(
            (float(x), float(y), float(z)) for x, y, z in coords_arr
        )
        mean_height = float(np.mean(coords_arr[:, 2]))

        return cls(
            rows=len(frozen_positions),
            cols=1,
            pitch=0.0,
            height=mean_height,
            wavelength=wavelength,
            positions=frozen_positions,
        )

    @property
    def is_custom(self) -> bool:
        """Whether the LED source uses explicit coordinates instead of a uniform grid."""
        return self.positions is not None

    @property
    def num_leds(self) -> int:
        """Total count of LEDs in the array."""
        if self.positions is not None:
            return len(self.positions)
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