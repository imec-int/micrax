"""Modular hardware components representing physical microscope parameters."""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np


@dataclass(frozen=True)
class ObjectiveLens:
    """Represents the optical objective lens."""

    na: float = 0.1
    magnification: float = 10.0


@dataclass(frozen=True)
class LEDMatrix:
    """Represents the 3D spatial LED array source (uniform grid, concentric rings, or custom coordinates)."""

    rows: int = 7
    cols: int = 7
    pitch: float = 4e-3         # Distance between LED centers (4 mm)
    height: float = 90e-3       # Distance to sample plane (90 mm)
    wavelength: float = 532e-9  # 532 nm (Green LED)
    positions: Optional[Tuple[Tuple[float, float, float], ...]] = None
    ring_specs: Optional[Tuple[Tuple[int, str, float, float], ...]] = None
    include_center: bool = False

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

        if self.ring_specs is not None:
            frozen_rings = tuple(
                (int(count), str(mode), float(val), float(angle))
                for count, mode, val, angle in self.ring_specs
            )
            object.__setattr__(self, "ring_specs", frozen_rings)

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

    @classmethod
    def from_rings(
        cls,
        rings: Sequence[Union[Mapping[str, Any], Tuple[int, float], Tuple[int, float, float]]],
        height: float = 90e-3,
        wavelength: float = 532e-9,
        include_center: bool = False,
    ) -> "LEDMatrix":
        """Creates a planar concentric multi-ring LED array at constant height z.

        Each item in `rings` can be:
          - A dict with `'num_leds'` and either `'radius'` (meters) or `'na_illum'` (dimensionless),
            plus an optional `'start_angle'` (radians, default 0.0).
          - A tuple `(num_leds, radius)` or `(num_leds, radius, start_angle)`.

        Args:
            rings: Sequence of ring definitions ordered from inner to outer ring.
            height: Distance from the LED plane to the sample in meters.
            wavelength: Illumination wavelength in meters.
            include_center: If True, prepends an on-axis LED at (0, 0, height).

        Returns:
            LEDMatrix instance with populated 3D positions and preserved ring metadata.
        """
        if height <= 0.0:
            raise ValueError("'height' must be positive.")
        if not rings and not include_center:
            raise ValueError("Must provide at least one ring or set 'include_center=True'.")

        coords: List[Tuple[float, float, float]] = []
        if include_center:
            coords.append((0.0, 0.0, float(height)))

        parsed_specs: List[Tuple[int, str, float, float]] = []

        for item in rings:
            if isinstance(item, Mapping):
                if "num_leds" not in item:
                    raise ValueError("Each ring dictionary must contain 'num_leds'.")
                count = int(item["num_leds"])
                has_radius = "radius" in item and item["radius"] is not None
                has_na = "na_illum" in item and item["na_illum"] is not None

                if has_radius == has_na:
                    raise ValueError(
                        "Each ring dictionary must specify exactly one of 'radius' or 'na_illum'."
                    )

                start_angle = float(item.get("start_angle", 0.0))

                if has_radius:
                    radius = float(item["radius"])
                    if radius < 0.0:
                        raise ValueError("'radius' must be non-negative.")
                    mode = "radius"
                    spec_val = radius
                else:
                    na_illum = float(item["na_illum"])
                    if not (0.0 <= na_illum < 1.0):
                        raise ValueError(
                            f"'na_illum' must be in [0.0, 1.0), got {na_illum}."
                        )
                    radius = float(height * np.tan(np.arcsin(na_illum)))
                    mode = "na_illum"
                    spec_val = na_illum
            elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
                count = int(item[0])
                radius = float(item[1])
                start_angle = float(item[2]) if len(item) == 3 else 0.0
                if radius < 0.0:
                    raise ValueError("'radius' must be non-negative.")
                mode = "radius"
                spec_val = radius
            else:
                raise ValueError(
                    "Ring entries must be dicts or (num_leds, radius[, start_angle]) tuples."
                )

            if count <= 0:
                raise ValueError("'num_leds' in each ring must be a positive integer.")
            if radius == 0.0 and count > 1:
                raise ValueError("A zero-radius ring can only contain 1 central LED.")

            parsed_specs.append((count, mode, spec_val, start_angle))

            if radius == 0.0:
                coords.append((0.0, 0.0, float(height)))
            else:
                angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + start_angle
                for angle in angles:
                    x = float(radius * np.cos(angle))
                    y = float(radius * np.sin(angle))
                    coords.append((x, y, float(height)))

        frozen_positions = tuple(coords)
        return cls(
            rows=len(frozen_positions),
            cols=1,
            pitch=0.0,
            height=float(height),
            wavelength=wavelength,
            positions=frozen_positions,
            ring_specs=tuple(parsed_specs),
            include_center=bool(include_center),
        )

    @classmethod
    def from_ring(
        cls,
        num_leds: int,
        radius: float,
        height: float = 90e-3,
        wavelength: float = 532e-9,
        include_center: bool = True,
        start_angle: float = 0.0,
    ) -> "LEDMatrix":
        """Creates a planar single-ring LED array at constant height z.

        Args:
            num_leds: Number of LEDs distributed along the ring circumference.
            radius: Ring radius in meters.
            height: Distance from the LED plane to the sample in meters.
            wavelength: Illumination wavelength in meters.
            include_center: If True, prepends an on-axis LED at (0, 0, height).
            start_angle: Angular offset in radians for the first LED on the ring.

        Returns:
            LEDMatrix configured with circular ring coordinates.
        """
        if radius <= 0.0:
            raise ValueError("'radius' must be positive.")

        return cls.from_rings(
            rings=[{"num_leds": num_leds, "radius": radius, "start_angle": start_angle}],
            height=height,
            wavelength=wavelength,
            include_center=include_center,
        )

    @classmethod
    def from_dome(
        cls,
        rings: Sequence[Tuple[int, float]],
        radius: float = 90e-3,
        wavelength: float = 532e-9,
        include_apex: bool = True,
    ) -> "LEDMatrix":
        """Creates a 3D hemispherical dome LED array centered on the sample origin.

        Args:
            rings: Sequence of (num_leds, zenith_angle_deg) pairs defining concentric rings.
                   Zenith angle is measured from the optical axis z (0 < angle < 90 deg).
            radius: Dome sphere radius in meters.
            wavelength: Illumination wavelength in meters.
            include_apex: If True, prepends an on-axis LED at the dome apex (0, 0, radius).

        Returns:
            LEDMatrix configured with 3D spherical dome coordinates.
        """
        if radius <= 0.0:
            raise ValueError("'radius' must be positive.")
        if not rings and not include_apex:
            raise ValueError("Dome must contain at least one ring or include the apex LED.")

        coords: List[Tuple[float, float, float]] = []
        if include_apex:
            coords.append((0.0, 0.0, float(radius)))

        for count, zenith_deg in rings:
            if count <= 0:
                raise ValueError("Each ring must have a positive LED count.")
            if not (0.0 < zenith_deg < 90.0):
                raise ValueError(
                    f"Zenith angle must be strictly between 0 and 90 degrees, got {zenith_deg}."
                )
            theta = np.deg2rad(zenith_deg)
            r_xy = radius * np.sin(theta)
            z = float(radius * np.cos(theta))
            azimuths = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
            for phi in azimuths:
                coords.append((float(r_xy * np.cos(phi)), float(r_xy * np.sin(phi)), z))

        return cls.from_coordinates(coords, wavelength=wavelength)

    @property
    def is_custom(self) -> bool:
        """Whether the LED source uses explicit coordinates instead of a uniform grid."""
        return self.positions is not None

    @property
    def is_ring_based(self) -> bool:
        """Whether the LED source was constructed from concentric ring specifications."""
        return self.ring_specs is not None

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