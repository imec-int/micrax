"""Geometry module for calculating 3D LED positions and illumination wavevectors."""

from typing import Tuple
import jax.numpy as jnp
import numpy as np

from .config import FPMConfig


def compute_led_positions(config: FPMConfig) -> np.ndarray:
    """Computes the 3D spatial coordinates (x, y, z) for each LED in the matrix.

    If explicit `led_positions` are provided in `config`, they are returned directly.
    Otherwise, a uniform rectangular grid centered at (0, 0, config.led_height) is generated.

    Args:
        config: System configuration dataclass instance.

    Returns:
        led_positions: NumPy array of shape (num_leds, 3) containing 3D (x, y, z) coordinates.
    """
    if config.led_positions is not None:
        return np.asarray(config.led_positions, dtype=np.float64)

    # Create row and column index grids centered around zero
    row_indices = np.arange(config.led_rows) - (config.led_rows - 1) / 2.0
    col_indices = np.arange(config.led_cols) - (config.led_cols - 1) / 2.0

    # Meshgrid of physical (x, y) coordinates for each LED position
    x_grid, y_grid = np.meshgrid(
        col_indices * config.led_gap,
        row_indices * config.led_gap,
        indexing="xy",
    )

    x_flat = x_grid.flatten()
    y_flat = y_grid.flatten()
    z_flat = np.full_like(x_flat, config.led_height)

    return np.column_stack((x_flat, y_flat, z_flat))


def compute_wavevectors(config: FPMConfig) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Calculates spatial illumination wavevectors (k_x, k_y) for all LEDs.

    For an LED located at (x_i, y_i, z_i), the illumination vector directed
    toward the origin (0, 0, 0) yields spatial directional sines:
        sin_theta_x = -x_i / sqrt(x_i^2 + y_i^2 + z_i^2)
        sin_theta_y = -y_i / sqrt(x_i^2 + y_i^2 + z_i^2)

    Wavevectors are obtained by scaling by k0 = 2*pi / wavelength:
        k_x = k0 * sin_theta_x
        k_y = k0 * sin_theta_y

    Args:
        config: System configuration dataclass instance.

    Returns:
        k_x: JAX array of shape (num_leds,) with x-component wavevectors.
        k_y: JAX array of shape (num_leds,) with y-component wavevectors.
    """
    positions = compute_led_positions(config)

    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]

    # Distance from each LED to the center of the sample
    distances = np.sqrt(x**2 + y**2 + z**2)

    # Directional sines of illumination angles
    sin_theta_x = -x / distances
    sin_theta_y = -y / distances

    # Compute spatial wavevectors
    k_x = config.k0 * sin_theta_x
    k_y = config.k0 * sin_theta_y

    return jnp.array(k_x, dtype=jnp.float32), jnp.array(k_y, dtype=jnp.float32)