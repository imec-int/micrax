"""Optics module containing pure JAX functions for FPM forward physical model."""

from typing import Tuple
import jax
import jax.numpy as jnp

from .config import FPMConfig


def build_pupil(shape_hr: Tuple[int, int], dx_hr: float, na: float, wavelength: float) -> jnp.ndarray:
    """Generates the circular objective lens pupil function in Fourier space.

    Args:
        shape_hr: Spatial grid resolution (H_hr, W_hr) of the high-resolution object.
        dx_hr: High-resolution physical pixel size in meters.
        na: Numerical Aperture of the objective lens.
        wavelength: Illumination wavelength in meters.

    Returns:
        pupil: Binary JAX array of shape (H_hr, W_hr) with 1.0 inside passband and 0.0 outside.
    """
    ny, nx = shape_hr
    fx = jnp.fft.fftfreq(nx, d=dx_hr)
    fy = jnp.fft.fftfreq(ny, d=dx_hr)
    FX, FY = jnp.meshgrid(fx, fy)

    k_cutoff = na * (2.0 * jnp.pi / wavelength)
    freq_radius = 2.0 * jnp.pi * jnp.sqrt(FX**2 + FY**2)

    return (freq_radius <= k_cutoff).astype(jnp.float32)


def simulate_single_led(
    kx: float,
    ky: float,
    obj_complex: jnp.ndarray,
    X_grid: jnp.ndarray,
    Y_grid: jnp.ndarray,
    pupil: jnp.ndarray,
    H_lr: int,
    W_lr: int,
) -> jnp.ndarray:
    """Simulates the low-resolution intensity image captured on the sensor for ONE LED.

    Args:
        kx: Spatial wavevector x-component for the LED.
        ky: Spatial wavevector y-component for the LED.
        obj_complex: Complex surface field array of shape (H_hr, W_hr).
        X_grid: Spatial x-coordinate grid array of shape (H_hr, W_hr).
        Y_grid: Spatial y-coordinate grid array of shape (H_hr, W_hr).
        pupil: Circular objective pupil mask array of shape (H_hr, W_hr).
        H_lr: Low-resolution image height in pixels.
        W_lr: Low-resolution image width in pixels.

    Returns:
        intensity: Low-resolution 2D image array of shape (H_lr, W_lr).
    """
    H_hr, W_hr = obj_complex.shape

    # 1. Tilted illumination represented as a real-space spatial phase ramp
    illumination_phase = kx * X_grid + ky * Y_grid
    obj_illuminated = obj_complex * jnp.exp(1j * illumination_phase)

    # 2. Fourier transform of illuminated object field
    spectrum = jnp.fft.fft2(obj_illuminated)

    # 3. Low-pass filtering through objective lens pupil
    filtered_spectrum = spectrum * pupil

    # 4. Crop central low-frequency region corresponding to sensor LR resolution
    spectrum_shifted = jnp.fft.fftshift(filtered_spectrum)

    crop_y_start = (H_hr - H_lr) // 2
    crop_x_start = (W_hr - W_lr) // 2

    lr_spectrum_shifted = spectrum_shifted[
        crop_y_start : crop_y_start + H_lr,
        crop_x_start : crop_x_start + W_lr,
    ]
    lr_spectrum = jnp.fft.ifftshift(lr_spectrum_shifted)

    # 5. Inverse Fourier transform to camera sensor plane
    field_lr = jnp.fft.ifft2(lr_spectrum)

    # 6. Intensity measurement on sensor pixels
    return jnp.abs(field_lr) ** 2


@jax.jit(static_argnames=("config",))
def fpm_forward_pass(
    reflectivity: jnp.ndarray,
    height_map: jnp.ndarray,
    k_x: jnp.ndarray,
    k_y: jnp.ndarray,
    config: FPMConfig,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pure JIT-compiled function performing fully vectorised FPM forward simulation.

    Args:
        reflectivity: 2D array (H_hr, W_hr) of surface amplitude reflectivities in [0, 1].
        height_map: 2D array (H_hr, W_hr) of physical surface elevations in meters.
        k_x: 1D array of shape (num_leds,) with x-wavevectors.
        k_y: 1D array of shape (num_leds,) with y-wavevectors.
        config: System configuration instance.

    Returns:
        images_lr: Stack of LR intensity images, shape (num_leds, H_lr, W_lr).
        obj_complex: High-resolution complex object ground truth, shape (H_hr, W_hr).
    """
    H_hr, W_hr = reflectivity.shape
    H_lr = H_hr // config.sr_factor
    W_lr = W_hr // config.sr_factor
    dx_hr = config.pixel_size_hr

    # Create real-space coordinate mesh grid
    x = (jnp.arange(W_hr) - W_hr // 2) * dx_hr
    y = (jnp.arange(H_hr) - H_hr // 2) * dx_hr
    X_grid, Y_grid = jnp.meshgrid(x, y)

    # 1. Reflection complex object: O(x,y) = A(x,y) * exp(i * 4pi/lambda * h(x,y))
    phase = (4.0 * jnp.pi / config.wavelength) * height_map
    obj_complex = reflectivity * jnp.exp(1j * phase)

    # 2. Objective lens pupil
    pupil = build_pupil((H_hr, W_hr), dx_hr, config.na, config.wavelength)

    # 3. Vectorize single LED simulation over all wavevectors (k_x, k_y) simultaneously
    vmapped_sim = jax.vmap(
        lambda kx, ky: simulate_single_led(
            kx, ky, obj_complex, X_grid, Y_grid, pupil, H_lr, W_lr
        ),
        in_axes=(0, 0),
    )

    images_lr = vmapped_sim(k_x, k_y)

    return images_lr, obj_complex