"""Phase retrieval and high-resolution reconstruction module using the ePIE algorithm."""

from typing import Tuple
import jax
import jax.numpy as jnp

from .config import FPMConfig
from .geometry import compute_wavevectors
from .optics import build_pupil


@jax.jit(static_argnames=("config", "num_iters"))
def reconstruct_epie(
    images_lr: jnp.ndarray,
    config: FPMConfig,
    num_iters: int = 15,
    alpha: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Reconstructs a high-resolution complex object from a low-resolution FPM stack.

    Args:
        images_lr: Stack of LR intensity images of shape (num_leds, H_lr, W_lr).
        config: System configuration dataclass instance.
        num_iters: Number of full iterative solver epochs.
        alpha: Step size parameter for object spectrum update (typically 1.0).

    Returns:
        amplitude_hr: Reconstructed surface amplitude reflectivity (H_hr, W_hr).
        height_hr: Reconstructed surface physical topography in meters (H_hr, W_hr).
    """
    images_lr = jnp.asarray(images_lr, dtype=jnp.float32)
    _, H_lr, W_lr = images_lr.shape
    H_hr = H_lr * config.sr_factor
    W_hr = W_lr * config.sr_factor
    dx_hr = config.pixel_size_hr

    # Compute illumination wavevectors and spatial frequency grids
    k_x, k_y = compute_wavevectors(config)
    fx = jnp.fft.fftfreq(W_hr, d=dx_hr)
    fy = jnp.fft.fftfreq(H_hr, d=dx_hr)
    dfx = fx[1] - fx[0]
    dfy = fy[1] - fy[0]

    # Initialize high-resolution spectrum with the central low-resolution average
    mean_intensity = jnp.mean(images_lr, axis=0)
    mean_amplitude = jnp.sqrt(jnp.maximum(mean_intensity, 0.0))

    obj_spectrum = jnp.zeros((H_hr, W_hr), dtype=jnp.complex64)
    crop_y = (H_hr - H_lr) // 2
    crop_x = (W_hr - W_lr) // 2

    # Place initial low-pass spectrum in the Fourier center
    obj_spectrum = obj_spectrum.at[
        crop_y : crop_y + H_lr, crop_x : crop_x + W_lr
    ].set(jnp.fft.fftshift(jnp.fft.fft2(mean_amplitude)))
    obj_spectrum = jnp.fft.ifftshift(obj_spectrum)

    # Objective pupil mask
    pupil = build_pupil((H_hr, W_hr), dx_hr, config.na, config.wavelength)
    pupil_max = jnp.max(jnp.abs(pupil)) ** 2

    def step_led(
        spectrum: jnp.ndarray,
        led_data: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[jnp.ndarray, None]:
        img_lr, kx, ky = led_data

        # 1. Frequency shift offsets corresponding to LED illumination angle
        shift_x = jnp.round(kx / (2.0 * jnp.pi * dfx)).astype(jnp.int32)
        shift_y = jnp.round(ky / (2.0 * jnp.pi * dfy)).astype(jnp.int32)

        # Shift spectrum to extract pupil passband
        shifted_spectrum = jnp.roll(spectrum, shift=(shift_y, shift_x), axis=(0, 1))
        filtered_spectrum = shifted_spectrum * pupil

        # Crop central low-frequency region
        lr_spec_shifted = jnp.fft.fftshift(filtered_spectrum)[
            crop_y : crop_y + H_lr, crop_x : crop_x + W_lr
        ]
        lr_spec = jnp.fft.ifftshift(lr_spec_shifted)

        # 2. Propagate to sensor plane
        field_lr = jnp.fft.ifft2(lr_spec)

        # 3. Fourier magnitude replacement (camera intensity constraint)
        measured_amp = jnp.sqrt(jnp.maximum(img_lr, 0.0))
        computed_phase = jnp.angle(field_lr)
        updated_field_lr = measured_amp * jnp.exp(1j * computed_phase)

        # 4. Propagate updated field back to Fourier space and pad to HR grid
        updated_lr_spec = jnp.fft.fft2(updated_field_lr)
        updated_filtered_shifted = jnp.zeros((H_hr, W_hr), dtype=jnp.complex64).at[
            crop_y : crop_y + H_lr, crop_x : crop_x + W_lr
        ].set(jnp.fft.fftshift(updated_lr_spec))
        updated_filtered = jnp.fft.ifftshift(updated_filtered_shifted)

        # 5. Spectrum update step and unshift back to global Fourier grid
        diff_spectrum = updated_filtered - filtered_spectrum
        update_term = alpha * (jnp.conj(pupil) / (pupil_max + 1e-6)) * diff_spectrum

        shifted_spectrum = shifted_spectrum + update_term
        updated_spectrum = jnp.roll(
            shifted_spectrum, shift=(-shift_y, -shift_x), axis=(0, 1)
        )
        return updated_spectrum, None

    def step_epoch(spectrum: jnp.ndarray, _: None) -> Tuple[jnp.ndarray, None]:
        updated_spectrum, _ = jax.lax.scan(
            step_led, spectrum, (images_lr, k_x, k_y)
        )
        return updated_spectrum, None

    # Run compiled ePIE reconstruction loop
    obj_spectrum, _ = jax.lax.scan(
        step_epoch, obj_spectrum, None, length=num_iters
    )

    # Convert final Fourier spectrum back to spatial domain complex object
    obj_hr = jnp.fft.ifft2(obj_spectrum)
    amplitude_hr = jnp.abs(obj_hr)
    phase_hr = jnp.angle(obj_hr)

    # Convert phase back to physical surface height: h = (lambda / 4pi) * phi
    height_hr = (config.wavelength / (4.0 * jnp.pi)) * phase_hr

    return amplitude_hr, height_hr