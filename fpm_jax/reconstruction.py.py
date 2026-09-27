"""Phase retrieval and high-resolution reconstruction module using ePIE algorithm."""

from typing import Tuple
import jax.numpy as jnp
import numpy as np

from .config import FPMConfig
from .geometry import compute_wavevectors
from .optics import build_pupil


def reconstruct_epie(
    images_lr: np.ndarray,
    config: FPMConfig,
    num_iters: int = 15,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstructs high-resolution complex object from low-resolution FPM intensity stack.

    Args:
        images_lr: Stack of LR intensity images of shape (num_leds, H_lr, W_lr).
        config: System configuration dataclass instance.
        num_iters: Number of full iterative solver loops.
        alpha: Step size parameter for object update (typically 1.0).

    Returns:
        amplitude_hr: Reconstructed surface amplitude reflectivity (H_hr, W_hr).
        height_hr: Reconstructed surface physical topography in meters (H_hr, W_hr).
    """
    num_leds, H_lr, W_lr = images_lr.shape
    H_hr = H_lr * config.sr_factor
    W_hr = W_lr * config.sr_factor
    dx_hr = config.pixel_size_hr

    # Compute spatial wavevectors for LED alignment
    k_x, k_y = compute_wavevectors(config)
    k_x_np = np.asarray(k_x)
    k_y_np = np.asarray(k_y)

    # Spatial frequency axis grids
    fx = np.fft.fftfreq(W_hr, d=dx_hr)
    fy = np.fft.fftfreq(H_hr, d=dx_hr)

    # Initialize high-resolution spectrum with central low-resolution average
    mean_intensity = np.mean(images_lr, axis=0)
    mean_amplitude = np.sqrt(np.clip(mean_intensity, a_min=0.0, a_max=None))

    obj_spectrum = np.zeros((H_hr, W_hr), dtype=np.complex64)
    crop_y = (H_hr - H_lr) // 2
    crop_x = (W_hr - W_lr) // 2

    # Place initial low-pass spectrum in the Fourier center
    obj_spectrum[crop_y : crop_y + H_lr, crop_x : crop_x + W_lr] = np.fft.fftshift(
        np.fft.fft2(mean_amplitude)
    )
    obj_spectrum = np.fft.ifftshift(obj_spectrum)

    # Base objective pupil mask
    pupil = np.asarray(build_pupil((H_hr, W_hr), dx_hr, config.na, config.wavelength))
    pupil_max = np.max(np.abs(pupil)) ** 2

    # ePIE Iterative Loop
    for _ in range(num_iters):
        for i in range(num_leds):
            # 1. Frequency shift offsets corresponding to LED angle
            shift_x = int(round(k_x_np[i] / (2.0 * np.pi * (fx[1] - fx[0]))))
            shift_y = int(round(k_y_np[i] / (2.0 * np.pi * (fy[1] - fy[0]))))

            # Shift spectrum to extract pupil passband
            shifted_spectrum = np.roll(obj_spectrum, shift=(shift_y, shift_x), axis=(0, 1))
            filtered_spectrum = shifted_spectrum * pupil

            # Crop central low-frequency region
            lr_spec_shifted = np.fft.fftshift(filtered_spectrum)[
                crop_y : crop_y + H_lr, crop_x : crop_x + W_lr
            ]
            lr_spec = np.fft.ifftshift(lr_spec_shifted)

            # 2. Propagate to sensor plane
            field_lr = np.fft.ifft2(lr_spec)

            # 3. Fourier magnitude replacement (Camera constraint)
            measured_amp = np.sqrt(np.clip(images_lr[i], a_min=0.0, a_max=None))
            computed_phase = np.angle(field_lr)
            updated_field_lr = measured_amp * np.exp(1j * computed_phase)

            # 4. Propagate updated field back to Fourier space
            updated_lr_spec = np.fft.fft2(updated_field_lr)

            # Pad updated spectrum back to HR grid
            updated_filtered = np.zeros((H_hr, W_hr), dtype=np.complex64)
            updated_filtered_shifted = np.zeros((H_hr, W_hr), dtype=np.complex64)
            updated_filtered_shifted[
                crop_y : crop_y + H_lr, crop_x : crop_x + W_lr
            ] = np.fft.fftshift(updated_lr_spec)
            updated_filtered = np.fft.ifftshift(updated_filtered_shifted)

            # 5. Spectrum update step
            diff_spectrum = updated_filtered - filtered_spectrum
            update_term = alpha * (np.conj(pupil) / (pupil_max + 1e-6)) * diff_spectrum

            # Unshift updated region back to global spectrum
            shifted_spectrum += update_term
            obj_spectrum = np.roll(shifted_spectrum, shift=(-shift_y, -shift_x), axis=(0, 1))

    # Convert final Fourier spectrum to spatial domain complex object
    obj_hr = np.fft.ifft2(obj_spectrum)
    amplitude_hr = np.abs(obj_hr)
    phase_hr = np.angle(obj_hr)

    # Convert phase back to physical surface height: h = (lambda / 4pi) * phi
    height_hr = (config.wavelength / (4.0 * np.pi)) * phase_hr

    return amplitude_hr, height_hr