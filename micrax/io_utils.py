"""Input/Output utilities for processing wafer arrays and exporting HDF5 datasets."""

from typing import Any, Dict, Tuple
import h5py
import jax.numpy as jnp
import numpy as np


def prepare_wafer_inputs(
    reflectivity_map: np.ndarray,
    height_map: np.ndarray,
    target_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensures input arrays match target simulation spatial resolution.

    Args:
        reflectivity_map: 2D array of surface reflectivity in range [0, 1].
        height_map: 2D array of physical height in meters.
        target_shape: Desired spatial resolution tuple (H_hr, W_hr).

    Returns:
        ref_cropped: Cropped or padded reflectivity array of shape target_shape.
        height_cropped: Cropped or padded height array of shape target_shape.
    """
    H_target, W_target = target_shape
    H_in, W_in = reflectivity_map.shape

    if (H_in, W_in) != (H_target, W_target):
        # Center crop input arrays if larger than target shape
        start_y = max(0, (H_in - H_target) // 2)
        start_x = max(0, (W_in - W_target) // 2)

        ref_out = reflectivity_map[start_y : start_y + H_target, start_x : start_x + W_target]
        height_out = height_map[start_y : start_y + H_target, start_x : start_x + W_target]
    else:
        ref_out = reflectivity_map
        height_out = height_map

    return np.asarray(ref_out, dtype=np.float32), np.asarray(height_out, dtype=np.float32)


def save_fpm_dataset_h5(
    file_path: str,
    images_lr: jnp.ndarray,
    ground_truth_complex: jnp.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """Saves simulated FPM data stack and metadata to a compressed HDF5 file.

    Args:
        file_path: Output disk path for the .h5 file.
        images_lr: Low-resolution intensity stack (num_leds, H_lr, W_lr).
        ground_truth_complex: High-resolution complex field ground truth (H_hr, W_hr).
        metadata: Dictionary containing physical simulation parameters.
    """
    # Convert JAX arrays to standard NumPy arrays for HDF5 storage
    lr_np = np.asarray(images_lr, dtype=np.float32)
    gt_amplitude = np.abs(np.asarray(ground_truth_complex))
    gt_phase = np.angle(np.asarray(ground_truth_complex))

    with h5py.File(file_path, "w") as h5f:
        # Create datasets with gzip compression for fast disk I/O
        h5f.create_dataset("images_lr", data=lr_np, compression="gzip", compression_opts=4)
        h5f.create_dataset("gt_amplitude", data=gt_amplitude, compression="gzip", compression_opts=4)
        h5f.create_dataset("gt_phase", data=gt_phase, compression="gzip", compression_opts=4)

        # Store simulation config parameters inside metadata group
        meta_grp = h5f.create_group("metadata")
        for key, value in metadata.items():
            if value is None:
                continue
            if key == "led_positions":
                meta_grp.create_dataset(
                    "led_positions",
                    data=np.asarray(value, dtype=np.float32),
                )
            elif isinstance(value, (list, tuple, np.ndarray, jnp.ndarray)):
                meta_grp.attrs[key] = np.asarray(value)
            else:
                meta_grp.attrs[key] = value