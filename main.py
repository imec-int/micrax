"""Integration test script utilizing the new Object-Oriented FPMMicroscope API."""

import os
import time
import matplotlib.pyplot as plt
import numpy as np

from fpm_jax import (
    CameraSensor,
    FPMMicroscope,
    LEDMatrix,
    ObjectiveLens,
    save_fpm_dataset_h5,
)


def generate_synthetic_wafer(size: int = 512):
    """Generates synthetic semiconductor pattern (Reflectivity & Height)."""
    x = np.linspace(-10e-6, 10e-6, size)
    X, Y = np.meshgrid(x, x)

    reflectivity = ((np.sin(X * 1e6) > 0) & (np.sin(Y * 1e6) > 0)).astype(np.float32) * 0.7 + 0.2
    height_map = np.where(reflectivity > 0.5, 100e-9, 0.0).astype(np.float32)

    return reflectivity, height_map


def main():
    print("=== Starting OO FPMMicroscope Simulation Pipeline ===")

    # 1. Custom Object-Oriented Microscope Setup
    lens = ObjectiveLens(na=0.12, wavelength=532e-9)
    source = LEDMatrix(rows=7, cols=7, pitch=4e-3, height=90e-3)
    sensor = CameraSensor(pixel_size=6.5e-6, noise_std=0.005)

    microscope = FPMMicroscope(lens=lens, source=source, sensor=sensor, sr_factor=4)

    # Save physical setup to JSON
    json_path = "custom_microscope.json"
    microscope.save_config(json_path)
    print(f"Saved microscope hardware spec to JSON: '{json_path}'")

    print(f"Microscope: {microscope.source.num_leds} LEDs | NA = {microscope.lens.na} | Wavelength = {microscope.lens.wavelength*1e9:.1f} nm")

    # 2. Generate Input Surface
    reflectivity_gt, height_gt = generate_synthetic_wafer(size=512)

    # 3. Simulate Capture
    print("Executing capture simulation with JAX GPU acceleration...")
    t0 = time.time()
    images_lr, ground_truth_complex = microscope.capture(reflectivity_gt, height_gt, seed=42)
    t_exec = (time.time() - t0) * 1000
    print(f"Capture completed in {t_exec:.2f} ms | Output stack shape: {images_lr.shape}")

    # 4. Save Dataset to HDF5
    output_h5 = "fpm_sample_dataset.h5"
    save_fpm_dataset_h5(output_h5, images_lr, ground_truth_complex, microscope.config.__dict__)
    print(f"Saved dataset to HDF5: '{output_h5}' ({os.path.getsize(output_h5) / 1024:.1f} KB)")

    # 5. Reconstruct via OO API
    print("Running phase retrieval reconstruction...")
    rec_amp, rec_height = microscope.reconstruct(np.asarray(images_lr), num_iters=15)
    print("Reconstruction completed.")

    # 6. Plot Results
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(reflectivity_gt, cmap="gray")
    axes[0, 0].set_title("Ground Truth Reflectivity")

    axes[0, 1].imshow(rec_amp, cmap="gray")
    axes[0, 1].set_title("Reconstructed Reflectivity")

    axes[1, 0].imshow(height_gt * 1e9, cmap="viridis")
    axes[1, 0].set_title("Ground Truth Height (nm)")

    axes[1, 1].imshow(rec_height * 1e9, cmap="viridis")
    axes[1, 1].set_title("Reconstructed Height (nm)")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("fpm_simulation_result.png", dpi=150)
    print("Result plot saved to 'fpm_simulation_result.png'.")


if __name__ == "__main__":
    main()