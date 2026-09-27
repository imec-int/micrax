"""End-to-end integration test script for FPM Simulation pipeline."""

import os
import time
import matplotlib.pyplot as plt
import numpy as np

from fpm_jax import (
    FPMConfig,
    FPMSimulator,
    reconstruct_epie,
    save_fpm_dataset_h5,
)


def generate_synthetic_wafer(size: int = 512):
    """Generates a synthetic semiconductor wafer pattern (Reflectivity & Height)."""
    x = np.linspace(-10e-6, 10e-6, size)
    X, Y = np.meshgrid(x, x)

    # Grid line pattern for reflectivity
    reflectivity = (
        (np.sin(X * 1e6) > 0) & (np.sin(Y * 1e6) > 0)
    ).astype(np.float32) * 0.7 + 0.2

    # Etching step topography (100 nm step height)
    height_map = np.where(reflectivity > 0.5, 100e-9, 0.0).astype(np.float32)

    return reflectivity, height_map


def main():
    print("=== Starting FPM Reflection Simulation Pipeline ===")

    # 1. System Configuration
    config = FPMConfig(sr_factor=4, noise_std=0.005)
    print(f"System: {config.num_leds} LEDs | NA = {config.na} | Wavelength = {config.wavelength*1e9:.1f} nm")

    # 2. Generate Input Surface
    reflectivity_gt, height_gt = generate_synthetic_wafer(size=512)

    # 3. Forward Simulation Pass
    simulator = FPMSimulator(config)
    
    # Warm-up / JIT compilation
    print("Executing forward simulation with JAX GPU/XLA acceleration...")
    t0 = time.time()
    images_lr, ground_truth_complex = simulator.simulate(reflectivity_gt, height_gt, seed=42)
    t_exec = (time.time() - t0) * 1000
    print(f"Simulation completed in {t_exec:.2f} ms | Output stack shape: {images_lr.shape}")

    # 4. Save to HDF5 Dataset
    output_h5 = "fpm_sample_dataset.h5"
    metadata = {
        "na": config.na,
        "wavelength": config.wavelength,
        "pixel_size_lr": config.pixel_size_lr,
        "sr_factor": config.sr_factor,
        "num_leds": config.num_leds,
    }
    save_fpm_dataset_h5(output_h5, images_lr, ground_truth_complex, metadata)
    print(f"Saved dataset to compressed HDF5 file: '{output_h5}' ({os.path.getsize(output_h5) / 1024:.1f} KB)")

    # 5. Inverse Reconstruction Pass (ePIE)
    print("Running ePIE high-resolution phase retrieval reconstruction...")
    images_lr_np = np.asarray(images_lr)
    rec_amp, rec_height = reconstruct_epie(images_lr_np, config, num_iters=10)
    print("Reconstruction completed successfully.")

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