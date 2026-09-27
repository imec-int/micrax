"""High-level simulator module encapsulating geometry, JAX optics kernels, and noise models."""

from typing import Optional, Tuple
import jax
import jax.numpy as jnp
import numpy as np

from .config import FPMConfig
from .geometry import compute_wavevectors
from .optics import fpm_forward_pass


class FPMSimulator:
    """Main FPM Simulator class exposing a clean API for forward physical simulations."""

    def __init__(self, config: Optional[FPMConfig] = None):
        """Initializes simulator with a system configuration and precomputes wavevectors.

        Args:
            config: Optional FPMConfig instance. Uses default values if None.
        """
        self.config = config if config is not None else FPMConfig()
        self.k_x, self.k_y = compute_wavevectors(self.config)

    def simulate(
        self,
        reflectivity: np.ndarray,
        height_map: np.ndarray,
        seed: int = 42,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Runs the vectorised forward model and applies sensor noise.

        Args:
            reflectivity: 2D array (H_hr, W_hr) of surface reflectivities in range [0, 1].
            height_map: 2D array (H_hr, W_hr) of physical surface elevations in meters.
            seed: Integer seed for JAX pseudo-random number generator (PRNGKey).

        Returns:
            noisy_images_lr: Stack of LR intensity images (num_leds, H_lr, W_lr) with noise.
            obj_complex: High-resolution complex object ground truth (H_hr, W_hr).
        """
        # Convert input arrays to JAX float32 arrays
        ref_jax = jnp.asarray(reflectivity, dtype=jnp.float32)
        height_jax = jnp.asarray(height_map, dtype=jnp.float32)

        # Run vectorised JIT-compiled optical pass
        images_lr, obj_complex = fpm_forward_pass(
            ref_jax, height_jax, self.k_x, self.k_y, self.config
        )

        # Normalize stack relative to maximum intensity across sequence
        max_val = jnp.max(images_lr)
        normalized_images = images_lr / jnp.where(max_val > 0, max_val, 1.0)

        # Apply Gaussian sensor noise if enabled
        if self.config.noise_std > 0:
            key = jax.random.PRNGKey(seed)
            noise = (
                jax.random.normal(key, shape=normalized_images.shape)
                * self.config.noise_std
            )
            noisy_images = jnp.clip(normalized_images + noise, a_min=0.0)
        else:
            noisy_images = normalized_images

        return noisy_images, obj_complex