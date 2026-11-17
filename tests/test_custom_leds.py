"""Unit and integration tests for custom LED array geometries and JSON/HDF5 I/O."""

import json
import os
import tempfile
import unittest
import h5py
import numpy as np

from micrax import (
    CameraSensor,
    FPMMicroscope,
    LEDMatrix,
    ObjectiveLens,
    save_fpm_dataset_h5,
)


class TestCustomLEDGeometries(unittest.TestCase):
    """Validates custom coordinates, ring/dome constructors, JSON roundtrip, JAX JIT, and HDF5."""

    def test_from_coordinates_2d_and_3d(self) -> None:
        coords_2d = [[0.0, 0.0], [4e-3, 0.0], [0.0, 4e-3]]
        src_2d = LEDMatrix.from_coordinates(coords_2d, default_height=90e-3)
        self.assertTrue(src_2d.is_custom)
        self.assertEqual(src_2d.num_leds, 3)
        self.assertEqual(src_2d.positions[1], (4e-3, 0.0, 90e-3))

        with self.assertRaises(ValueError):
            LEDMatrix.from_coordinates(coords_2d)  # Missing default_height

        with self.assertRaises(ValueError):
            LEDMatrix.from_coordinates([[1.0, 2.0, 3.0, 4.0]])  # Invalid dimensionality

    def test_ring_and_dome_constructors(self) -> None:
        ring = LEDMatrix.from_ring(num_leds=8, radius=10e-3, height=80e-3, include_center=True)
        self.assertEqual(ring.num_leds, 9)
        self.assertEqual(ring.positions[0], (0.0, 0.0, 80e-3))

        dome_radius = 90e-3
        dome = LEDMatrix.from_dome(
            rings=[(6, 10.0), (12, 20.0)],
            radius=dome_radius,
            include_apex=True,
        )
        self.assertEqual(dome.num_leds, 19)
        dists = np.linalg.norm(np.asarray(dome.positions), axis=1)
        np.testing.assert_allclose(dists, dome_radius, rtol=1e-6)

    def test_json_roundtrip_and_manual_json(self) -> None:
        dome = LEDMatrix.from_dome(rings=[(6, 8.0), (12, 16.0)], radius=90e-3)
        microscope = FPMMicroscope(
            lens=ObjectiveLens(na=0.12, magnification=10.0),
            source=dome,
            sensor=CameraSensor(pixel_pitch=6.5e-6, noise_std=0.0),
            sr_factor=2,
        )
        # Ensure config remains hashable for @jax.jit(static_argnames=("config",))
        self.assertIsInstance(hash(microscope.config), int)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "dome_microscope.json")
            microscope.save_config(json_path)

            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.assertIn("positions", raw["source"])
            self.assertNotIn("rows", raw["source"])

            loaded = FPMMicroscope.load_config(json_path)
            self.assertTrue(loaded.source.is_custom)
            self.assertEqual(loaded.source.positions, microscope.source.positions)
            self.assertEqual(loaded.config.led_positions, microscope.config.led_positions)

            # Test loading hand-crafted 2D JSON with 'height'
            manual_json = os.path.join(tmpdir, "manual_2d.json")
            raw["source"] = {
                "positions": [[0.0, 0.0], [5e-3, 0.0], [-5e-3, 0.0]],
                "height": 85e-3,
                "wavelength": 532e-9,
            }
            with open(manual_json, "w", encoding="utf-8") as f:
                json.dump(raw, f)

            loaded_2d = FPMMicroscope.load_config(manual_json)
            self.assertEqual(loaded_2d.source.num_leds, 3)
            self.assertEqual(loaded_2d.source.positions[2], (-5e-3, 0.0, 85e-3))

    def test_forward_pass_hdf5_and_reconstruction(self) -> None:
        ring = LEDMatrix.from_ring(num_leds=12, radius=8e-3, height=90e-3, include_center=True)
        microscope = FPMMicroscope(
            lens=ObjectiveLens(na=0.15, magnification=10.0),
            source=ring,
            sensor=CameraSensor(pixel_pitch=6.5e-6, noise_std=0.001),
            sr_factor=2,
        )

        size = 64
        ref = np.ones((size, size), dtype=np.float32) * 0.5
        ref[16:48, 16:48] = 0.9
        height = np.zeros((size, size), dtype=np.float32)
        height[20:44, 20:44] = 60e-9

        images_lr, gt_complex = microscope.capture(ref, height, seed=42)
        self.assertEqual(images_lr.shape, (13, size // 2, size // 2))
        self.assertEqual(gt_complex.shape, (size, size))

        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "ring_dataset.h5")
            save_fpm_dataset_h5(h5_path, images_lr, gt_complex, microscope.config.__dict__)
            with h5py.File(h5_path, "r") as h5f:
                self.assertIn("led_positions", h5f["metadata"])
                self.assertEqual(h5f["metadata"]["led_positions"].shape, (13, 3))

        rec_amp, rec_height = microscope.reconstruct(np.asarray(images_lr), num_iters=5)
        self.assertEqual(rec_amp.shape, (size, size))
        self.assertEqual(rec_height.shape, (size, size))

    def test_backward_compatibility_uniform_grid(self) -> None:
        microscope = FPMMicroscope()  # Default 7x7 grid
        self.assertFalse(microscope.source.is_custom)
        self.assertEqual(microscope.source.num_leds, 49)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "grid.json")
            microscope.save_config(json_path)
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.assertIn("rows", raw["source"])
            self.assertNotIn("positions", raw["source"])

            reloaded = FPMMicroscope.load_config(json_path)
            self.assertFalse(reloaded.source.is_custom)
            self.assertEqual(reloaded.source.num_leds, 49)


if __name__ == "__main__":
    unittest.main()