"""High-level Object-Oriented FPMMicroscope interface."""

import json
from typing import Any, Dict, List, Optional, Tuple
import jax.numpy as jnp
import numpy as np

from .components import CameraSensor, LEDMatrix, ObjectiveLens
from .config import FPMConfig
from .reconstruction import reconstruct_epie
from .simulator import FPMSimulator


class FPMMicroscope:
    """Object-Oriented representation of an FPM Reflection Microscope."""

    def __init__(
        self,
        lens: Optional[ObjectiveLens] = None,
        source: Optional[LEDMatrix] = None,
        sensor: Optional[CameraSensor] = None,
        sr_factor: int = 4,
    ):
        """Instantiates an FPM Microscope using physical modular components.

        Defaults to standard optical setup if components are omitted.
        """
        self.lens = lens if lens is not None else ObjectiveLens()
        self.source = source if source is not None else LEDMatrix()
        self.sensor = sensor if sensor is not None else CameraSensor()
        self.sr_factor = sr_factor

        # Generate internal JAX-compatible configuration & simulator
        self.config = FPMConfig.from_components(
            lens=self.lens,
            source=self.source,
            sensor=self.sensor,
            sr_factor=self.sr_factor,
        )
        self._simulator = FPMSimulator(self.config)

    def capture(
        self,
        reflectivity: np.ndarray,
        height_map: np.ndarray,
        seed: int = 42,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Simulates sequence capture for input sample surface maps."""
        return self._simulator.simulate(reflectivity, height_map, seed=seed)

    def reconstruct(
        self,
        images_lr: np.ndarray,
        num_iters: int = 15,
        alpha: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstructs high-resolution complex object (amplitude and height)."""
        return reconstruct_epie(images_lr, self.config, num_iters=num_iters, alpha=alpha)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes microscope specifications into a dictionary."""
        if self.source.is_ring_based and self.source.ring_specs is not None:
            rings_list: List[Dict[str, Any]] = []
            for count, mode, val, angle in self.source.ring_specs:
                ring_entry: Dict[str, Any] = {
                    "num_leds": count,
                    mode: val,
                }
                if angle != 0.0:
                    ring_entry["start_angle"] = angle
                rings_list.append(ring_entry)

            source_dict: Dict[str, Any] = {
                "rings": rings_list,
                "height": self.source.height,
                "wavelength": self.source.wavelength,
                "include_center": self.source.include_center,
            }
        elif self.source.is_custom and self.source.positions is not None:
            source_dict = {
                "positions": [list(pos) for pos in self.source.positions],
                "wavelength": self.source.wavelength,
            }
        else:
            source_dict = {
                "rows": self.source.rows,
                "cols": self.source.cols,
                "pitch": self.source.pitch,
                "height": self.source.height,
                "wavelength": self.source.wavelength,
            }

        return {
            "lens": {
                "na": self.lens.na,
                "magnification": self.lens.magnification,
            },
            "source": source_dict,
            "sensor": {
                "pixel_pitch": self.sensor.pixel_pitch,
                "fill_factor": self.sensor.fill_factor,
                "noise_std": self.sensor.noise_std,
            },
            "sr_factor": self.sr_factor,
        }

    def save_config(self, filepath: str) -> None:
        """Saves current microscope physical design to a JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load_config(cls, filepath: str) -> "FPMMicroscope":
        """Loads and instantiates an FPMMicroscope from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        lens = ObjectiveLens(**data["lens"])

        source_data = data["source"].copy()
        if "rings" in source_data and source_data["rings"] is not None:
            source = LEDMatrix.from_rings(
                rings=source_data["rings"],
                height=source_data.get("height", 90e-3),
                wavelength=source_data.get("wavelength", 532e-9),
                include_center=source_data.get("include_center", False),
            )
        elif "positions" in source_data and source_data["positions"] is not None:
            source = LEDMatrix.from_coordinates(
                coordinates=source_data["positions"],
                wavelength=source_data.get("wavelength", 532e-9),
                default_height=source_data.get("height"),
            )
        else:
            source_data.pop("positions", None)
            source_data.pop("rings", None)
            source = LEDMatrix(**source_data)

        # Manejo de compatibilidad para JSONs antiguos que usaban 'pixel_size'
        sensor_data = data["sensor"].copy()
        if "pixel_size" in sensor_data and "pixel_pitch" not in sensor_data:
            sensor_data["pixel_pitch"] = sensor_data.pop("pixel_size")

        sensor = CameraSensor(**sensor_data)
        return cls(
            lens=lens,
            source=source,
            sensor=sensor,
            sr_factor=data.get("sr_factor", 4),
        )