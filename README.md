# Micrax

High-performance, GPU-accelerated **Fourier Ptychographic Microscopy (FPM)** simulator and phase-retrieval toolkit built with JAX.

## Project Structure

```text
micrax/
├── micrax/                  # Core Python package
│   ├── __init__.py          # Public API of the library
│   ├── components.py        # Hardware OO classes (Lens, Source, Sensor)
│   ├── config.py            # Immutable JAX configuration bridge
│   ├── microscope.py        # FPMMicroscope facade & JSON I/O
│   ├── optics.py            # Physical wave propagation & pupil math
│   ├── geometry.py          # 3D LED positions & illumination wavevectors
│   ├── simulator.py         # Forward model (image stack capture & sensor noise)
│   ├── reconstruction.py    # Inverse pass (ePIE phase retrieval)
│   └── io_utils.py          # Input preparation & compressed HDF5 dataset export
├── tests/                   # Test suite
│   └── test_custom_leds.py  # Tests for custom LED array geometries and JSON/HDF5 I/O
├── custom_microscope.json   # External hardware configuration recipe
├── pyproject.toml           # Standard package build configuration
└── main.py                  # End-to-end simulation & reconstruction script
```

### Library Module Diagram

```mermaid
---
config:
  layout: elk
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#1e293b"
    primaryBorderColor: "#1e293b"
    lineColor: "#0f172a"
    secondaryColor: "#ffffff"
    tertiaryColor: "#ffffff"
    fontFamily: "system-ui, -apple-system, sans-serif"
  flowchart:
    curve: stepAfter
  themeCSS: |
    .node rect, .node polygon {
      stroke-width: 2px !important;
      filter: drop-shadow(3px 3px 0px #e2e8f0);
    }
---
graph TD
    INIT["__init__.py (Public API)"] --> MIC["microscope.py"]
    INIT --> COMP["components.py"]
    INIT --> CONF["config.py"]
    INIT --> SIM["simulator.py"]
    INIT --> REC["reconstruction.py"]
    INIT --> OPT["optics.py"]
    INIT --> GEO["geometry.py"]
    INIT --> IO["io_utils.py"]

    MIC --> COMP
    MIC --> CONF
    MIC --> SIM
    MIC --> REC

    SIM --> CONF
    SIM --> GEO
    SIM --> OPT

    REC --> CONF
    REC --> GEO
    REC --> OPT

    CONF --> COMP
    GEO --> CONF
    OPT --> CONF
```

### Dataflow

```mermaid
---
config:
  layout: elk
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#1e293b"
    primaryBorderColor: "#1e293b"
    lineColor: "#0f172a"
    secondaryColor: "#ffffff"
    tertiaryColor: "#ffffff"
    fontFamily: "system-ui, -apple-system, sans-serif"
  flowchart:
    curve: stepAfter
  themeCSS: |
    .node rect, .node polygon {
      stroke-width: 2px !important;
      filter: drop-shadow(3px 3px 0px #e2e8f0);
    }
---
flowchart LR
    HW["OO Hardware<br/>(meters, NA, nm)"] -->|"FPMConfig.from_components"| CFG["FPMConfig<br/>(pixel_size_lr, sr_factor)"]
    CFG -->|"compute_wavevectors"| KV["k_x, k_y<br/>jnp.float32 (num_leds,)"]
    
    MAPS["reflectivity & height_map<br/>(H_hr, W_hr)"] -->|"fpm_forward_pass (JIT + vmap)"| LR["images_lr<br/>jnp.float32 (num_leds, H_lr, W_lr)"]
    KV -->|"fpm_forward_pass"| LR
    
    LR -->|"FPMSimulator (norm + noise)"| NOISY["noisy_images_lr<br/>jnp.float32 (num_leds, H_lr, W_lr)"]
    NOISY -->|"reconstruct_epie (JAX)"| OUT["amplitude_hr, height_hr<br/>np.ndarray (H_hr, W_hr)"]
```

### Sequence Diagram

```mermaid
---
config:
  theme: base
  themeVariables:
    primaryColor: "#ffffff"
    primaryTextColor: "#1e293b"
    primaryBorderColor: "#1e293b"
    lineColor: "#0f172a"
    actorBkg: "#ffffff"
    actorBorder: "#1e293b"
    actorTextColor: "#1e293b"
    actorLineColor: "#64748b"
    signalColor: "#0f172a"
    signalTextColor: "#1e293b"
    fontFamily: "system-ui, -apple-system, sans-serif"
  themeCSS: |
    .actor {
      stroke-width: 2px !important;
      filter: drop-shadow(3px 3px 0px #e2e8f0);
    }
---
sequenceDiagram
    actor User
    participant Mic as FPMMicroscope
    participant Sim as FPMSimulator
    participant Core as optics / geometry (JAX)
    participant Rec as reconstruct_epie (JAX)

    User->>Mic: FPMMicroscope(lens, source, sensor)
    Mic->>Sim: FPMSimulator(config)
    Sim->>Core: compute_wavevectors(config)
    Core-->>Sim: k_x, k_y

    User->>Mic: capture(reflectivity, height_map)
    Mic->>Sim: simulate(reflectivity, height_map)
    Sim->>Core: fpm_forward_pass(..., k_x, k_y, config)
    Core-->>Sim: images_lr, obj_complex
    Sim-->>Mic: noisy_images_lr, obj_complex

    User->>Mic: reconstruct(images_lr, num_iters)
    Mic->>Rec: reconstruct_epie(images_lr, config)
    Rec->>Core: compute_wavevectors(config) & build_pupil(...)
    Rec-->>Mic: amplitude_hr, height_hr
```

## Installation & Setup

Clone the repository and install the package locally:

```bash
git clone <your-repo-url>
cd micrax
pip install .
```

## Quick Start

### Python API

```python
import numpy as np
from micrax import CameraSensor, FPMMicroscope, LEDMatrix, ObjectiveLens

microscope = FPMMicroscope(
    lens=ObjectiveLens(na=0.12, magnification=10.0),
    source=LEDMatrix(rows=7, cols=7, pitch=4e-3, height=90e-3, wavelength=532e-9),
    sensor=CameraSensor(pixel_pitch=6.5e-6, noise_std=0.005),
    sr_factor=4,
)

reflectivity = np.ones((256, 256), dtype=np.float32) * 0.8
height_map = np.zeros((256, 256), dtype=np.float32)

images_lr, ground_truth_complex = microscope.capture(reflectivity, height_map)
rec_amp, rec_height = microscope.reconstruct(np.asarray(images_lr), num_iters=15)
```

### End-to-End Demo Script

Run the full simulation, HDF5 export, and reconstruction pipeline:

```bash
python main.py
```

## Authors

Micrax was originally created by Daniel Arribas Velasco as a byproduct of his Bachelor Thesis 
under the supervision of Hyun-su Kim and David Yagüe Cuevas.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 imec