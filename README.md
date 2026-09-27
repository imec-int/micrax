# Fourier Ptychographic Microscopy (FPM) Reflection Simulator in JAX

High-performance, GPU-accelerated Fourier Ptychographic Microscopy simulator operating in reflection mode. Built with JAX for massive dataset generation and deep learning pipeline integration.

## Project Structure
```text
.
├── fpm_jax/             # Core Python Package
│   ├── config.py        # System configuration dataclass
│   ├── geometry.py      # LED positions & spatial wavevectors
│   ├── optics.py        # JAX optical kernels (FFT, pupil filtering, vmap)
│   ├── simulator.py     # High-level simulation API with noise
│   ├── io_utils.py      # HDF5 dataset writer
│   └── reconstruction.py# Inverse ePIE phase retrieval solver
├── main.py              # End-to-end integration test entrypoint
└── pyproject.toml       # Local package installation setup

## Installation & Setup

Install locally in editable mode:

```python
pip install -e .
'''

## Quick Start Execution

Run the end-to-end pipeline

```python
python main.py
'''

```python
python main.py
'''

