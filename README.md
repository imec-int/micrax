# What is Micrax

High-performance, GPU-accelerated  Microscopy simulator. Built with JAX.

# Project Structure
```text
micrax/
├── micrax/                  # Core Python package
│   ├── components.py        # Hardware OO classes (Lens, Source, Sensor)
│   ├── config.py            # Immutable JAX configuration bridge
│   ├── microscope.py        # FPMMicroscope facade & JSON I/O
│   ├── optics.py            # Physical wave propagation & pupil math
│   ├── geometry.py          # Synthetic wafer topography generators
│   ├── simulator.py         # Forward model (image stack capture)
│   ├── reconstruction.py    # Inverse pass (ePIE phase retrieval)
│   └── io_utils.py          # Compressed HDF5 dataset export/import
├── custom_microscope.json   # External hardware configuration recipe
├── pyproject.toml           # Standard package build configuration
└── main.py                  # End-to-end execution script

```
# Installation & Setup

Download the repo and go to the repo folder on your terminal

Install locally:

```python
pip install  .
```

# Quick Start Execution

Run the test  pipeline

```python
python main.py
```


