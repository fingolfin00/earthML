# EarthML

EarthML is a Python library for developing, training and evaluating machine learning models on Earth science datasets. So far, it has been used for weather and seasonal forecast bias correction experiments.

The library provides a modular framework integrating Xarray, PyTorch and Lightning, from geospatial data preprocessing to model training, inference and scientific evaluation.

EarthML does not provide an integrated data acquisition workflow. Users are expected to obtain and prepare their source datasets independently.

## Features

- Geospatial and temporal data preprocessing, regridding and climatology calculation.
- Configurable neural network architectures, loss functions and normalization strategies.
- Multivariable inputs and temporal, spatial, seasonal and ensemble encoding.
- Independent training and inference workflows.
- Experiment configuration, ablation studies and neural ensembles.
- Parallel experiment execution with process-safe artifact management.
- Checkpoint recovery and reproducible experiment configurations.
- Training diagnostics, performance profiling, verification metrics and visualization utilities.
- Support for CPU, NVIDIA CUDA and Apple Silicon MPS execution.

## Main dependencies

EarthML builds upon several open-source scientific Python libraries:

| Category | Libraries |
|---|---|
| Machine learning | PyTorch, Lightning, TorchMetrics, PyTorch Geometric, timm |
| Scientific computing | NumPy, SciPy, Pandas |
| Multidimensional data processing | Xarray, Dask, cf-xarray |
| Geospatial processing and regridding | xESMF, ESMPy |
| Earth science data formats | Zarr, netCDF4, h5netcdf, h5py, cfgrib, ecCodes |
| Earth science data utilities | Earthkit Data |
| Forecast verification and spectral analysis | xskillscore, xrft |
| Visualization | Matplotlib, cmap |
| Logging and training monitoring | Rich, TensorBoard |
| Testing | pytest, pytest-cov |

The complete list of declared dependencies and version requirements is maintained in [pyproject.toml](pyproject.toml).

Platform-specific PyTorch dependencies are managed through `uv`, with separate package indexes for CUDA and macOS installations.

## Installation

EarthML requires Python 3.13 or later. Dependency management is handled through `uv`.

```bash
git clone https://github.com/fingolfin00/earthML.git
cd earthML
uv sync
```

It is recommended to use a shared virtual environment outside the EarthML repository when working with external experiment scripts and notebooks:

```bash
UV_PROJECT_ENVIRONMENT=/path/to/.venv uv sync
```

## Architecture

The library is organized into the following modules:

| Module | Description |
|---|---|
| `base` | Scientific configurations, datasets and persistence |
| `accessors` | Custom Xarray extensions for Earth science data |
| `neural` | Neural networks, preprocessing, datasets and training components |
| `experiments` | Experiment orchestration, training, inference and concurrency |
| `metrics` | Forecast verification and statistical evaluation |
| `plots` | Scientific visualization utilities |
| `misc` | General-purpose utilities |
| `logging` | Execution logging and diagnostics |
| `profiling` | Training performance monitoring |

Scientific configurations are separated from execution settings and task selection. Independent experiments can run sequentially or concurrently without modifying their scientific identity.

The execution framework is scheduler-independent and supports local workstations and HPC environments. Job submission scripts are maintained separately. An example implementation for the CMCC Juno supercomputer using IBM Spectrum LSF is available in [lsf-scripts](https://github.com/fingolfin00/lsf-scripts).

## Testing

Run the regression test suite from the repository root:

```bash
uv run --group test pytest
```

When using a shared virtual environment:

```bash
EARTHML_VENV=/path/to/.venv ./scripts/run_tests.sh
```

Run the test suite with coverage:

```bash
uv run --group test pytest --cov=earthml
```

Concurrency tests use the multiprocessing `spawn` start method by default, supporting both Linux and macOS. On Linux, the `fork` start method can also be tested:

```bash
EARTHML_TEST_START_METHOD=fork ./scripts/run_tests.sh
```

The test suite currently covers experiment orchestration, multiprocessing safety, configuration persistence and artifact lifecycle management. Coverage will be extended as the library evolves.

## Related repositories

- [earthml-scripts](https://github.com/fingolfin00/earthml-scripts) — Experiment configurations, training and inference entry points, data preparation, benchmarks and scientific visualization.
- [lsf-scripts](https://github.com/fingolfin00/lsf-scripts) — Juno HPC environment setup, LSF job submission and monitoring.

## Development status

EarthML is actively developed as part of a PhD research project focusing on machine learning-based bias correction of atmospheric and oceanographic forecasts.