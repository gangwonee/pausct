# PAUSCT

PAUSCT is a JAX-based Python package for optimization-based image reconstruction in 2D and 3D photoacoustic computed tomography (PACT) and ultrasound computed tomography (USCT).

![3D USCT and PACT workflow. Both simulations use the phantom sound speed, and PACT reconstruction uses the USCT estimate. One USCT shot is shown.](Examples/Section5/figures/reconstruction_workflow.png)

## Features

- Predict channel data and compute matched discrete-adjoint gradients with respect to sound speed, ambient density, the absorption prefactor and spatially constant power-law exponent, the nonlinearity parameter $B/A$, initial pressure, transmit waveforms, and effective temporal impulse response (ETIR) coefficients.
  The forward model builds on the reduced first-order acoustic equations and _k_-space pseudospectral time-domain (_k_-PSTD) method used in k-Wave. [k-Wave](https://www.k-wave.org/) · [Treeby and Cox (2010)](https://doi.org/10.1117/1.3360308) · [Treeby et al. (2012)](https://doi.org/10.1121/1.4712021)
- Model point and finite-aperture transmitters and receivers. For finite apertures, specify spatial or spatiotemporal responses evaluated at quadrature points.
- Compute the requested adjoint gradients from one adjoint solve per acquisition and objective. Store the forward histories required by those gradients, with optional checkpointing.
- Define a custom differentiable data-fidelity function. Supply its derivative with respect to the predicted traces or let JAX compute it.

## Installation

Install from the repository root with Python 3.11 or 3.12. The cuFFT build uses a C++17 compiler and the CUDA 12 toolkit.

```bash
python -m pip install -e '.[cuda12]'
python -m pausct
```

The code was tested on Linux with JAX/JAXlib 0.4.38 and CUDA Toolkit 12.9.

The default `PAUSCT_FFT=auto` uses the built cuFFT backend for _k_-PSTD spatial FFTs on supported GPU inputs. JAX handles the other FFTs, including temporal transforms.

Set `PAUSCT_FFT` to `jax` before importing PAUSCT to use JAX FFTs throughout.

```python
import os
os.environ['PAUSCT_FFT'] = 'jax'
```

For a CPU-only installation, use `python -m pip install -e .`.
Try the [small PACT simulation](docs/03_WaveSimulation.md#first-pact-run) to check the installation.

## Documentation

| Guide | Description |
| --- | --- |
| [Domain setup](docs/00_DomainSetup.md) | Grid, PML, ROI, and simulation time. |
| [Receive](docs/01_Receive/) | Pressure sampling and temporal receive operators. |
| [Transmit](docs/02_Transmit/) | Source injection at on-grid points, off-grid points, and finite apertures. |
| [Wave simulation](docs/03_WaveSimulation.md) | Medium properties and forward evaluation. |
| [Gradient computation](docs/04_GradientComputation.md) | Data fidelity, parameter gradients, and checkpointing. |
| [Reconstruction example](docs/05_ReconstructionExample.md) | The 3D reconstruction scripts and optimizers. |

## Examples

| Example | Description |
| --- | --- |
| [Gradients and checkpointing](Examples/README.md#section4_2and3) | Sections 4.2 and 4.3, with inputs and saved gradient checks. |
| [Lens-focused transmission and reception](Examples/README.md#section4_4) | Pressure comparison and adjoint tests for a pair of lens-focused elements. |
| [3D USCT and PACT reconstruction](Examples/Section5/README.md) | USCT sound-speed estimation followed by PACT initial-pressure reconstruction. |
| [k-Wave comparison](Examples/kWaveComparison/README.md) | Scripts to compare PACT and USCT pressure traces. |

## Citation

If you use PAUSCT, please cite the preprint. [arXiv:2611.39080](https://arxiv.org/abs/2611.39080)

```bibtex
@misc{jeong2026pausct,
  title = {{PAUSCT}: A Discrete-Adjoint Framework for Iterative Full-Wave Image Reconstruction in Ultrasound and Photoacoustic Computed Tomography},
  author = {Jeong, Gangwon and Anastasio, Mark A.},
  year = {2026},
  eprint = {2611.39080},
  archivePrefix = {arXiv},
  primaryClass = {physics.med-ph},
  doi = {10.48550/arXiv.2611.39080},
  url = {https://arxiv.org/abs/2611.39080}
}
```

**Software**

```bibtex
@software{jeong2026pausctsoftware,
  title = {{PAUSCT}},
  author = {Jeong, Gangwon and Anastasio, Mark},
  year = {2026},
  version = {v0.1.0},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.24826940},
  url = {https://doi.org/10.5281/zenodo.24826940}
}
```

## Acknowledgments

Early PAUSCT development drew on j-Wave and JaxDF. [Code origins](NOTICE)

We thank the k-Wave developers for the toolbox and example scripts, which we used as references when developing and testing the forward solver. [k-Wave](https://www.k-wave.org/)

## License

PAUSCT is licensed under the GNU Lesser General Public License, version 3 only (`LGPL-3.0-only`).
See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
