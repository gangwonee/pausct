# Examples

From the repository root, install the notebook dependencies with `python -m pip install -e '.[examples]'`.

| Example | Contents |
| :--- | :--- |
| [Section4_2and3](#section4_2and3) | 2D data generation, gradient checks, and checkpointing in Sections 4.2 and 4.3. |
| [Section4_4](#section4_4) | Rayleigh–Sommerfeld pressure comparison and adjoint tests for lens-focused elements. |
| [Section5](Section5/README.md) | USCT sound-speed estimation followed by PACT initial-pressure reconstruction in Section 5. |
| [kWaveComparison](kWaveComparison/README.md) | Python and MATLAB scripts for comparing pressure traces with k-Wave. |

## Section4_2and3

From the repository root, start JupyterLab in the example directory.

```bash
cd Examples/Section4_2and3
jupyter lab
```

1. Generate PACT and USCT traces from `inputs/` in [00_Data.ipynb](Section4_2and3/00_Data.ipynb).
2. Compute gradients and compare them with the saved reference derivatives in [01_Section4_2.ipynb](Section4_2and3/01_Section4_2.ipynb).
3. Compute checkpointed sound-speed gradients from the same USCT data in [02_Section4_3.ipynb](Section4_2and3/02_Section4_3.ipynb).

The first two notebooks include plots from a completed run. Generated arrays go to `outputs/`.

## Section4_4

Run [LensWater.ipynb](Section4_4/LensWater.ipynb) on a GPU from its example directory. The notebook uses the paper's 3D grid and reads the reference pressure from `inputs/reference.npy`.

```bash
cd Examples/Section4_4
jupyter lab
```
