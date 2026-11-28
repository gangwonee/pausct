# k-Wave comparison

The 15 script pairs compare PACT and USCT receive pressure for on-grid points, off-grid points, and line apertures.
`prepare_inputs.py` reads the phantom, aperture endpoints, and pressure waveform from `Section4_2and3/inputs/` and writes `inputs/input.mat` and `inputs/apertures.npz` for both solvers.
It uses the same four transmitting elements as the [2D data-generation example](../Section4_2and3/00_Data.ipynb). The velocity waveform is the pressure waveform divided by the water impedance.
The scripts use unit apodization and record aperture pressure before temporal receive processing.

[Install PAUSCT](../../README.md#installation), then add k-Wave to the MATLAB path. The MATLAB scripts use the k-Wave CUDA executable via `kspaceFirstOrder2DG`. Set `KWAVE_BINARY_PATH` to the binary directory for a separate binary installation.

Prepare the inputs and run a matching script pair from the repository root.

```bash
cd Examples/kWaveComparison
python prepare_inputs.py
python pact_lossy_on_grid_pausct.py
matlab -batch "pact_lossy_on_grid_kwave"
python analysis.py
```

Use the matching `_pausct.py` and `_kwave.m` files for the other cases. Both scripts write to `results/`, and `analysis.py` reports the relative RMS difference in pressure.
The paper's timing comparison uses `usct_nonlinear_pressure_on_grid` and `usct_nonlinear_pressure_line`.
