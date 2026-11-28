# 3D USCT and PACT reconstruction

Run these commands in order from the repository root. The [phantom instructions](inputs/README.md) describe the archive needed for the first step.

```bash
cd Examples/Section5
python download_phantom.py
python data_usct.py
python data_pact.py
python prepare_data.py
python usct_recon_sos.py
python pact_recon_p0.py
```

`prepare_data.py` adds fixed-seed noise and prepares the grids in `outputs/grids/`. The original and noisy USCT data files take about 21 GiB together in `outputs/data/`.
The PACT reconstruction reads `outputs/usct/0.6mm/vp.npz` from the USCT run and writes `outputs/pact/0.5mm/p0.npz`.

For the homogeneous-SOS comparison, set `use_usct_sos = False` in `pact_recon_p0.py` and run it again. The result goes to `outputs/pact_homogeneous/0.5mm/p0.npz`.
