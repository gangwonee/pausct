# 3D inputs

## Phantom

`phantom3d.tar.gz` (392 MiB) contains `med.npz` and `p0.npz`. The extracted files take about 2.4 GiB. Run the downloader from the repository root. [Zenodo dataset](https://doi.org/10.5281/zenodo.24636106)

```bash
python Examples/Section5/download_phantom.py
```

The downloader uses the public Zenodo record. To use another URL, set `PAUSCT_PHANTOM_URL` or save it in `phantom_url.txt` in this directory. If you have the archive, extract the two NPZ files here.

The maps use a `(720, 720, 400)` grid with 0.3-mm spacing. `med.npz` contains `vp` [m/s], `den` [kg/m³], `aa` [dB MHz⁻ᵞ cm⁻¹], and scalar `y`. `p0.npz` contains rescaled initial pressure [Pa] under the `p0` key.

The acoustic maps come from `B22343923l_acou.mat` in the lesion-inserted phantom `B22343923l`. The initial pressure uses `p0_w800` from `B22343923l_p0_s1.mat` for Fitzpatrick skin type 1 (`s1`) at an optical wavelength of 800 nm. The phantom archive includes the CC0 data-license notice. [Park et al. (2023)](https://doi.org/10.1117/1.JBO.28.6.066002) · [Park et al. (2026)](https://doi.org/10.1016/j.pacs.2026.100850) · [Original Illinois Data Bank dataset](https://doi.org/10.13012/B2IDB-8164905_V1)

## Bundled inputs

- `apertures.npz` holds the sampled apertures. The transmit indices and ETIR are in `tx_indices.npy` and `receive_response_60ns.npz`.
- `recon_masks.npz` holds the breast mask and reconstruction support on the 0.3-mm grid.
- `usct_waveforms.npz` holds the transmit waveform `data_generation` [Pa] and the ETIR-convolved waveforms `1.2mm`, `0.9mm`, and `0.6mm` [V] for the corresponding reconstruction grids.
