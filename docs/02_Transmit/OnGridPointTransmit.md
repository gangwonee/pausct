# OnGridPointTransmit

`OnGridPointTransmit` injects the source at the nearest grid points to the transmitter positions.

```python
import numpy as np
from pausct.transducer.transmit import OnGridPointTransmit

tx_positions = [(-8e-3, 0.), (8e-3, 0.)]  # [m]
op_transmit = OnGridPointTransmit(domain, tx_positions, waveform, time.dt, vp_water)
source_weights = np.ones(len(tx_positions), dtype=np.float32)
```

## Source arguments

| Parameter | Manuscript notation | Description |
| :---: | :---: | :--- |
| `waveform` | $\mathbf{s}_p^{[i]}$ or $\mathbf{s}_u^{[i]}$ | An array of shape `(time,)` for a shared waveform or `(transmitter, time)` for separate waveforms. |
| `dt` | $d_t$ | Simulation time step [s]. |
| `vp_water` | $c_{\mathrm{water}}$ | Sound speed at the source locations [m/s]. |
| `source_mode` | — | For `"pressure"` (default), supply pressure [Pa] at `(ell + 0.5)*dt`. For `"velocity"`, supply particle velocity [m/s] at `ell*dt`. |
| `normal_vectors` | $\boldsymbol\nu^{[i]}$ | For `source_mode="velocity"`, supply one normal per transmit entry, with shape `(transmitters, dimensions)`. |
| `shared` | — | Set `True` to reuse the grid indices from `ops['receive']` when transmit and receive use the same grid points in the same order. Default `False`. |
| `source_kspace_correction` | $\mathsf K_{\mathrm{src}}$ | Apply the source _k_-space correction. Default `True`. |
