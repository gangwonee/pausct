# OffGridPointTransmit

`OffGridPointTransmit` uses [point interpolation coefficients](../01_Receive/OffGridPointReceive.md) to inject the source on the grid. Use the waveform shapes and sample times in [Source arguments](OnGridPointTransmit.md#source-arguments).

```python
import numpy as np
from pausct.transducer.spatial_weights import prepare_point_interpolation
from pausct.transducer.transmit import OffGridPointTransmit

tx_positions = [(-8.03e-3, 0.02e-3), (8.02e-3, -0.03e-3)]  # [m]
point_coeffs = prepare_point_interpolation(domain, tx_positions)
op_transmit = OffGridPointTransmit(domain, point_coeffs, waveform, time.dt, vp_water)
source_weights = np.ones(len(tx_positions), dtype=np.float32)
```

Use the same `point_coeffs` for transmit and receive when their point positions and order match.

`batch_size=256` sets the number of transmit entries per batch when computing waveform gradients.
