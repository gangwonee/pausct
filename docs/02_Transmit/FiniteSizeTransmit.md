# FiniteSizeTransmit

## Setup

Use [aperture quadrature](../01_Receive/FiniteSizeReceive.md#quadrature-points-on-aperture) to prepare one dictionary per transmitter in `tx_quadratures`. The waveform shapes and sample times are listed under [Source arguments](OnGridPointTransmit.md#source-arguments).

```python
import numpy as np
from pausct.transducer.geometry import pack_apertures
from pausct.transducer.spatial_weights import prepare_aperture_interpolation
from pausct.transducer.transmit import FiniteSizeTransmit
```

## Spatial apodization

```python
tx_apertures = pack_apertures(tx_quadratures, apodization=None)
tx_coeffs = prepare_aperture_interpolation(domain, tx_apertures)
op_transmit = FiniteSizeTransmit(domain, tx_coeffs, waveform, time.dt, vp_water)
source_weights = np.ones(len(tx_quadratures), dtype=np.float32)
```

Pass the spatial sensitivity to `pack_apertures` as `apodization`. For a velocity source, set `source_mode="velocity"` and pass `normal_vectors=tx_apertures['normal_vectors']`.

When transmit and receive use the same aperture coefficients, pass `op_receive` as `coeffs` with `shared=True`.

`batch_size=256` sets the number of transmit entries per batch when computing waveform gradients.

## Spatiotemporal aperture response

Here `kernel` has one column per transmit quadrature point in packed order. Each column contains the [time-lag coefficients](../01_Receive/FiniteSizeReceive.md#case-2-1-time-domain-kernel) at spacing `time.dt`, including the spatial sensitivity.

```python
from pausct.transducer.spatiotemporal_response import SpatiotemporalResponse

tx_apertures = pack_apertures(tx_quadratures, apodization=None)
tx_response = SpatiotemporalResponse(tx_apertures, kernel, time.dt)
tx_coeffs = prepare_aperture_interpolation(domain, tx_apertures, pointwise=True)
point_waveforms = tx_response.source_waveforms(waveform)
op_transmit = FiniteSizeTransmit(domain, tx_coeffs, point_waveforms, time.dt, vp_water)

point_counts = [len(points) for points in tx_apertures['positions']]
element_weights = np.ones(len(point_counts), dtype=np.float32)
source_weights = np.repeat(element_weights, point_counts)
```

For velocity injection, repeat the normals with `np.repeat(tx_apertures['normal_vectors'], point_counts, axis=0)`.
To keep the response tail, pad `waveform` with zeros along its time axis before calling `source_waveforms`.

### Transmit-waveform derivative

With `source_grad=True`, `result['source']` contains the gradient for the point waveforms. Use the response adjoint to obtain the gradient for the input waveform.

```python
waveform_grad = tx_response.waveform_adjoint(result['source'])
```

This returns shape `(time,)` for a shared waveform. For separate waveforms, pass `shared=False` and transpose the returned array from `(time, elements)` to `(elements, time)` before updating the input.
