# Temporal receive operators

## up

The acquisition models in the paper use `dt_data <= dt`. For finer data sampling, `TimeInterp(t_src, t_dst)` uses cubic interpolation from the simulation times to the data times. Pass both arrays in seconds and choose `Nt` to cover the last data sample.

```python
from math import ceil

from pausct.base.domain import TimeAxis
from pausct.transducer.interp import TimeInterp

# dt and dt_data are the simulation and data sampling intervals [s].
Nt = ceil(Nt_data * dt_data / dt)
time = TimeAxis(dt, Nt)
data_time = TimeAxis(dt_data, Nt_data)
ops['up'] = TimeInterp(time.to_array(), data_time.to_array())
```

## ETIR

- The effective temporal impulse response (ETIR) describes the receive chain and sampling shared by all points on a receiver's aperture.
- Supply $H_{r,i}=\Delta_t h^{[i]}(r\Delta_t)$, where $\Delta_t$ is the incoming trace's sampling interval (`dt_data` after `up`). Use shape `(samples,)` for a shared ETIR or `(samples, receivers)` for separate responses.
- For a calibrated voltage ETIR, these coefficients have units [V/Pa].

```python
from pausct.transducer.conv import CausalConvolution

ops['ETIR'] = CausalConvolution(H)
```

## filter

- Sample the `FrequencyFilter(response, n_fft)` response at `np.fft.rfftfreq(n_fft, d=dt_data)`. Use the trace sampling interval $\Delta_t$ as `dt_data`.
- Use shape `(n_fft//2 + 1,)` for a shared response or `(n_fft//2 + 1, receivers)` for separate responses. Use an FFT length at least as long as the trace.
- For reconstruction, choose a passband within the frequencies resolved at two or more points per wavelength on the reconstruction grid. Apply the same filter to the measured traces.

This example designs a Hamming-windowed low-pass filter on the data time grid.

```python
from scipy.signal import firwin

from pausct.transducer.conv import FrequencyFilter, fir_response

b = firwin(401, 1e6, fs=1 / dt_data, window='hamming')
H_filter, n_fft = fir_response(b, Nt_data + 1, shift=len(b) // 2)
ops['filter'] = FrequencyFilter(H_filter, n_fft)
```

`fir_response` returns the frequency response and FFT length for the supplied trace length. `shift` selects the zero-lag coefficient.

## Receive order

Spatial sampling → `up` → [spatiotemporal aperture response](FiniteSizeReceive.md#case-2-spatiotemporal-aperture-response-and-etir) → `ETIR` → `filter`.
The adjoints act in reverse order.
