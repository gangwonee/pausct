# Finite-aperture reception

`FiniteApertureReceive` samples pressure across each receive aperture.

## Quadrature points on aperture

Sample the quadrature points and weights for one element at a time.

| Function | Geometry arguments [m] |
| :--- | :--- |
| `make_line_quadrature(vertices, dx, upsampling_rate)` | `vertices` contains two endpoints of a line in 2D, shape `(2, 2)`. |
| `make_polygon_quadrature(vertices, dx, upsampling_rate)` | `vertices` contains the corners of a convex planar polygon in 3D, shape `(vertex_count, 3)`. |
| `make_ellipse_quadrature(center, axis_1, axis_2, dx, upsampling_rate)` | `center` and the two semi-axis vectors `axis_1` and `axis_2` each have shape `(3,)`. The vectors set the lengths and directions of the semi-axes. |

Pass the simulation grid spacings `dx` [m] and set the quadrature density with `upsampling_rate`. The returned `positions` array has shape `(quadrature_points, dimensions)`. The [aperture sampling notebook](ApertureSampling.ipynb) plots all three shapes.

```python
from pausct.transducer.aperture import make_line_quadrature

line_vertices = [
    [(-10e-3, 2.5e-3), (-10e-3, -2.5e-3)],
    [(10e-3, -2.5e-3), (10e-3, 2.5e-3)],
]  # [m]
quadratures = [make_line_quadrature(v, domain.dx, upsampling_rate=4)
               for v in line_vertices]
```


## Case 1. Spatial apodization

For a time-independent spatial sensitivity, give `pack_apertures` one real scalar or array of shape `(quadrature_points,)` per element in `apodization`. Array entries follow the order of `positions`. Set `apodization=None` for unit sensitivity.

Here the sensitivity is Gaussian along the `y` coordinate of each line aperture.

```python
import numpy as np
from pausct.transducer.geometry import pack_apertures
from pausct.transducer.receive import FiniteApertureReceive

apodization = [
    np.exp(-(quadrature['positions'][:, 1] / 2e-3)**2)
    for quadrature in quadratures
]
apertures = pack_apertures(quadratures, apodization=apodization)
op_receive = FiniteApertureReceive(domain, apertures)
ops = {'receive': op_receive}
```

<img src="figures/line_apodization.png" alt="Gaussian spatial apodization along a 5 mm line aperture, with dots at the quadrature points." width="500">

The dots show `apodization[0]` for a 5 mm line element with 0.5 mm grid spacing and `upsampling_rate=4`.

The operator returns a weighted pressure average per element at each time step. Apply a common temporal response to that trace with `ops['ETIR']`.

## Case 2. Spatiotemporal aperture response and ETIR

For a spatiotemporal response, the solver applies a temporal kernel to each weighted quadrature-point trace and sums the traces for each element.
Set `apodization=None` when the kernel includes the full spatial sensitivity. Put any common receive-chain response modeled separately in `ops['ETIR']`.

### Case 2-1. Time-domain kernel

`SpatiotemporalResponse(apertures, kernel, dt, *, first_lag=0, padding=0, batch_size=16)` computes a Fourier multiplier from a sampled kernel.

| Parameter | Description |
| :---: | :--- |
| `apertures` | Packed apertures from `pack_apertures`. |
| `kernel` | Real coefficients at successive time lags, including the temporal integration factor `dt`. |
| `dt` | Sampling interval [s]. Use `time.dt` on the simulation grid and `dt_data` for reception after `up`. |
| `first_lag` | Lag of row 0 of a sampled kernel, in sample steps. Default `0`. |
| `padding` | Minimum number of zero samples appended to each trace before its FFT. |
| `batch_size` | Element batch size; default `16`. |

- In an array of shape `(K, points)`, each column contains the `K` lag coefficients for one quadrature point in packed order. Use `(K,)` or `(K, 1)` for a shared kernel, or `(K, elements)` for one kernel per element.
- Row `j` acts at lag `(first_lag + j)*dt`. For `first_lag=-1`, the first three rows weight pressure at `t + dt`, `t`, and `t - dt`.

The kernel below has a direct impulse and a weaker, broader echo five samples later.

```python
import numpy as np
from pausct.transducer.geometry import pack_apertures
from pausct.transducer.receive import FiniteApertureReceive
from pausct.transducer.spatiotemporal_response import SpatiotemporalResponse

apertures = pack_apertures(quadratures, apodization=None)
y = np.concatenate(apertures['positions'])[:, 1]
direct = np.exp(-(y / 2e-3)**2)
echo = 0.1 * np.exp(-(y / 4e-3)**2)
echo_lag = 5

kernel = np.zeros((echo_lag + 1, y.size), dtype=np.float32)
kernel[0] = direct
kernel[echo_lag] = echo

response = SpatiotemporalResponse(apertures, kernel, time.dt)
op_receive = FiniteApertureReceive(domain, apertures, spatiotemporal_response=response)
ops = {'receive': op_receive}
```

<img src="figures/time_lag_kernel.png" alt="Sampled kernel for one line element, with a direct response at lag 0 and an echo at lag 5." width="500">

### Case 2-2. Frequency response

- `SpatiotemporalFrequencyResponse(apertures, frequency_response, dt, *, padding=0, batch_size=16)` takes a JAX function `frequency_response(frequencies, point_indices)`.
- The operator passes the `F` nonnegative FFT frequencies in Hz and the indices into `np.concatenate(apertures['positions'])` to the function. Return an array of shape `(F, len(point_indices))`, or `(F,)` or `(F, 1)` for a shared spectrum.
- For a known lag range, set `padding` to the largest absolute lag in samples. The FFT length is at least twice the trace length.

```python
from jax import numpy as jnp
from pausct.transducer.spatiotemporal_response import SpatiotemporalFrequencyResponse

direct, echo = jnp.asarray(direct), jnp.asarray(echo)
echo_delay = echo_lag * time.dt

def frequency_response(frequencies, point_indices):
    phase = jnp.exp(-2j * jnp.pi * frequencies[:, None] * echo_delay)
    # FFT of the Case 2-1 kernel, evaluated at the supplied frequencies.
    return direct[point_indices] + echo[point_indices] * phase

response = SpatiotemporalFrequencyResponse(apertures, frequency_response, time.dt, padding=echo_lag)
ops['receive'] = FiniteApertureReceive(domain, apertures, spatiotemporal_response=response)
```
