# Wave simulation

## First PACT run

This example records pressure at two points in water after an initial pressure pulse. It runs on a CPU.

```python
import jax
import numpy as np

from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import Domain, TimeAxis
from pausct.base.medium import Medium
from pausct.transducer.receive import OnGridPointReceive

domain = Domain(N=(48, 48), dx=(0.5e-3, 0.5e-3), pml=(8, 8),
                offsets=(-12e-3, -12e-3))
time = TimeAxis(dt=100e-9, Nt=128)
water = {'vp': 1500.0, 'den': 1000.0}
medium = Medium(domain, **water, back=water)
p0 = np.zeros(domain.N, dtype=np.float32)
p0[24, 24] = 1.0  # Pa
positions = [(-6e-3, 0.0), (6e-3, 0.0)]  # m
ops = {'receive': OnGridPointReceive(domain, positions)}

@jax.jit
def simulate(p0):
    return onetime_solver(medium, time, p0=p0, ops=ops, return_data=True)['data']

data = simulate(p0)
print(data.shape)  # (129, 2)
```

## Medium

`Medium(domain, vp, den, *, aa=None, BonA=None, y=None, back, ref="max")` holds the acoustic properties for a `Domain`. When updating medium properties, construct `Medium` inside the JIT-compiled function.

| Parameter | Manuscript notation | Description |
| :---: | :---: | :--- |
| `domain` | $\Omega$ | Prepared `Domain`. |
| `vp` | $\mathbf{C}_0$ | Sound speed [m/s]. |
| `den` | $\mathbf{R}_0$ | Ambient density [kg/m³]. |
| `back` | — | Background values for `vp`, `den`, and any active `aa` and `BonA`. |
| `aa` | $\mathbf{A}_0$ | Absorption prefactor in the units below. `None` selects lossless propagation. |
| `y` | $\gamma$ | Spatially constant power-law exponent. With `aa`, use $0<y<3$ and $y\ne1$. |
| `BonA` | $\mathbf{B}_0$ | Dimensionless nonlinearity parameter. `None` selects linear propagation. |
| `ref` | $c_{\mathrm{ref}}$ | Reference SOS [m/s], or `"max"`, `"min"`, `"mean"`. Use a fixed scalar for SOS estimation. |

For `vp`, `den`, `aa`, and `BonA`, use a scalar for a fixed uniform property or an array of shape `domain.N` (the full grid including the PML), `domain.non_pml_shape`, or `domain.roi_shape`. Use an array for each property whose gradient you request.
`Medium` pads partial maps to the full grid with `back` values and stores the maps as `SpatialField` objects.

### Input containers

`AcousticProperty` and `InitialPressure` hold NumPy arrays for preprocessing outside JIT. Both provide `apply`, `ROI`, `non_pml`, and `save`.

`AcousticProperty(back=background, vp=vp, den=den, aa=aa_db, y=y, BonA=None)` stores medium parameters and background values. On initialization, it converts `aa` and `back['aa']` from $[\mathrm{dB}\,\mathrm{MHz}^{-\gamma}\,\mathrm{cm}^{-1}]$ to $[\mathrm{Np}\,(\mathrm{rad\,s^{-1}})^{-\gamma}\,\mathrm{m}^{-1}]$. Direct construction of `Medium` expects the latter units.

`InitialPressure(p0)` stores initial-pressure maps [Pa] with shape `(maps, *spatial_shape)`. Select one map with `.p0[i]`. `save` writes the full array under `p0`.

```python
from pausct.utils.structure import AcousticProperty as AP, InitialPressure as IP
from pausct.base.medium import Medium

properties = AP(back=background, vp=vp, den=den, aa=aa_db, y=y)
medium = Medium(domain, **properties.as_dict, back=properties.back, ref=c_ref)

ip = IP(p0[None, ...])
```

## Acquisition operators

Pass the acquisition operators to `onetime_solver` or `checkpoint_solver` as `ops`.

```python
ops = {'receive': op_receive}
```

| `ops` key | Role |
| :---: | :--- |
| `'receive'` | Required [pressure sampling](01_Receive/) operator. |
| `'transmit'` | [Source injection](02_Transmit/) for driven excitation. |
| `'up'` | [Time interpolation](01_Receive/TemporalOperators.md#up) from the simulation grid to the data time grid. |
| `'ETIR'` | [Receive-chain convolution](01_Receive/TemporalOperators.md#etir) for each element. |
| `'filter'` | [Temporal filtering](01_Receive/TemporalOperators.md#filter) with a prescribed frequency response. |

## Forward evaluation

- For PACT, pass `p0` [Pa] with shape `domain.N`, `domain.non_pml_shape`, or `domain.roi_shape`. The solver pads smaller maps with zeros.
- For USCT, set `ops['transmit']` and pass one `source_weights` value per transmit entry. Zero weight disables that entry.
- With `return_data=True`, `result['data']` has shape `(Nt_data + 1, receivers)` after `up`, or `(Nt + 1, receivers)` on the simulation time grid.
- With `return_pressure=True`, `result['pressure']` has `Nt + 1` rows. Its columns correspond to receivers, or to quadrature points for a spatiotemporal aperture response.

The [solver argument table](04_GradientComputation.md#evaluation) also covers loss and gradient evaluation.

```python
import equinox as eqx
from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import TimeAxis
from pausct.base.medium import Medium

@eqx.filter_jit
def forward_PACT(medium: Medium, time: TimeAxis, p0, ops):
    return onetime_solver(
        medium, time, ops=ops, p0=p0, return_data=True,
    )['data']

data_pact = forward_PACT(medium, time, p0=ip.p0[0], ops=ops)

@eqx.filter_jit
def forward_USCT(medium: Medium, time: TimeAxis, source_weights, ops):
    return onetime_solver(
        medium, time, ops=ops, source_weights=source_weights, return_data=True,
    )['data']

ops_usct = {**ops, 'transmit': op_transmit}
data_usct = forward_USCT(medium, time, source_weights=source_weights, ops=ops_usct)
```
