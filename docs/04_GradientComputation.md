# Gradient computation

## Loss

Pass a loss function that compares predicted and measured channel data.

### Squared L2

`half_squared_sum` evaluates $\frac{1}{2}\sum(\mathrm{pred}-\mathrm{meas})^2$ and provides its derivative with respect to `pred`.

```python
from pausct.data_fidelity import half_squared_sum

loss = half_squared_sum
```

### Custom loss

`CustomObjective(objective, grad=None)` takes a scalar-valued `objective(pred, meas)`. The optional `grad(pred, meas)` returns the derivative with respect to `pred` in the same shape. The pseudo-Huber loss below uses `delta` in data units.

```python
import jax.numpy as jnp
from pausct.data_fidelity import CustomObjective

delta = 1e-3

def objective(pred, meas):
    residual = pred - meas
    return jnp.sum(residual**2 / (1 + jnp.sqrt(1 + (residual / delta)**2)))

def derivative(pred, meas):
    residual = pred - meas
    return residual / jnp.sqrt(1 + (residual / delta)**2)

loss = CustomObjective(objective, grad=derivative)
```

Omit `grad` to compute the data-fidelity derivative with JAX reverse-mode automatic differentiation.

```python
loss = CustomObjective(objective)
```

The solver uses the derivative with respect to `pred` to form the adjoint source. If you pass `receiver_weights` to the solver, accept that keyword in both functions.

## Evaluation

Pass `data` and `loss` to `onetime_solver`. Select gradients with `pars`, `source_grad`, and `response_grad`.

| Parameter | Default | Description |
| :---: | :---: | :--- |
| `med` | Required | Prepared `Medium`. |
| `time_axis` | Required | Simulation `TimeAxis`. |
| `params` | `None` | Propagation operators from [`prepare_operators`](../pausct/acoustics/initialize.py). The solver prepares them if omitted. |
| `data` | `None` | Measured channel data, shape `(time, receiver_count)`; match prediction sampling and filtering. |
| `loss` | `None` | Data-fidelity object defined above; required when `data` is supplied. |
| `pars` | `()` | Tuple of requested parameter names from the table below. |
| `p0` | `None` | One initial-pressure map [Pa], as a NumPy or JAX array. `None` gives zero initial pressure. |
| `source_weights` | `None` | One weight per transmit entry; required with `ops['transmit']`. |
| `receiver_weights` | `None` | Weights passed to `loss` under the same keyword, broadcast over receivers by `half_squared_sum`. |
| `ops` | `None` | [Acquisition operators](03_WaveSimulation.md#acquisition-operators); include `receive` and any transmitter or temporal operators. |
| `batched_fft_lossy` | `False` | Batch absorption and dispersion FFTs. This can reduce runtime and increase peak GPU memory. The solver reads this flag when it builds `params`. |
| `source_grad` | `False` | Return the transmit-waveform derivative under `source`; requires a transmitter. |
| `response_grad` | `False` | Return the ETIR derivative under `response`, with the same shape as the input coefficients. Requires `ops['ETIR']`. |
| `return_pressure` | `False` | Return spatially sampled pressures before temporal reception under `pressure`. |
| `return_data` | `False` | Return predicted channel data under `data`. |
| `prediction` | `None` | Reuse predicted channel data to skip forward propagation. Requires `data` and `loss`. |

If you supply `params`, prepare them for the current domain, time axis, reference sound speed, power-law exponent, source correction, and `batched_fft_lossy` setting.

### Combined forward and adjoint evaluation

```python
import jax
from pausct.acoustics.pstd import onetime_solver

@jax.jit
def evaluate(p0):
    return onetime_solver(
        medium, time, ops=ops, p0=p0, data=data,
        loss=loss, pars=('p0',),
    )

result = evaluate(ip.p0[0])
value, gradient = result['loss'], result['p0']
```

### Prediction reuse

For the linear model (`medium.BonA is None`), reuse a prediction for initial-pressure or transmit-waveform gradients when the medium, excitation, time axis, and operators match. Compute the PACT prediction with [`forward_PACT`](03_WaveSimulation.md#forward-evaluation).

```python
@jax.jit
def evaluate_prediction(prediction):
    return onetime_solver(
        medium, time, ops=ops, data=data, loss=loss,
        pars=('p0',), prediction=prediction,
    )

prediction = forward_PACT(medium, time, p0=ip.p0[0], ops=ops)
result = evaluate_prediction(prediction)
```

Use the combined forward and adjoint evaluation for medium and ETIR gradients or to return spatially sampled pressure.

## Returned gradients

The result stores the data-fidelity value under `loss` and each parameter gradient under its `pars` name.

| `pars` entry | Parameter | Manuscript notation | Gradient shape |
| :---: | :---: | :---: | :---: |
| `vp` | SOS | $\mathbf{C}_0$ | `domain.roi_shape` |
| `den` | Ambient density | $\mathbf{R}_0$ | `domain.roi_shape` |
| `aa` | Converted AA prefactor | $\mathbf{A}_0$ | `domain.roi_shape` |
| `BonA` | Nonlinearity | $\mathbf{B}_0$ | `domain.roi_shape` |
| `p0` | Initial pressure | $\mathbf{P}_0$ | `domain.non_pml_shape` |
| `y` | Power-law exponent, DD | $\gamma$ | Scalar |
| `y_dta` | Power-law exponent, DTA | $\gamma$ | Scalar |

DD stands for direct differentiation and DTA for discretize-then-adjoint.
For `vp`, `den`, `aa`, and `BonA` in `pars`, supply a spatial map even for a uniform initial estimate.
For an ROI-sized `p0`, crop its non-PML gradient to the ROI before updating the estimate.

The `aa` gradient is with respect to the converted coefficient. Both exponent derivatives hold that coefficient fixed.
`source` has shape `(time,)` for a shared waveform or `(time, transmitter_count)` for separate waveforms.

For spatiotemporal aperture responses, see the [transmit-waveform derivative](02_Transmit/FiniteSizeTransmit.md#transmit-waveform-derivative).

## Checkpointing

Set `0 < Ncp < Nt` to split time marching into `Ncp + 1` segments. The adjoint solve recomputes forward histories one segment at a time.
Here `medium` contains a sound-speed map.

```python
from pausct.acoustics.pstd import checkpoint_solver

@jax.jit
def evaluate_checkpointed(p0):
    return checkpoint_solver(
        medium, time, p0=p0, ops=ops, data=data, loss=loss, pars=('vp',), Ncp=3,
    )

result = evaluate_checkpointed(ip.p0[0])
```
