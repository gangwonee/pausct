from typing import Union
import jax.numpy as jnp
from pausct._fft import rfftn, irfftn
from pausct.base.field import SpatialField as SF


def fft_axes(x, params):
    ndim = params["param"]["ndim"]
    return tuple(range(x.ndim - ndim, x.ndim))


def interp_forward_axis(u, axis: int):
    sl = [slice(None)] * u.ndim
    sl[axis] = slice(1, None)
    core = u[tuple(sl)]
    edge = jnp.expand_dims(jnp.take(u, -1, axis=axis), axis=axis)
    shifted = jnp.concatenate([core, edge], axis=axis)
    return 0.5 * (u + shifted)


def spatial_shift(den: Union[SF, jnp.float32]):
    # (1, *N) -> (ndim, *N).
    if not isinstance(den, SF):
        return den
    scalar = den.params[0]
    shifted_params = jnp.stack(
        [
            interp_forward_axis(scalar, axis=m)
            for m in range(den.domain.ndim)
        ],
        axis=0,
    )
    return den.replace_params(shifted_params)


def interp_backward_axis_for_deriv_ROI(u, axis: int):

    right = [slice(1, None)] * u.ndim
    left = right.copy()
    left[axis] = slice(None, -1)

    return 0.5 * (
        u[tuple(right)]
        + u[tuple(left)]
    )


def spatial_shift_sum_ROI(den: jnp.ndarray, *, params=None):
    out = 0
    for m in range(params["ndim"]):
        out = out + interp_backward_axis_for_deriv_ROI(den[m], axis=m)
    return jnp.expand_dims(out, 0)


def deriv_f(f, filt, *, params=None, deriv_y=False):
    N = params["param"]["N"]
    is_field = isinstance(f, SF)
    values = f.params if is_field else f
    axes = fft_axes(values, params)
    F = rfftn(values, axes=axes)
    G = filt * F
    out = irfftn(G, s=N, axes=axes)
    if is_field:
        out = f.replace_params(out)
    if deriv_y:
        dy = irfftn(params["fourier"]["log_k"] * G, s=N, axes=axes)
        return out, f.replace_params(dy) if is_field else dy
    return out
