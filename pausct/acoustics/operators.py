import jax.numpy as jnp
from pausct.base.field import SpatialField as SF
from pausct._fft import rfftn, irfftn
from pausct.common.operators import (
    interp_forward_axis, interp_backward_axis_for_deriv_ROI,
    spatial_shift, spatial_shift_sum_ROI, deriv_f,
)


def deriv_s(f, direction: int, *, params=None):
    N, ndim, k_space= params["param"]["N"], params["param"]["ndim"],params["fourier"]["k_space_op"] 
    opg = params["fourier"]["op_grid"][direction]
    F = rfftn(f.params[0], axes=tuple(range(ndim)))
    F = k_space * F
    out = [irfftn(opg[m] * F, s=N)
           for m in range(ndim)]
    return f.replace_params(jnp.stack(out, axis=0))

def deriv_v(f, direction: int, *, params=None):
    N, ndim, k_space = params["param"]["N"], params["param"]["ndim"], params["fourier"]["k_space_op"]
    opg = params["fourier"]["op_grid"][direction] 
    out = []
    for m in range(ndim):
        Fv = rfftn(f.params[m], axes=tuple(range(ndim)))
        G = opg[m] * k_space * Fv
        out.append(irfftn(G, s=N))
    return f.replace_params(jnp.stack(out, axis=0))

def divergence(f, *, params=None):
    N, ndim = params["param"]["N"], params["param"]["ndim"]
    opg, k_space = params["fourier"]["op_grid"][-1], params["fourier"]["k_space_op"]
    G = 0
    for m in range(ndim):
        F = rfftn(f.params[m], axes=tuple(range(ndim)))
        G = G + opg[m] * F
    out = irfftn(k_space * G, s=N)
    return f.replace_params(jnp.expand_dims(out, 0))

def apply_source_kappa(source: SF, *, params=None):
    N, ndim = params["param"]["N"], params["param"]["ndim"]
    source_kappa = params["fourier"]["source_kappa"]
    axes = tuple(range(1, ndim + 1))
    source_f = rfftn(source.params, axes=axes)
    corrected = irfftn(
        source_f * source_kappa,
        s=N,
        axes=axes,
    )
    return source.replace_params(corrected)

def sum_over_dims_params(x_params: jnp.ndarray):
    return jnp.sum(x_params, axis=0, keepdims=True)

def sum_over_dims(x:SF):
    return x.replace_params(sum_over_dims_params(x.params))
