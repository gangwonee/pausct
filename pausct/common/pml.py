from jax import ensure_compile_time_eval, lax, numpy as jnp
from pausct.base.medium import Medium


# PML profile adapted from j-Wave; per-axis widths and dx, fixed med.ref.
# Modified from https://github.com/ucl-bug/jwave/blob/main/jwave/acoustics/pml.py

def make_pml(med:Medium, dt, *, exponent=4.0, alpha_max=40.0, coord_shift=0.0) -> tuple:
    N, dx, pml_size = med.domain.N, med.domain.dx, med.domain.pml
    ndim = med.domain.ndim
    with ensure_compile_time_eval():
        exponent = jnp.float32(exponent)
        coord_shift = jnp.float32(coord_shift)
        x_left, x_right = [], []
        for width in pml_size:
            left = jnp.arange(width, 0, -1, dtype=jnp.float32)
            right = jnp.arange(1, width + 1, dtype=jnp.float32)
            x_left.append(((left - coord_shift) / width)**exponent if width else left)
            x_right.append(((right + coord_shift) / width)**exponent if width else right)
    alpha_max = jnp.float32(alpha_max)
    ref = lax.stop_gradient(med.ref)

    pml = []
    for m, (n, width) in enumerate(zip(N, pml_size)):
        p = jnp.ones(n, jnp.float32)
        scale = ref * (dt / dx[m] / 2)
        if width:
            p = p.at[:width].set(jnp.exp(-alpha_max * x_left[m] * scale))
            p = p.at[-width:].set(jnp.exp(-alpha_max * x_right[m] * scale))
        shape = [1] * ndim
        shape[m] = n
        pml.append(p.reshape(shape))
    return tuple(pml)
