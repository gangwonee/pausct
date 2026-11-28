from jax import numpy as jnp
from pausct.base.field import SpatialField as SF
from pausct.common.pml import make_pml


def apply_pml(field:SF, pml:tuple, *, inverse=False) -> SF:
    op = jnp.divide if inverse else jnp.multiply
    return field.replace_params(jnp.stack([
        op(field.params[m], p) for m, p in enumerate(pml)
    ], axis=0))
