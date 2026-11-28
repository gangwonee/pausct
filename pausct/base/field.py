from typing import Union
from pausct.base.domain import Domain
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import device_get
from jax.lax import dynamic_slice
from .utils import to_Full, expand
# params: (components, *N)
## N = 1 for scalar fields or N= ndim for vector fields
Array = Union[np.ndarray, jnp.ndarray]
class SpatialField(eqx.Module):
    params: Array
    domain: Domain
    back: float = 0.0

    def __check_init__(self):
        if not isinstance(self.params, Array): 
            raise ValueError("params cannot be a scalar or None")
        params = jnp.asarray(self.params, dtype=jnp.float32)
        params = expand(params, self.domain.ndim)
        params = to_Full(params, self.domain, self.back)
        object.__setattr__(self, "params", params)

    def replace_params(self, new_params: Array):
        new_params = expand(jnp.asarray(new_params, dtype=jnp.float32), self.domain.ndim)
        return eqx.tree_at(lambda x: x.params, self, new_params)

    @property
    def toNP(self):
        return device_get(self.params)

    @property
    def shape(self):
        return self.params.shape

    @property
    def ndim(self):
        return self.params.ndim

    @property
    def dtype(self):
        return self.params.dtype

    def _binary_op(self, other, op, reverse=False):
        a, b = self.params, other.params if isinstance(other, SpatialField) else other
        if reverse:
            a, b = b, a
        return self.replace_params(op(a, b))

    def __add__(self, other): return self._binary_op(other, jnp.add)
    def __radd__(self, other): return self.__add__(other)

    def __sub__(self, other): return self._binary_op(other, jnp.subtract)
    def __rsub__(self, other): return self._binary_op(other, jnp.subtract, reverse=True)

    def __mul__(self, other): return self._binary_op(other, jnp.multiply)
    def __rmul__(self, other): return self.__mul__(other)

    def __truediv__(self, other): return self._binary_op(other, jnp.divide)
    def __rtruediv__(self, other): return self._binary_op(other, jnp.divide, reverse=True)

    def __neg__(self): return self.replace_params(jnp.negative(self.params))
    def __abs__(self): return self.replace_params(jnp.abs(self.params))

    def __pow__(self, other): return self._binary_op(other, jnp.power)
    def __rpow__(self, other): return self._binary_op(other, jnp.power, reverse=True)

    @property
    def ROI(self) -> jnp.ndarray:
        start = (0,) + self.domain.roi_lo
        return dynamic_slice(self.params, start, (self.shape[0],) + self.domain.roi_shape)

    @property
    def ROILeft(self) -> jnp.ndarray:
        start = (0,) + tuple(i-1 for i in self.domain.roi_lo)
        shape = (self.shape[0],) + tuple(n+1 for n in self.domain.roi_shape)
        return dynamic_slice(self.params, start, shape)


    @property
    def non_pml(self) -> jnp.ndarray:
        start = (0,) + tuple(p for p in self.domain.pml)
        return dynamic_slice(self.params, start, (self.shape[0],) + self.domain.non_pml_shape)
