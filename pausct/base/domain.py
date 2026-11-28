from typing import Tuple
import jax.numpy as jnp
import equinox as eqx
import numpy as np
from jax.tree_util import register_pytree_node_class
# Inspired by j-Wave (v0.2.0).
ROI = Tuple[Tuple[int, int], ...]
PadWidth = Tuple[Tuple[int, int], ...]

class Domain(eqx.Module):
    N: Tuple[int, ...] = eqx.field(static=True)
    dx_tuple: Tuple[float, ...] = eqx.field(static=True)
    pml: Tuple[int, ...] = eqx.field(static=True)
    offsets: Tuple[float, ...] = eqx.field(static=True)
    roi: ROI | None = eqx.field(default=None, static=True)

    _ndim: int = eqx.field(init=False, static=True)
    _roi_shape: Tuple[int, ...] = eqx.field(init=False, static=True)
    _non_pml_shape: Tuple[int, ...] = eqx.field(init=False, static=True)
    _padwidth_roi: PadWidth = eqx.field(init=False, static=True)
    _padwidth_pml: PadWidth = eqx.field(init=False, static=True)
    _roi_lo: Tuple[int, ...] = eqx.field(init=False, static=True)

    _dx: jnp.ndarray = eqx.field(init=False)

    def __init__(self, N, dx, pml, offsets, roi=None):
        N = tuple(N)
        ndim = len(N)
        dx = tuple(dx)
        pml, offsets = tuple(pml), tuple(offsets)
        roi = ((0, 0),)*ndim if roi is None else tuple(map(tuple, roi))
        if ndim not in (2, 3) or any(len(x) != ndim for x in (dx, pml, offsets, roi)):
            raise ValueError("N, dx, pml, offsets and roi must have matching 2D/3D dimensions")
        if any(len(f) != 2 for f in roi):
            raise ValueError("Each ROI entry must be a (left, right) pair")
        if any(not isinstance(n, (int, np.integer)) for x in (N, pml, *roi) for n in x):
            raise ValueError("N, pml and roi must use integer grid counts")
        if not np.isfinite(offsets).all():
            raise ValueError("offsets must be finite")
        roi = tuple((a+p, b+p) for (a, b), p in zip(roi, pml))
        if any(n < 0 for f in roi for n in f):
            raise ValueError("ROI must stay within the full grid")

        object.__setattr__(self, "N", N)
        object.__setattr__(self, "dx_tuple", dx)
        object.__setattr__(self, "pml", pml)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "roi", roi)

        object.__setattr__(self, "_ndim", ndim)
        object.__setattr__(self, "_roi_shape", tuple(n - f[0] - f[1] for n, f in zip(N, roi)))
        object.__setattr__(self, "_non_pml_shape", tuple(n - 2 * p for n, p in zip(N, self.pml)))

        object.__setattr__(self, "_padwidth_roi", ((0, 0),) + roi)
        object.__setattr__(self, "_padwidth_pml", ((0, 0),) + tuple((p,p) for p in self.pml))

        object.__setattr__(self, "_roi_lo", tuple(f[0] for f in roi))
        object.__setattr__(self, "_dx", jnp.asarray(self.dx_tuple, dtype=jnp.float32))


    @property
    def roi_lo(self):
        return self._roi_lo 

    @property
    def dx(self):
        return self._dx 

    @property
    def padwidth_roi(self):
        return self._padwidth_roi

    @property
    def padwidth_pml(self):
        return self._padwidth_pml

    @property
    def roi_shape(self):
        return self._roi_shape

    @property
    def non_pml_shape(self):
        return self._non_pml_shape

    @property
    def ndim(self):
        return self._ndim

    @property
    def spatial_axis(self):
        return [
            jnp.arange(self.N[i], dtype=jnp.float32) * self._dx[i] + self.offsets[i]
            for i in range(self._ndim)
        ]

    @property
    def grid(self):
        return jnp.stack(jnp.meshgrid(*self.spatial_axis, indexing="ij"), axis=-1).astype(jnp.float32)

@register_pytree_node_class
class TimeAxis:
    dt: float
    Nt: int

    def __init__(self, dt, Nt):
        self.dt = np.float32(dt)
        self.Nt = Nt

    def tree_flatten(self):
        children = ()
        aux = (self.dt, self.Nt)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        dt, Nt = aux
        return cls(dt, Nt)

    def to_array(self):
        out_steps = jnp.arange(0, self.Nt + 1, dtype=jnp.float32)
        return out_steps * self.dt
