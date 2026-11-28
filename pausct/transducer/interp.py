import numpy as np
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

@register_pytree_node_class
class TimeInterp:
    # (..., Nt, Nr), time axis is always -2
    def __init__(self, t_src, t_dst):
        t_src = np.asarray(t_src, dtype=np.float32)
        t_dst = np.asarray(t_dst, dtype=np.float32)

        self.Ns = len(t_src)
        self.Nd = len(t_dst)

        i = np.searchsorted(t_src, t_dst, side="right") - 1
        i = np.clip(i, 0, self.Ns - 2).astype(np.int32)
        a = (t_dst - t_src[i]) / (t_src[i + 1] - t_src[i])

        inds = i[:, None] + np.arange(-1, 3, dtype=np.int32)[None, :]
        inds = np.clip(inds, 0, self.Ns - 1)

        a2 = a * a
        a3 = a2 * a
        weights = np.stack([
            -0.5 * a + a2 - 0.5 * a3,
            1.0 - 2.5 * a2 + 1.5 * a3,
            0.5 * a + 2.0 * a2 - 1.5 * a3,
            -0.5 * a2 + 0.5 * a3,
        ], axis=1)

        self.inds = jnp.asarray(inds)
        self.weights = jnp.asarray(weights)

    def tree_flatten(self):
        return (self.inds, self.weights), {"Ns": self.Ns, "Nd": self.Nd}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        obj.inds, obj.weights = children
        obj.Ns = aux_data["Ns"]
        obj.Nd = aux_data["Nd"]

        return obj

    def _weight_shape(self, ndim):
        return (1,) * (ndim - 2) + (self.Nd, 4, 1)

    def forward(self, x):
        x = jnp.asarray(x)
        weights = self.weights.reshape(self._weight_shape(x.ndim))
        return jnp.sum(weights * x[..., self.inds, :], axis=-2)

    def adjoint(self, y):
        y = jnp.asarray(y)

        out_shape = y.shape[:-2] + (self.Ns, y.shape[-1])
        weights = self.weights.reshape(self._weight_shape(y.ndim))
        weighted = weights * y[..., :, None, :]
        x_adj = jnp.zeros(out_shape, dtype=weighted.dtype)

        for k in range(4):
            x_adj = x_adj.at[..., self.inds[:, k], :].add(weighted[..., :, k, :])

        return x_adj
