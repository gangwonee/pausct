import jax
from jax import numpy as jnp


class half_squared_sum:
    # receiver_weights broadcasts to pred.shape[1:].

    @staticmethod
    def eval(pred, meas, receiver_weights=None):
        w = jnp.asarray(1 if receiver_weights is None else receiver_weights, dtype=pred.dtype)
        return 0.5 * jnp.sum(w * jnp.square(pred - meas))

    @staticmethod
    def grad(pred, meas, receiver_weights=None):
        w = jnp.asarray(1 if receiver_weights is None else receiver_weights, dtype=pred.dtype)
        return w * (pred - meas)

    @staticmethod
    def eval_grad(pred, meas, receiver_weights=None):
        w = jnp.asarray(1 if receiver_weights is None else receiver_weights, dtype=pred.dtype)
        res = pred - meas
        return 0.5 * jnp.sum(w * jnp.square(res)), w * res


class CustomObjective:

    def __init__(self, objective, grad=None):
        self.eval = objective
        self._grad = grad
        self._eval_grad = jax.value_and_grad(objective) if grad is None else None

    def eval_grad(self, pred, meas, **kwargs):
        if self._grad is None:
            return self._eval_grad(pred, meas, **kwargs)
        return self.eval(pred, meas, **kwargs), self._grad(pred, meas, **kwargs)
