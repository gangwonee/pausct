import jax
import jax.numpy as jnp
import numpy as np
from .derivative import SpatialDerivative
# Follows UNLocBox...

class proj_box:
    def __init__(self, lb=None, ub=None, support=None, background=0):
        if support is not None:
            lb = np.where(support, -np.inf if lb is None else lb, background)
            ub = np.where(support, np.inf if ub is None else ub, background)
        self.lb = None if lb is None else np.asarray(lb, dtype=np.float32)
        self.ub = None if ub is None else np.asarray(ub, dtype=np.float32)
        if self.lb is not None and self.ub is not None and np.any(self.lb > self.ub):
            raise ValueError("Lower bounds must not exceed upper bounds.")

    def _eval(self, x):
        x = np.asarray(x)
        if self.lb is not None and not np.all(x >= self.lb):
            return np.float32(np.inf)
        if self.ub is not None and not np.all(x <= self.ub):
            return np.float32(np.inf)
        return np.float32(0)

    def _prox(self, x):
        x = np.asarray(x)
        if self.lb is not None:
            x = np.maximum(x, self.lb)
        if self.ub is not None:
            x = np.minimum(x, self.ub)
        return x


# TV proximal map: Beck and Teboulle, Algorithm FGP,
# IEEE Trans. Image Process. 18 (2009), 2419-2434.
# https://doi.org/10.1109/TIP.2009.2028250


class TVpenalty:
    def __init__(self, N, _proj=None, maxiter=100, erel=1e-5, bg_val=0, dx=1):
        self.D = SpatialDerivative(N, dx=dx)
        self.proj = _proj._prox if _proj is not None else lambda x: x
        self.indicator = _proj._eval if _proj is not None else lambda x: np.float32(0)
        self.lb = _proj.lb if _proj is not None else None
        self.ub = _proj.ub if _proj is not None else None
        self.maxiter = maxiter
        self.erel = np.float32(erel)
        self.bg_val = np.float32(bg_val)
        self.scale = np.float32(1 / (4 * len(N))) / (self.D.scale * self.D.scale)
        self._solve = jax.jit(self._solve)

    def _project(self, x):
        if self.lb is not None:
            x = jnp.maximum(x, self.lb)
        if self.ub is not None:
            x = jnp.minimum(x, self.ub)
        return x

    def _grad(self, x):
        return tuple(self.D.scale * jnp.diff(x, axis=i) for i in range(self.D.ndim))

    def _div(self, fields):
        out = jnp.zeros(self.D.shape, fields[0].dtype)
        for i, field in enumerate(fields):
            padding = [(0, 0)] * self.D.ndim
            padding[i] = (0, 1)
            out -= jnp.pad(field, padding)
            padding[i] = (1, 0)
            out += jnp.pad(field, padding)
        return self.D.scale * out

    def Pp(self, fields):
        squared = jnp.zeros(self.D.shape, fields[0].dtype)
        for i, field in enumerate(fields):
            padding = [(0, 0)] * self.D.ndim
            padding[i] = (0, 1)
            squared += jnp.pad(field * field, padding)
        norm = jnp.maximum(jnp.sqrt(squared), 1)
        return tuple(field / norm[region] for field, region in zip(fields, self.D.slices))

    def _eval(self, x):
        return self.D.tvnorm(x) + self.indicator(x)

    def _solve(self, x, weight):
        sol = self._project(x)
        dual = tuple(jnp.zeros_like(x[region]) for region in self.D.slices)
        state = (jnp.int32(0), sol, dual, dual, jnp.float32(1), jnp.float32(jnp.inf))
        scale = self.scale / weight

        def condition(state):
            iteration, _, _, _, _, error = state
            return (iteration < self.maxiter) & ((iteration == 0) | ~(error <= self.erel))

        def advance(state):
            iteration, previous, dual, momentum, t, _ = state
            grad = self._grad(self._project(x - weight * self._div(momentum)))
            updated = self.Pp(tuple(r + scale * g for r, g in zip(momentum, grad)))
            sol = self._project(x - weight * self._div(updated))
            change = jnp.max(jnp.abs(sol - previous))
            magnitude = jnp.max(jnp.abs(sol - self.bg_val))
            error = jnp.where(magnitude == 0, jnp.where(change == 0, 0., jnp.inf), change / magnitude)
            next_t = (1 + jnp.sqrt(1 + 4 * t * t)) / 2
            momentum = tuple(p + (t - 1) / next_t * (p - old) for p, old in zip(updated, dual))
            return iteration + 1, sol, updated, momentum, next_t, error

        return jax.lax.while_loop(condition, advance, state)[1]

    def _prox(self, xi, _lambda):
        xi = np.asarray(xi, dtype=np.float32)
        weight = np.float32(_lambda)
        if weight < 0:
            raise ValueError("TV weight must be nonnegative.")
        if weight == 0:
            return self.proj(xi)
        return np.array(self._solve(xi, weight))
