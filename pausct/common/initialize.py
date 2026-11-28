from jax import numpy as jnp


def _fftfreq_f32(n: int, d):
    d = jnp.asarray(d, jnp.float32)
    if n % 2 == 0:
        k = jnp.concatenate([
            jnp.arange(0, n//2, dtype=jnp.float32),
            jnp.arange(-n//2, 0, dtype=jnp.float32),
        ])
    else:
        m = (n - 1) // 2
        k = jnp.concatenate([
            jnp.arange(0, m + 1, dtype=jnp.float32),
            jnp.arange(-m, 0, dtype=jnp.float32),
        ])
    return k / (n * d)

def _rfftfreq_f32(n: int, d):
    d = jnp.asarray(d, jnp.float32)
    k = jnp.arange(0, n//2 + 1, dtype=jnp.float32)
    return k / (n * d)

def _grid_operators(N, dx):
    ndim = len(N)
    two_pi = jnp.float32(2 * jnp.pi)
    k_vec = []
    for i, (n, delta) in enumerate(zip(N, dx)):
        if i == ndim - 1:
            k = _rfftfreq_f32(n, delta) * two_pi
        else:
            k = _fftfreq_f32(n, delta) * two_pi
        k_vec.append(k)

    op_grid = {}

    for direction in (1, -1):
        ops = []
        for ax, (k1d, delta) in enumerate(zip(k_vec, dx)):
            delta = jnp.float32(delta)
            phase = jnp.exp(1j * k1d * (direction * delta / 2))
            op1d = 1j * k1d * phase

            shp = [1] * ndim
            shp[ax] = op1d.shape[0]
            ops.append(op1d.reshape(shp))

        op_grid[direction] = tuple(ops)
    return k_vec, op_grid
