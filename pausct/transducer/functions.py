import numpy as np
from jax import numpy as jnp, vmap
from jax.tree_util import tree_map
from pausct.base.domain import Domain

def batched_vmap(function, arrays, batch_size):
    if isinstance(arrays, (tuple, list)):
        arrays = tuple(arrays)
    else:
        arrays = (arrays,)

    n = arrays[0].shape[0]
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("All input arrays must have the same size on axis=0.")

    results = []
    vmapped_fn = vmap(function)
    for start in range(0, n, batch_size):
        batches = [a[start:start + batch_size] for a in arrays]
        results.append(vmapped_fn(*batches))
    return tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *results)

def group_elements(counts, batch_size=256, max_padding_ratio=1.1):
    groups = []
    batch = []
    total = 0
    for element in np.argsort(counts, kind="stable"):
        count = int(counts[element])
        new_total = total + count
        new_size = len(batch) + 1
        if batch and (len(batch) == batch_size or
                      new_size * count > max_padding_ratio * new_total):
            groups.append(np.asarray(batch, dtype=np.int32))
            batch = []
            total = 0
        batch.append(element)
        total += count
    if batch:
        groups.append(np.asarray(batch, dtype=np.int32))
    return groups


def pad_quadrature(points, coefficients, elements):
    width = max(len(points[e]) for e in elements)
    p = np.empty((len(elements), width, points[0].shape[1]), dtype=np.float32)
    c = np.zeros((len(elements), width), dtype=np.float32)
    for row, e in enumerate(elements):
        n = len(points[e])
        p[row] = points[e][0]
        p[row, :n] = points[e]
        c[row, :n] = coefficients[e]
    return p, c


def gather_elements(groups, p,*, batch_size=256):
    # p: (Ngrid, components).
    values = []
    elements = []
    for e, inds, weights in groups:
        single = lambda w, i: jnp.sum(
            w[:, None] * jnp.where((i >= 0)[:, None], p[i], 0.0), axis=0)
        values.append(batched_vmap(single, (weights, inds), batch_size))
        elements.append(e)
    values = jnp.concatenate(values)
    return jnp.zeros_like(values).at[jnp.concatenate(elements)].set(values)

def scatter_elements(groups, p, r):
    # p: (Ngrid, components); r: (Nelements, components).
    indices, updates = [], []
    for e, inds, weights in groups:
        indices.append(inds.reshape(-1))
        updates.append((weights[..., None] * r[e, None, :]).reshape(-1, r.shape[-1]))
    return p.at[jnp.concatenate(indices)].add(jnp.concatenate(updates))

def loc2ind(domain:Domain, loc):
    indices = np.rint((np.asarray(loc) - domain.offsets) / domain.dx_tuple)
    return np.clip(indices, 0, np.asarray(domain.N) - 1).astype(np.int32)
