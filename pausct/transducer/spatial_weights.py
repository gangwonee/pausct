from typing import NamedTuple

import numpy as np
import jax
from jax import numpy as jnp
from pausct.base.domain import Domain
from pausct.transducer.functions import group_elements, pad_quadrature, loc2ind

# Band-limited source/sensor representation: Wise et al. (2019).
# https://doi.org/10.1121/1.5116132


def make_support_offsets(domain, tolerance):
    ndim = domain.ndim
    decay_subs = int(np.ceil(1.0 / (np.pi * tolerance)))
    lin_ind = np.arange(-decay_subs, decay_subs + 1, dtype=np.int32)

    grids = np.meshgrid(*([lin_ind] * ndim), indexing="ij")
    grid_stack = np.stack(grids, axis=-1)

    abs_offsets = np.abs(grid_stack).astype(np.int64)
    effective_offsets = np.maximum(abs_offsets, 1)

    instar = np.prod(effective_offsets, axis=-1) <= decay_subs
    supp = grid_stack[instar]

    return jnp.asarray(supp)[None, ...]


class SpatialWeights:
    def __init__(self, domain: Domain, tolerance=0.05):
        self.domain = domain

        pml_slices = tuple(slice(p, -p if p else None) for p in map(int, self.domain.pml))
        self.axes_vox = [jnp.asarray(self.domain.spatial_axis[i][pml_slices[i]]
                         / domain.dx[i], dtype=jnp.float32) for i in range(self.domain.ndim)]
        self.start_vox = jnp.stack([axis[0] for axis in self.axes_vox])[None, :]
        self.N = jnp.asarray(self.domain.non_pml_shape, dtype=jnp.int32)
        self.supp = make_support_offsets(domain, tolerance)
        self.Ns = jnp.shape(self.supp)[1]


    def _get_indices(self, points_on_element):
        inds = jnp.round(points_on_element - self.start_vox).astype(jnp.int32)
        all_nind = inds[:, None, :] + self.supp  # (Np, Ns, ndim)
        all_nind = all_nind.reshape(-1, self.domain.ndim)  # (Np * Ns, ndim)
        return all_nind

    def count_grid_points(self, points_on_element):
        all_nind = self._get_indices(points_on_element)
        valid_mask = jnp.all((all_nind >= 0) & (all_nind < self.N), axis=1)
        if self.domain.ndim == 2:
            row_hash = all_nind[:, 0] + self.N[0] * all_nind[:, 1]
        elif self.domain.ndim == 3:
            row_hash = (
                 all_nind[:, 0]
                 + self.N[0] * all_nind[:, 1]
                 + self.N[0] * self.N[1] * all_nind[:, 2]
            )
        row_hash = jnp.where(valid_mask, row_hash, -1)
        sorted_hash = jnp.sort(row_hash)

        is_new = jnp.concatenate([
             jnp.array([True]),
             sorted_hash[1:] != sorted_hash[:-1],
        ])

        count = jnp.sum((sorted_hash >= 0) & is_new).astype(jnp.int32)
        return count

    def element_weights(self, points_on_element, C, count):
        # points_on_element: (Np, ndim), voxel coordinates
    
        all_nind = self._get_indices(points_on_element)  # (Np * Ns, ndim)
    
        sorted_idx = jnp.lexsort(all_nind.T)
        all_nind = all_nind[sorted_idx]
    
        valid_mask = jnp.all(
            (all_nind >= 0) & (all_nind < self.N),
            axis=1,
        )
    
        points_on_element_repeat = jnp.repeat(
            points_on_element,
            repeats=self.Ns,
            axis=0,
        )[sorted_idx]
    
        safe_nind = jnp.clip(all_nind, 0, self.N - 1)
    
        values = jnp.prod(
            jnp.stack([
                jnp.sinc(
                    self.axes_vox[i][safe_nind[:, i]]
                    - points_on_element_repeat[:, i]
                )
                for i in range(self.domain.ndim)
            ], axis=-1),
            axis=-1,
        )

        C = jnp.repeat(C, self.Ns)[sorted_idx]
        values = values * C
    
        values = jnp.where(valid_mask, values, 0.0)
    
        is_new = jnp.any(jnp.diff(all_nind, axis=0), axis=1)
        is_new = jnp.concatenate([
            jnp.array([True]),
            is_new,
        ])
    
        valid_group_start = is_new & valid_mask
    
        group_ids = jnp.cumsum(valid_group_start) - 1
        group_ids_safe = jnp.where(valid_mask, group_ids, 0)
    
        values_padded = (
            jnp.zeros((count,), dtype=jnp.float32)
            .at[group_ids_safe]
            .add(values)
        )
    
        all_nind_to_add = jnp.where(
            valid_group_start[:, None],
            all_nind,
            0,
        )
    
        all_nind_padded = (
            jnp.zeros((count, self.domain.ndim), dtype=jnp.int32)
            .at[group_ids_safe]
            .add(all_nind_to_add)
        )
    
        local_count = jnp.sum(valid_group_start).astype(jnp.int32)
        padding_mask = jnp.arange(count) >= local_count
    
        values_padded = jnp.where(padding_mask, 0.0, values_padded)
        all_nind_padded = jnp.where(
            padding_mask[:, None],
            -1,
            all_nind_padded,
        )
    
        return all_nind_padded, values_padded

    def build(self, points_on_elements, apodization=None, quadrature_weights=None,
                *, batch_size=256, max_padding_ratio=1.1):
        # Each group: element IDs (B,), indices and weights (B, K).
        if np.prod(self.domain.N) > np.iinfo(np.int32).max:
            raise ValueError("Full-grid indices must fit in int32.")
        if np.ndim(points_on_elements[0]) == 1:
            points_on_elements = np.asarray(points_on_elements)[:, None, :]
            C = np.ones(points_on_elements.shape[:2], dtype=np.float32)
        else:
            if apodization is None:
                raise KeyError("Finite-size geometry requires 'apodization'.")
            if quadrature_weights is None:
                raise KeyError("Finite-size geometry requires 'quadrature_weights'.")
            if not len(points_on_elements) == len(apodization) == len(quadrature_weights):
                raise ValueError("Quadrature data must have the same number of elements.")
            apodization = [np.asarray(a, dtype=np.float32) for a in apodization]
            quadrature_weights = [np.asarray(w, dtype=np.float32) for w in quadrature_weights]
            if any(a.shape != (len(p),) or w.shape != (len(p),)
                   for p, a, w in zip(points_on_elements, apodization, quadrature_weights)):
                raise ValueError("Apodization and quadrature weights must match each element's points.")
            if not np.allclose(
                [w.sum() for w in quadrature_weights], 1.0,
                rtol=1e-5, atol=1e-6,
            ):
                raise ValueError("quadrature_weights must sum to one for each element.")

            C = [a * w for a, w in zip(apodization, quadrature_weights)]

        points_on_elements = [np.asarray(p, dtype=np.float32) for p in points_on_elements]
        if any(p.ndim != 2 or p.shape[1] != self.domain.ndim for p in points_on_elements):
            raise ValueError("Each element's positions must have shape (Nq, ndim).")
        nq = np.array([len(p) for p in points_on_elements])
        batches = group_elements(nq, batch_size, max_padding_ratio)
        counts = np.empty(len(nq), dtype=np.int32)
        for elements in batches:
            points, _ = pad_quadrature(points_on_elements, C, elements)
            points = jnp.asarray(points) / self.domain.dx
            counts[elements] = np.asarray(jax.vmap(self.count_grid_points)(points))

        batches = [elements[group] for elements in batches
                   for group in group_elements(counts[elements], batch_size, max_padding_ratio)]

        all_indices = []
        all_values = []
        for elements in batches:
            local_count = int(np.max(counts[elements]))
            points, coefficients = pad_quadrature(points_on_elements, C, elements)
            inds, weights = jax.vmap(
                self.element_weights,
                in_axes=(0, 0, None),
            )(
                jnp.asarray(points) / self.domain.dx,
                jnp.asarray(coefficients),
                local_count,
            )
            inds = np.asarray(jax.device_get(inds))
            weights = np.asarray(jax.device_get(weights))

            valid = np.all(inds >= 0, axis=-1) & (weights != 0)
            rows = np.broadcast_to(elements[:, None], weights.shape)[valid]
            cols = np.ravel_multi_index(
                (inds[valid] + np.asarray(self.domain.pml)).T,
                self.domain.N,
            ).astype(np.int32)
            all_indices.append(np.stack((rows, cols), axis=1))
            all_values.append(weights[valid])

        indices = np.concatenate(all_indices, axis=0)
        values = np.concatenate(all_values, axis=0)
        order = np.lexsort((indices[:, 1], indices[:, 0]))
        indices, values = indices[order], values[order]
        counts = np.bincount(indices[:, 0], minlength=len(points_on_elements))
        starts = np.cumsum(counts) - counts
        groups = []
        for elements in group_elements(counts, batch_size, max_padding_ratio):
            width = int(counts[elements].max())
            inds = np.full((len(elements), width), -1, dtype=np.int32)
            weights = np.zeros((len(elements), width), dtype=np.float32)
            for row, element in enumerate(elements):
                n = counts[element]
                sl = slice(starts[element], starts[element] + n)
                inds[row, :n] = indices[sl, 1]
                weights[row, :n] = values[sl]
            groups.append((jnp.asarray(elements), jnp.asarray(inds), jnp.asarray(weights)))

        return tuple(groups)


class GridPointIndices(NamedTuple):
    inds: tuple

    @property
    def count(self):
        return len(self.inds[0])


class InterpolationCoefficients(NamedTuple):
    groups: tuple
    batch_size: int
    element_scale: object = 1.0

    @property
    def count(self):
        return sum(len(elements) for elements, _, _ in self.groups)


def prepare_point_indices(domain, positions):
    return GridPointIndices(tuple(loc2ind(domain, positions).T))


def prepare_point_interpolation(domain, positions, *,
                                tolerance=0.05, batch_size=256):
    groups = SpatialWeights(domain, tolerance).build(positions, batch_size=batch_size)
    return InterpolationCoefficients(groups, batch_size)


def prepare_aperture_interpolation(domain, apertures, *, pointwise=False,
                                   tolerance=0.05, batch_size=256):
    if pointwise:
        counts = [len(p) for p in apertures['positions']]
        weights = np.concatenate([a*w for a, w in zip(
            apertures['apodization'], apertures['quadrature_weights'])])
        apertures = {
            'positions': np.concatenate(apertures['positions'])[:, None, :],
            'apodization': weights[:, None],
            'quadrature_weights': np.ones((len(weights), 1), dtype=np.float32),
            'measure': np.repeat(apertures['measure'], counts),
            'element_dim': apertures['element_dim'],
        }
    positions = apertures['positions']
    groups = SpatialWeights(domain, tolerance).build(
        positions, apertures.get('apodization'), apertures.get('quadrature_weights'),
        batch_size=batch_size,
    )
    scale = None
    if 'measure' in apertures:
        dx = np.asarray(domain.dx)
        unit_measure = np.power(np.prod(dx), np.float32(apertures['element_dim'] / domain.ndim))
        scale = np.broadcast_to(np.asarray(apertures['measure'], dtype=np.float32),
                                (len(positions),)) / unit_measure
        scale = jnp.asarray(scale, dtype=jnp.float32)
    return InterpolationCoefficients(groups, batch_size, scale)
