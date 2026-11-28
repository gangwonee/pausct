from jax import lax, numpy as jnp
from jax.tree_util import register_pytree_node_class
from pausct.base.domain import Domain
from pausct.base.field import SpatialField as SF
from pausct.transducer.functions import gather_elements, scatter_elements
from pausct.transducer.spatial_weights import prepare_point_indices


def _prepare_source(wavelet, domain: Domain, dt, vp_water, source_mode, normal_vectors):
    dx = domain.dx
    dt = jnp.float32(dt)
    vp_water = lax.stop_gradient(jnp.float32(vp_water))
    wavelet = jnp.asarray(wavelet, dtype=jnp.float32)
    if wavelet.ndim == 2 and wavelet.shape[0] == 1:
        wavelet = wavelet[0]

    if source_mode == "pressure":
        dx_denom = jnp.prod(dx) ** jnp.float32(1 / domain.ndim)
        scale = 2 * dt / domain.ndim / vp_water / dx_denom
        source_scale = scale
    elif source_mode == "velocity":
        if normal_vectors is None:
            raise KeyError("Velocity source requires 'normal_vectors'.")
        directions = jnp.asarray(normal_vectors, dtype=jnp.float32)
        directions = directions / jnp.linalg.norm(directions, axis=1, keepdims=True)
        dx_denom = jnp.full_like(dx, jnp.prod(dx) ** jnp.float32(1 / domain.ndim))
        scale = 2 * vp_water * dt / dx_denom
        source_scale = directions * scale
    else:
        raise ValueError(f"Unknown source mode: {source_mode}")

    source = wavelet.T[:, :, None] if wavelet.ndim == 2 else wavelet[:, None, None]
    if source_mode == "velocity":
        source = source * directions[None, :, :] * scale[None, None, :]
    else:
        source = source * scale
    return source, source_scale, wavelet.ndim == 1


@register_pytree_node_class
class OnGridPointTransmit:
    def __init__(self, domain: Domain, coeffs, waveform, dt, vp_water,
                 source_mode="pressure", source_kspace_correction=True,
                 normal_vectors=None, shared=False):
        if shared:
            self.b = None
        elif hasattr(coeffs, 'inds'):
            self.b = coeffs.inds
        else:
            self.b = prepare_point_indices(domain, coeffs).inds
        self.shared_spatial = shared
        self.source_mode = source_mode
        self.source_kspace_correction = source_kspace_correction
        self.ndim = domain.ndim

        self.source, self.source_scale, self.shared_waveform = _prepare_source(
            waveform, domain, dt, vp_water, source_mode, normal_vectors)
        self.Nts = int(self.source.shape[0])

    def tree_flatten(self):
        children = (self.b, self.source_scale, self.source)
        aux = (self.Nts, self.source_mode, self.source_kspace_correction, self.ndim, self.shared_waveform, self.shared_spatial)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.Nts, obj.source_mode, obj.source_kspace_correction,
         obj.ndim, obj.shared_waveform, obj.shared_spatial) = aux
        obj.Nts = int(obj.Nts)
        obj.b, obj.source_scale, obj.source = children
        return obj

    def __call__(self, p: SF, n, source_weights, check_bounds=True):
        # source_weights: (Ns,)
        # p: (ndim, *N)
        # self.b: (ndim, Ns)
        # self.source: (Nts, 1 or Ns, 1 for pressure or ndim for velocity)
        def add_source(p_):
            add_term = self.source[n] * source_weights[:, None]
            if self.source_mode == "pressure":
                updated = p_.params.at[(slice(None),) + self.b].add(add_term.T)
            else:
                updated = p_.params
                for component in range(self.ndim):
                    updated = updated.at[(component,) + self.b].add(add_term[:, component])
            return p_.replace_params(updated)

        if not check_bounds:
            return add_source(p)

        return lax.cond(n < self.Nts, add_source, lambda p_: p_, p)

    def waveform_adjoint(self, p: SF, source_weights):
        values = p.params[(slice(None),) + self.b].T
        if self.source_mode == "pressure":
            values = jnp.sum(values, axis=-1) * self.source_scale
        else:
            values = jnp.sum(values * self.source_scale, axis=-1)
        values = values * source_weights
        return jnp.sum(values) if self.shared_waveform else values


class _WeightedTransmit:
    def __init__(self, domain, coeffs, waveform, dt, vp_water,
                 source_mode="pressure", source_kspace_correction=True,
                 normal_vectors=None, batch_size=256, shared=False):
        if coeffs.element_scale is None:
            raise ValueError("Transmit spatial coefficients need an element scale.")
        self.element_scale = coeffs.element_scale
        self.shared_spatial = shared
        self.groups = None if shared else coeffs.groups
        self.batch_size = batch_size
        self.source_mode = source_mode
        self.source_kspace_correction = source_kspace_correction
        self.source, self.source_scale, self.shared_waveform = _prepare_source(
            waveform, domain, dt, vp_water, source_mode, normal_vectors)
        self.Nts = int(self.source.shape[0])

    def tree_flatten(self):
        children = (self.groups, self.source_scale, self.source, self.element_scale)
        aux = (
            self.batch_size,
            self.Nts,
            self.source_mode,
            self.source_kspace_correction,
            self.shared_waveform,
            self.shared_spatial,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.batch_size, obj.Nts, obj.source_mode, obj.source_kspace_correction,
         obj.shared_waveform, obj.shared_spatial) = aux
        obj.Nts = int(obj.Nts)
        obj.groups, obj.source_scale, obj.source, obj.element_scale = children
        return obj

    def __call__(self, p: SF, n, source_weights, check_bounds=True):
        # source_weights: (Ns,)
        # p: (ndim, *N)
        # self.source: (Nts, 1 or Ns, 1 for pressure or ndim for velocity)
        source_weights = source_weights * self.element_scale
        def add_source(p_):
            updated = scatter_elements(
                self.groups, p_.params.reshape(p_.params.shape[0], -1).T,
                self.source[n] * source_weights[:, None])
            return p_.replace_params(updated.T.reshape(p_.params.shape))

        if not check_bounds:
            return add_source(p)
        return lax.cond(n < self.Nts, add_source, lambda p_: p_, p)

    def waveform_adjoint(self, p: SF, source_weights):
        source_weights = source_weights * self.element_scale
        values = gather_elements(self.groups, p.params.reshape(p.params.shape[0], -1).T, batch_size=self.batch_size)
        if self.source_mode == "pressure":
            values = jnp.sum(values, axis=-1) * self.source_scale
        else:
            values = jnp.sum(values * self.source_scale, axis=-1)
        values = values * source_weights
        return jnp.sum(values) if self.shared_waveform else values


@register_pytree_node_class
class OffGridPointTransmit(_WeightedTransmit):
    pass


@register_pytree_node_class
class FiniteSizeTransmit(_WeightedTransmit):
    pass
