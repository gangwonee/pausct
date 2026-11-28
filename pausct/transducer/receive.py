from jax import numpy as jnp
from jax.tree_util import register_pytree_node_class
from pausct.base.field import SpatialField as SF
from pausct.transducer.functions import gather_elements, scatter_elements
from pausct.transducer.spatial_weights import prepare_point_indices, prepare_aperture_interpolation


@register_pytree_node_class
class OnGridPointReceive:
    def __init__(self, domain, positions):
        self.inds = prepare_point_indices(domain, positions).inds

    @property
    def count(self):
        return len(self.inds[0])

    def tree_flatten(self):
        return (self.inds,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.inds, = children
        return obj

    def forward(self, p: SF):
        return p.params[0][self.inds]

    def adjoint(self, p: SF, r: jnp.ndarray):
        update = p.params[0].at[self.inds].add(r)
        return p.replace_params(update[None, ...])


class _WeightedReceive:
    def __init__(self, groups, batch_size=256, element_scale=None,
                 spatiotemporal_response=None):
        self.groups = groups
        self.spatiotemporal_response = spatiotemporal_response
        self.batch_size = batch_size
        self.element_scale = element_scale

    @property
    def count(self):
        if self.spatiotemporal_response is not None:
            return len(self.spatiotemporal_response.counts)
        return sum(len(elements) for elements, _, _ in self.groups)

    def tree_flatten(self):
        return (self.groups, self.element_scale, self.spatiotemporal_response), self.batch_size

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.groups, obj.element_scale, obj.spatiotemporal_response = children
        obj.batch_size = aux
        return obj

    def forward(self, p: SF):
        return gather_elements(self.groups, p.params.reshape(-1, 1), batch_size=self.batch_size)[:, 0]

    def adjoint(self, p: SF, r: jnp.ndarray):
        update = scatter_elements(self.groups, p.params.reshape(-1, 1), r[:, None])
        return p.replace_params(update.reshape(p.params.shape))


@register_pytree_node_class
class OffGridPointReceive(_WeightedReceive):
    def __init__(self, point_coeffs):
        super().__init__(point_coeffs.groups, point_coeffs.batch_size,
                         point_coeffs.element_scale)


@register_pytree_node_class
class FiniteApertureReceive(_WeightedReceive):
    def __init__(self, domain, apertures, *, spatiotemporal_response=None,
                 tolerance=0.05, batch_size=256):
        if spatiotemporal_response is not None and spatiotemporal_response.counts != tuple(
                len(p) for p in apertures['positions']):
            raise ValueError('Response counts must match the aperture quadrature points.')
        coeffs = prepare_aperture_interpolation(
            domain, apertures, pointwise=spatiotemporal_response is not None,
            tolerance=tolerance, batch_size=batch_size)
        super().__init__(coeffs.groups, batch_size, coeffs.element_scale, spatiotemporal_response)
