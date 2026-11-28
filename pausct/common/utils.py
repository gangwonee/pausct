from copy import copy
from jax import numpy as jnp


def no_source(x, n, *args, **kwargs):
    return x

def identity(x):
    return x

identity.forward = identity
identity.adjoint = identity

def combine_H(ops):
    for key in ("filter", "ETIR", "up"):
        if ops[key] is None:
            raise ValueError(f"Operator {key!r} is None")

    up = ops["up"]
    etir = ops["ETIR"]
    filter_op = ops["filter"]
    aperture_response = getattr(ops.get("receive"), "spatiotemporal_response", None)

    def forward(pressure, *, return_response_input=False):
        response_input = up.forward(pressure)
        if aperture_response is not None:
            response_input = aperture_response.forward(response_input)
        data = filter_op.forward(etir.forward(response_input))
        return data, response_input if return_response_input else None

    def adjoint(q):
        q = etir.adjoint(filter_op.adjoint(q))
        if aperture_response is not None:
            q = aperture_response.adjoint(q)
        return up.adjoint(q)

    return forward, adjoint


def bind_transducers(ops):
    receive = ops.get("receive")
    if receive is None:
        raise ValueError("ops['receive'] is required")
    transmit = ops.get("transmit")
    if transmit is not None and getattr(transmit, "shared_spatial", False):
        transmit = copy(transmit)
        if hasattr(transmit, "groups"):
            transmit.groups = receive.groups
        else:
            transmit.b = receive.inds
    return receive, transmit


def append(init, pr):
    return jnp.concatenate([jnp.expand_dims(init, axis=0), pr], axis=0)
