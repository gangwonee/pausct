from math import prod
import numpy as np
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

_fft = core.Primitive('pausct_fft')


def _output_shape(x, *, N, inverse):
    if inverse:
        shape = x.shape[:-len(N)] + N
        dtype = np.dtype('float32')
    else:
        shape = x.shape[:-len(N)] + N[:-1] + (N[-1]//2+1,)
        dtype = np.dtype('complex64')
    return x.update(shape=shape, dtype=dtype)


def _hermitian_edges(spectrum, N):
    edges = [0]
    if N[-1] % 2 == 0 and N[-1] > 1:
        edges.append(N[-1]//2)
    for index in edges:
        plane = spectrum[..., index]
        reflected = plane
        for axis in range(plane.ndim-len(N)+1, plane.ndim):
            reflected = jnp.roll(jnp.flip(reflected, axis), 1, axis)
        symmetric = (plane + jnp.conj(reflected)) * .5
        spectrum = spectrum.at[..., index].set(symmetric)
    return spectrum


def _transpose(cotangent, x, *, N, inverse):
    if isinstance(cotangent, ad.Zero):
        return (ad.Zero(x.aval),)

    weights = np.full(N[-1]//2+1, 2, np.float32)
    weights[0] = 1
    if N[-1] % 2 == 0:
        weights[-1] = 1
    size = np.float32(prod(N))

    if inverse:
        spectrum = _fft.bind(cotangent, N=N, inverse=False)
        gradient = jnp.conj(spectrum) * (weights / size)
    else:
        spectrum = jnp.conj(cotangent) / weights
        spectrum = _hermitian_edges(spectrum, N)
        gradient = _fft.bind(spectrum, N=N, inverse=True) * size
    return (gradient,)


def _batch(args, axes, *, N, inverse):
    x, = args
    axis, = axes
    x = jnp.moveaxis(x, axis, 0)
    return _fft.bind(x, N=N, inverse=inverse), 0


def register_fft(execute):
    def lower(context, x, *, N, inverse):
        def call(x):
            return execute(x, N, inverse)
        return mlir.lower_fun(call, multiple_results=False)(context, x)

    _fft.def_impl(execute)
    _fft.def_abstract_eval(_output_shape)
    mlir.register_lowering(_fft, lower)
    ad.deflinear2(_fft, _transpose)
    batching.primitive_batchers[_fft] = _batch
    return _fft
