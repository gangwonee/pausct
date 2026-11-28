import ctypes
from math import prod
import os
from pathlib import Path
import jax
import jax.numpy as jnp
from jax.extend import ffi
import numpy as np
from ._ad import register_fft

_library_path = Path(__file__).with_name('_cufft.so')
_mode = os.environ.get('PAUSCT_FFT', 'auto')
if _mode not in ('auto', 'jax', 'cufft'):
    raise ValueError('PAUSCT_FFT must be auto, jax, or cufft')
if _mode == 'cufft' and not _library_path.exists():
    raise ImportError('Build cuFFT support with python -m pausct')
_enabled = _mode != 'jax' and _library_path.exists()
if _enabled:
    _library = ctypes.CDLL(str(_library_path))
    for _name in ('rfft', 'irfft'):
        ffi.register_ffi_target('pausct_'+_name, {
            'instantiate': ffi.pycapsule(_library.pausct_fft_create),
            'execute': ffi.pycapsule(getattr(_library, 'pausct_'+_name)),
        }, platform='CUDA')


def _execute(x, N, inverse):
    rank = len(N)
    axes = tuple(range(x.ndim-rank, x.ndim))
    native = jnp.fft.irfftn if inverse else jnp.fft.rfftn

    def cuda(x):
        real_shape = x.shape[:-rank] + N
        if inverse:
            output = jax.ShapeDtypeStruct(real_shape, jnp.float32)
            scratch = jax.ShapeDtypeStruct(x.shape, x.dtype)
            call = ffi.ffi_call('pausct_irfft', (output, scratch),
                                input_output_aliases={0: 1}, vmap_method='expand_dims')
            value, _ = call(x, rank=np.int64(rank))
            return value / np.float32(prod(N))

        complex_shape = real_shape[:-1] + (N[-1]//2+1,)
        output = jax.ShapeDtypeStruct(complex_shape, jnp.complex64)
        call = ffi.ffi_call('pausct_rfft', output, vmap_method='expand_dims')
        return call(x, rank=np.int64(rank))

    def fallback(x):
        return native(x, s=N, axes=axes)

    return jax.lax.platform_dependent(x, cuda=cuda, default=fallback)


_fft = register_fft(_execute)


def _apply(x, s, axes, inverse):
    native = jnp.fft.irfftn if inverse else jnp.fft.rfftn
    if axes is None:
        ndim = len(s) if s is not None else x.ndim
        axes = tuple(range(x.ndim-ndim, x.ndim))
    axes = tuple(axis % x.ndim for axis in axes)
    N = tuple(s) if s is not None else tuple(x.shape[a] for a in axes)
    if not N:
        return native(x, s=s, axes=axes)
    if inverse and s is None:
        N = N[:-1]+(2*(N[-1]-1),)
    expected = N[:-1]+(N[-1]//2+1,) if inverse else N
    dtype = jnp.complex64 if inverse else jnp.float32
    trailing_axes = tuple(range(x.ndim-len(N), x.ndim))
    supported = (_enabled and x.dtype == dtype and 1 <= len(N) <= 3
                 and min(N) > 0 and axes == trailing_axes
                 and x.shape[-len(N):] == expected)
    if not supported:
        return native(x, s=s, axes=axes)
    return _fft.bind(x, N=N, inverse=inverse)


def rfftn(x, s=None, axes=None):
    return _apply(x, s, axes, False)


def irfftn(x, s=None, axes=None):
    return _apply(x, s, axes, True)
