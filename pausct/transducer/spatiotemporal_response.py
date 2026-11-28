from operator import index

import numpy as np
import jax.numpy as jnp
from jax import lax
from jax.tree_util import register_pytree_node_class
from scipy.fft import next_fast_len


class _SpatiotemporalOperator:
    def __init__(self, apertures, dt, padding, batch_size):
        self.counts = tuple(len(points) for points in apertures['positions'])
        if not self.counts or min(self.counts) == 0:
            raise ValueError('Each aperture must contain quadrature points.')
        self.point_count = sum(self.counts)
        self.dt = dt
        self.padding = index(padding)
        self.batch_size = batch_size
        if self.padding < 0:
            raise ValueError('Padding must be nonnegative.')

        indices = np.full((len(self.counts), max(self.counts)), self.point_count, dtype=np.int32)
        start = 0
        for row, count in enumerate(self.counts):
            indices[row, :count] = np.arange(start, start + count)
            start += count
        self.indices = jnp.asarray(indices)

    def tree_flatten(self):
        return (self.indices, self.dt), (self.counts, self.padding, self.batch_size)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.indices, obj.dt = children
        obj.counts, obj.padding, obj.batch_size = aux
        obj.point_count = sum(obj.counts)
        return obj

    def _fourier(self, nt):
        nfft = next_fast_len(max(2*nt, nt+self.padding))
        frequency = jnp.fft.rfftfreq(nfft, self.dt)
        return nfft, frequency, self._element_response(nfft, frequency)

    def _element_response(self, nfft, frequency):
        return None

    def _kernel(self, nfft, frequency, indices, response):
        if response is not None:
            return response[:, None]
        return self._point_response(nfft, frequency, indices)

    def _unpack(self, points):
        nt = points.shape[1]
        points = points.transpose(1, 0, 2).reshape(nt, -1)
        result = jnp.zeros((nt, self.point_count), dtype=points.dtype)
        return result.at[:, self.indices.ravel()].add(points, mode='drop')

    def forward(self, x):
        if x.shape[1] != self.point_count:
            raise ValueError('Point traces must match the aperture quadrature points.')
        nt = x.shape[0]
        nfft, frequency, response = self._fourier(nt)

        def apply(row):
            indices, h = row
            traces = jnp.take(x, indices, axis=1, mode='fill', fill_value=0)
            spectrum = jnp.fft.rfft(traces, n=nfft, axis=0)
            if h is None:
                summed = jnp.sum(spectrum*self._point_response(nfft, frequency, indices), axis=-1)
            else:
                summed = jnp.sum(spectrum, axis=-1)*h
            return jnp.fft.irfft(summed, n=nfft)[:nt]

        return lax.map(apply, (self.indices, response), batch_size=self.batch_size).T

    def adjoint(self, q):
        if q.shape[1] != len(self.counts):
            raise ValueError('Receiver traces must match the element count.')
        nt = q.shape[0]
        nfft, frequency, response = self._fourier(nt)

        def apply(row):
            trace, indices, h = row
            spectrum = jnp.fft.rfft(trace, n=nfft)
            kernel = jnp.conj(self._kernel(nfft, frequency, indices, h))
            point_traces = jnp.fft.irfft(spectrum[:, None]*kernel, n=nfft, axis=0)[:nt]
            return jnp.broadcast_to(point_traces, (nt, len(indices)))

        points = lax.map(apply, (q.T, self.indices, response), batch_size=self.batch_size)
        return self._unpack(points)

    def _filter_points(self, traces, adjoint=False):
        nt = traces.shape[0]
        nfft, frequency, response = self._fourier(nt)

        def apply(row):
            indices, h = row
            x = jnp.take(traces, indices, axis=1, mode='fill', fill_value=0)
            kernel = self._kernel(nfft, frequency, indices, h)
            if adjoint:
                kernel = jnp.conj(kernel)
            return jnp.fft.irfft(jnp.fft.rfft(x, n=nfft, axis=0)*kernel,
                                 n=nfft, axis=0)[:nt]

        return self._unpack(lax.map(apply, (self.indices, response), batch_size=self.batch_size))

    def source_waveforms(self, waveform):
        # Native source layout: (Nt,) or (elements, Nt) -> (total points, Nt).
        waveform = jnp.asarray(waveform)
        if waveform.ndim == 2 and waveform.shape[0] == 1:
            waveform = waveform[0]
        elements = np.repeat(np.arange(len(self.counts)), self.counts)
        traces = (jnp.broadcast_to(waveform[:, None], (len(waveform), self.point_count))
                  if waveform.ndim == 1 else waveform[elements].T)
        return self._filter_points(traces).T

    def waveform_adjoint(self, gradient, shared=True):
        # The native source gradient already includes quadrature and injection scales.
        if gradient.ndim == 1:
            gradient = gradient[:, None]
        points = self._filter_points(gradient, adjoint=True)
        if shared:
            return jnp.sum(points, axis=-1)
        elements = np.repeat(np.arange(len(self.counts)), self.counts)
        result = jnp.zeros((len(gradient), len(self.counts)), dtype=gradient.dtype)
        return result.at[:, elements].add(points)


@register_pytree_node_class
class SpatiotemporalResponse(_SpatiotemporalOperator):
    """Apply real time-domain kernel samples, including the integration factor dt."""

    def __init__(self, apertures, kernel, dt, *, first_lag=0, padding=0, batch_size=16):
        if callable(kernel):
            raise TypeError('Use SpatiotemporalFrequencyResponse for a frequency-response function.')
        super().__init__(apertures, dt, padding, batch_size)
        self.first_lag = index(first_lag)
        samples = jnp.asarray(kernel)
        if (samples.ndim not in (1, 2) or not samples.shape[0]
                or (samples.ndim == 2
                    and samples.shape[1] not in (1, len(self.counts), self.point_count))):
            raise ValueError('Kernel must have shape (K,), (K, 1), (K, elements), or (K, points).')
        if jnp.iscomplexobj(samples):
            raise ValueError('Time-domain kernel samples must be real.')
        self.h = samples.astype(jnp.float32)
        lag_padding = len(self.h) - 1 + abs(self.first_lag)
        self.padding = max(self.padding, lag_padding)

    def tree_flatten(self):
        children, aux = super().tree_flatten()
        return (children, self.h), (aux, self.first_lag)

    @classmethod
    def tree_unflatten(cls, aux, children):
        common, first_lag = aux
        inputs, samples = children
        obj = super().tree_unflatten(common, inputs)
        obj.h, obj.first_lag = samples, first_lag
        return obj

    def _sampled_response(self, samples, nfft, frequency):
        response = jnp.fft.rfft(samples, n=nfft, axis=0)
        if self.first_lag:
            lag = self.first_lag * self.dt
            response = response * jnp.exp(-2j * jnp.pi * frequency[:, None] * lag)
        return response

    def _element_response(self, nfft, frequency):
        h = self.h[:, None] if self.h.ndim == 1 else self.h
        if h.shape[1] not in (1, len(self.counts)):
            return None
        response = self._sampled_response(h, nfft, frequency).T
        return jnp.broadcast_to(response, (len(self.counts), len(frequency)))

    def _point_response(self, nfft, frequency, indices):
        h = jnp.take(self.h, indices, axis=1, mode='fill', fill_value=0)
        return self._sampled_response(h, nfft, frequency)


@register_pytree_node_class
class SpatiotemporalFrequencyResponse(_SpatiotemporalOperator):
    """Apply a JAX function of FFT frequencies in Hz and packed point indices."""

    def __init__(self, apertures, frequency_response, dt, *, padding=0, batch_size=16):
        if not callable(frequency_response):
            raise TypeError('Use SpatiotemporalResponse for time-domain kernel samples.')
        super().__init__(apertures, dt, padding, batch_size)
        self.frequency_response = frequency_response

    def tree_flatten(self):
        children, aux = super().tree_flatten()
        return children, (aux, self.frequency_response)

    @classmethod
    def tree_unflatten(cls, aux, children):
        common, frequency_response = aux
        obj = super().tree_unflatten(common, children)
        obj.frequency_response = frequency_response
        return obj

    def _point_response(self, nfft, frequency, indices):
        # The extra entries in each row are dropped after filtering.
        points = jnp.where(indices < self.point_count, indices, indices[0])
        response = jnp.asarray(self.frequency_response(frequency, points))
        if response.ndim == 1:
            response = response[:, None]
        if response.shape not in ((len(frequency), 1), (len(frequency), len(points))):
            raise ValueError('Frequency response must have shape (F,), (F, 1), or (F, points).')
        return response
