import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

def next_pow2(n):
    return 1 << (n - 1).bit_length()

def get_nfft(N, K, use_pow2=True):
    nlin = N + K - 1
    return next_pow2(nlin) if use_pow2 else nlin


def fir_response(b, n_samples, *, shift=0):
    b = jnp.asarray(b)
    n_fft = get_nfft(n_samples, len(b))
    padding = ((0, n_fft - len(b)),) + ((0, 0),) * (b.ndim - 1)
    response = jnp.fft.rfft(jnp.roll(jnp.pad(b, padding), -shift, axis=0), axis=0)
    return response, n_fft

@register_pytree_node_class
class CausalConvolution:
    # x: (..., Nt, Nr), time axis -2.
    # h: (K,) or (K, 1) shared; (K, Nr) per receiver.
    def __init__(self, h, scale=1, use_pow2=True):
        self.h = jnp.asarray(h, dtype=jnp.float32)
        self.K = len(h)
        self.scale = scale
        self.use_pow2 = use_pow2
        
    def tree_flatten(self):
        return (self.h,), {
            "K": self.K,
            "scale": self.scale,
            "use_pow2": self.use_pow2,
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        obj.h, = children
        obj.K = aux_data["K"]
        obj.scale = aux_data["scale"]
        obj.use_pow2 = aux_data["use_pow2"]

        return obj

    def _apply(self, x, adjoint=False):
        x = jnp.asarray(x)

        N = x.shape[-2]
        Nfft = get_nfft(N, self.K, self.use_pow2)

        X = jnp.fft.rfft(x, n=Nfft, axis=-2)
        H = jnp.fft.rfft(self.h, n=Nfft, axis=0)
        if self.h.ndim == 1:
            H = H[:, None]
        H = H.reshape((1,) * (x.ndim - 2) + H.shape)
        if adjoint:
            H = jnp.conj(H)

        y_full = jnp.fft.irfft(X * H, n=Nfft, axis=-2)
        y = y_full[..., :N, :]

        return self.scale * y

    def forward(self, x):
        return self._apply(x)

    def adjoint(self, q):
        return self._apply(q, adjoint=True)

    def response_gradient(self, x, q):
        x = jnp.asarray(x)
        q = jnp.asarray(q)

        N = x.shape[-2]
        Nfft = get_nfft(N, self.K, self.use_pow2)
        X = jnp.fft.rfft(x, n=Nfft, axis=-2)
        Q = jnp.fft.rfft(q, n=Nfft, axis=-2)
        spectrum = jnp.conj(X) * Q

        if self.h.ndim == 1 or self.h.shape[1] == 1:
            axes = tuple(range(spectrum.ndim - 2)) + (-1,)
        else:
            axes = tuple(range(spectrum.ndim - 2))
        if axes:
            spectrum = jnp.sum(spectrum, axis=axes)
        gradient = jnp.fft.irfft(spectrum, n=Nfft, axis=0)[:self.K]
        if self.h.ndim == 2 and self.h.shape[1] == 1:
            gradient = gradient[:, None]

        return self.scale * gradient


@register_pytree_node_class
class FrequencyFilter:
    # x: (..., Nt, Nr); response: (n_fft//2 + 1,) or (n_fft//2 + 1, Nr).

    def __init__(self, response, n_fft):
        self.response = jnp.asarray(response)
        self.n_fft = n_fft
        if self.response.ndim not in (1, 2) or self.response.shape[0] != n_fft // 2 + 1:
            raise ValueError("response must have n_fft//2 + 1 frequency bins")

    def tree_flatten(self):
        return (self.response,), self.n_fft

    @classmethod
    def tree_unflatten(cls, n_fft, children):
        obj = cls.__new__(cls)
        obj.response, = children
        obj.n_fft = n_fft
        return obj

    def _apply(self, x, adjoint=False):
        if x.shape[-2] > self.n_fft:
            raise ValueError("n_fft must cover the input time axis")
        response = self.response[:, None] if self.response.ndim == 1 else self.response
        if adjoint:
            response = jnp.conj(response)
        spectrum = jnp.fft.rfft(x, n=self.n_fft, axis=-2)
        return jnp.fft.irfft(spectrum * response, n=self.n_fft, axis=-2)[..., :x.shape[-2], :]

    def forward(self, x):
        return self._apply(x)

    def adjoint(self, x):
        return self._apply(x, adjoint=True)
