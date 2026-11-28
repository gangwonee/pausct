import jax.numpy as jnp
import numpy as np

def to_Full(x, domain, back):
    if isinstance(x, jnp.ndarray):
        shape = x.shape[1:]

        if shape == domain.roi_shape:
            x = pad(x, domain.padwidth_roi, back)
        elif shape == domain.non_pml_shape:
            x = pad(x, domain.padwidth_pml, back)
        elif shape == domain.N:
            pass
        else:
            raise ValueError(
                f"Unexpected shape {shape}. "
                f"Expected one of {domain.roi_shape}, "
                f"{domain.non_pml_shape}, or {domain.N}."
            )

    return x

def pad(x: jnp.ndarray, padwidth, back):
    return jnp.pad(x, padwidth, constant_values=back)

def expand(x: jnp.ndarray, ndim):
    if x.ndim == ndim:
        x = jnp.expand_dims(x, 0)
    return x


def db2neper(y):
    y = np.asarray(y, dtype=np.float32)
    return np.float32(100.0) / (
        np.float32(20.0)
        * np.log10(np.float32(np.e))
        * np.power(np.float32(2.0 * np.pi * 1e6), y)
    )
