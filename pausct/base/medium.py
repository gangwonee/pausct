from typing import Union, Optional, Dict, Literal

import numpy as np
import jax.numpy as jnp
from jax import lax
import equinox as eqx

from pausct.base.domain import Domain
from pausct.base.field import SpatialField as SF


Scalar = Union[float, np.float32, np.float64, jnp.float32, jnp.float64]
Array = Union[np.ndarray, jnp.ndarray]
All = Union[SF, Scalar, Array]
RefMode = Literal["max", "min", "mean"]


def _raw_value(x):
    if isinstance(x, SF):
        return x.params
    return x


def conversion(
    aa: All,
    y: Scalar,
    vp: All,
    back: Dict[str, Scalar],
):
    aa = _raw_value(aa)
    vp = _raw_value(vp)
    tanc = jnp.tan(jnp.pi * y / 2.0)
    def tau_eta(a, c):
        tau = -2.0 * a * c ** (y - 1.0)
        eta =  2.0 * a * c ** y * tanc
        return tau, eta
    tau, eta = tau_eta(aa, vp)
    back = dict(back)
    back["tau"], back["eta"] = tau_eta(back["aa"], back["vp"])
    return tau, eta, tanc, back

class Medium(eqx.Module):
    domain: Domain
    vp: All
    den: All
    _scalar_parameters: tuple[str, ...] = eqx.field(static=True)

    y: Optional[Scalar] = None
    BonA: Optional[All] = None

    tau: Optional[All] = None
    eta: Optional[All] = None
    tanc: Optional[Scalar] = None

    back: Dict[str, Optional[Scalar]] = eqx.field(default_factory=dict)
    ref_mode: Optional[RefMode] = eqx.field(default="max", static=True)
    ref: Optional[Scalar] = None

    def __init__(
        self,
        domain: Domain,
        vp: All,
        den: All,
        *,
        aa: Optional[All] = None,
        BonA: Optional[All] = None,
        y: Optional[Scalar] = None,
        back: Dict[str, Scalar],
        ref: Union[RefMode, Scalar] = "max",
    ):
        object.__setattr__(self, "domain", domain)
        scalar_parameters = tuple(
            name for name, value in (("vp", vp), ("den", den), ("aa", aa), ("BonA", BonA))
            if value is not None and jnp.ndim(_raw_value(value)) == 0
        )
        object.__setattr__(self, "_scalar_parameters", scalar_parameters)
        back = {key: None if val is None else jnp.float32(val)
                for key, val in back.items()}

        object.__setattr__(self, "vp", self._to_SF(vp, back=back["vp"]))
        object.__setattr__(self, "den", self._to_SF(den, back=back["den"]))

        if aa is None:
            tau = eta = tanc = y = None
            back["tau"] = None
            back["eta"] = None
        else:
            if y is None:
                raise ValueError("y must be provided when aa is provided.")

            y = jnp.float32(y)
            aa = self._to_SF(aa, back=back["aa"])
            tau, eta, tanc, back = conversion(aa=aa, y=y, vp=self.vp, back=back)

        if BonA is None:
            back["BonA"] = None

        object.__setattr__(self, "BonA", self._to_SF(BonA, back=back["BonA"]))
        object.__setattr__(self, "y", y)

        object.__setattr__(self, "tau", self._to_SF(tau, back=back["tau"]))
        object.__setattr__(self, "eta", self._to_SF(eta, back=back["eta"]))
        object.__setattr__(self, "tanc", tanc)
        object.__setattr__(self, "back", back)

        if isinstance(ref, str):
            if ref not in ("max", "min", "mean"):
                raise ValueError('Invalid ref. Use "max", "min", "mean", or a scalar.')
            ref_value = getattr(jnp, ref)(_raw_value(self.vp))
        else:
            ref_value = ref
        if jnp.ndim(ref_value) != 0:
            raise ValueError("ref must be a scalar sound speed.")

        object.__setattr__(self, "ref_mode", ref if isinstance(ref, str) else None)
        object.__setattr__(self, "ref", lax.stop_gradient(jnp.float32(ref_value)))

    def _to_SF(self, x, back):
        if x is None:
            return None

        if isinstance(x, SF):
            return x

        if getattr(x, "ndim", 0) > 0:
            return SF(x, self.domain, back)

        return jnp.float32(x)

    def __getitem__(self, key: str):
        return getattr(self, key)
