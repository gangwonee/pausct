from pausct.common.utils import no_source, identity, combine_H, bind_transducers, append

from jax import numpy as jnp
from jax.lax import cond, scan
from pausct.base.medium import Medium
from .operators import apply_source_kappa
from .solver import forward


def _scan_fields(step, fields, xs, reverse=False):
    p, r, u = fields[:3]
    ndim = r.shape[0]
    def split(fields):
        p, r, u, *rest = fields
        return [p, tuple(r.params[m] for m in range(ndim)), tuple(u.params[m] for m in range(ndim)), *rest]
    def join(fields):
        p, rv, uv, *rest = fields
        return [p, r.replace_params(jnp.stack(rv)), u.replace_params(jnp.stack(uv)), *rest]
    def advance(fields, x):
        fields, out = step(join(fields), x)
        return split(fields), out
    fields, out = scan(advance, split(fields), xs=xs, reverse=reverse)
    return join(fields), out

def gamma_fields(fields):
    return [*fields, *(x.replace_params(jnp.zeros_like(x.params)) for x in fields)]

def scan_forward(fields, indices, med, den_s, add_m, add_u, receive, *, params, save):
    gamma = len(fields) == 6
    def step(fields, n):
        p, r, u, fwd, *tangent = forward(
            fields[:3], med, den_s, n, add_m, add_u, params=params, save=save,
            tangent=fields[3:] if gamma else None,
        )
        pressure = receive(p)
        if gamma:
            pressure = jnp.stack([pressure, receive(tangent[0])])
        return [p, r, u, *tangent], [pressure, fwd]
    return _scan_fields(step, fields, indices)

def pressure_traces(pr, initial, gamma):
    if gamma:
        return append(initial, pr[:, 0]), append(jnp.zeros_like(initial), pr[:, 1])
    return append(initial, pr), None

def source_injector(transmit, source_weights, params, check_bounds=True):
    if not transmit.source_kspace_correction:
        return lambda x, n: transmit(x, n, source_weights, check_bounds=check_bounds)

    def add_corrected(x, n):
        source = transmit(
            x.replace_params(jnp.zeros_like(x.params)),
            n,
            source_weights,
            check_bounds=False,
        )
        return x + apply_source_kappa(source, params=params)

    if not check_bounds:
        return add_corrected

    def inject(x, n):
        return cond(n < transmit.Nts, lambda x_: add_corrected(x_, n), lambda x_: x_, x)
    return inject


def build_fwd_save(med:Medium, pars:dict, data, *, source_grad=False):
    if data is not None:
        for name in med._scalar_parameters:
            if pars[name]:
                raise ValueError(f"DTA gradients require a spatial map for {name}; scalar inputs are fixed properties.")
    if data is not None and (pars["y"] or pars["y_dta"]) and med.y is None:
        raise ValueError('The y gradient requires attenuation and med.y')
    if data is None or not (source_grad or any(v for k, v in pars.items() if k != "y")):
        keys = ["vp_ROI", "aa_ROI", "y_FULL", "Dp_ROILeft", "Du_FULL", "Du_sum_ROI", "r_sum_FULL"]
        return {key: False for key in keys}

    has_BonA = med.BonA is not None

    if pars["aa"] and med.y is None:
        raise ValueError('If pars["aa"]: med.aa and med.y need to be provided')
    if pars["BonA"] and med.BonA is None:
        raise ValueError('The BonA gradient requires med.BonA')
    if pars["den"] and any(min(a, b) < max(p, 1) for (a, b), p in zip(med.domain.roi, med.domain.pml)):
        raise ValueError('Density DTA gradients require a non-PML ROI excluding the outermost grid nodes.')
    return {"vp_ROI": pars["vp"], "aa_ROI": pars["aa"], "y_FULL": pars["y_dta"],
            "Dp_ROILeft": pars["den"], "Du_FULL": has_BonA,
            "Du_sum_ROI": (not has_BonA) and pars["den"], "r_sum_FULL": has_BonA}

        
