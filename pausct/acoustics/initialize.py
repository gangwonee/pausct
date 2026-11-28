from jax import ensure_compile_time_eval, lax, numpy as jnp
from pausct.base.field import SpatialField as SF
from pausct.base.medium import Medium
from pausct.base.domain import Domain, TimeAxis
from .pml import make_pml
from .operators import deriv_s
from pausct.common.initialize import _grid_operators

def initialize_fwd(p0:SF, med:Medium, den_s, *, params = None):
    ndim = params["param"]["ndim"]
    shape_one = params["shape"]["shape_one"]
    if p0 is None:
        p0 = SF(jnp.zeros(shape_one, jnp.float32), med.domain, 0 )
    else:
        p0 = SF(p0, med.domain, 0)
    r0 = p0.replace_params(jnp.stack([p0.params[0],] * ndim, axis=0)) / (med.vp ** 2)/ ndim
    u0 = params["param"]["dt"] * deriv_s(p0, 1, params = params) / den_s / 2
    return p0, r0, u0

def initialize_adj(domain:Domain, *, params = None):
    shape_one, shape_ndim = params["shape"]["shape_one"], params["shape"]["shape_ndim"]
    lp = SF(jnp.zeros(shape_one, jnp.float32), domain)
    lr = SF(jnp.zeros(shape_ndim,jnp.float32), domain)
    lu = SF(jnp.zeros(shape_ndim,jnp.float32), domain)
    return lp, lr, lu

def gradient_flags(pars):
    param_list = ['p0', 'vp', 'aa', 'den', 'BonA', 'y', 'y_dta']
    unknown = set(pars).difference(param_list)
    if unknown:
        raise ValueError(f"Unknown gradient parameters: {', '.join(sorted(unknown))}")
    return {key: key in pars for key in param_list}


def initialize_grad(compute_grad, *, params= None):
    g={}
    for par, b in compute_grad.items():
        if b and par != 'y':
            if par == 'y_dta':
                g[par] = 0
            else:
                g[par] = jnp.zeros(params["shape_roi"], jnp.float32)
    return g


def prepare_operators(med:Medium, time_axis: TimeAxis, *, ops=None, batched_fft_lossy=False):
    domain = med.domain
    dt, ndim = time_axis.dt, int(domain.ndim)
    dx, N = domain.dx, domain.N
    with ensure_compile_time_eval():
        k_vec, op_grid = _grid_operators(N, domain.dx_tuple)
    K = jnp.stack(jnp.meshgrid(*k_vec, indexing="ij"))
    k_sum = jnp.sqrt(jnp.sum(K * K, axis=0))
    ref = lax.stop_gradient(med.ref)
    two_pi = jnp.float32(2 * jnp.pi)
    k_space_op = jnp.sinc((ref * k_sum * dt) / two_pi)
    transmit = (ops or {}).get("transmit")

    pml_r, pml_u = make_pml(med, dt), make_pml(med, dt, coord_shift=0.5)
    out = {}
    out["param"] = {
        "Nt": int(time_axis.Nt), "dt": dt, "dx": dx, "N": N,
        "ndim": ndim, "pml_size": domain.pml,
        "batched_fft_lossy": batched_fft_lossy,
    }
    fourier = { "k_space_op": k_space_op, "op_grid": op_grid}
    if transmit is not None and transmit.source_kspace_correction:
        fourier["source_kappa"] = jnp.cos(
            ref * k_sum * dt / 2
        )
    if med.y is not None:
        k_safe = jnp.where(k_sum == 0, 1.0, k_sum)
        fourier["log_k"] = jnp.log(k_safe)
        absorbtion = jnp.where(
            k_sum == 0,
            0.0,
            k_safe ** (med.y - 2),
        )
        dispersion = jnp.where(
            k_sum == 0,
            0.0,
            k_safe ** (med.y - 1),
        )
        fourier.update({
            "kA": absorbtion,
            "kD": dispersion,
        })
    out["fourier"] = fourier 
    out["pml"] = {"pml_r": pml_r, "pml_u":pml_u}
    shape_ndim = (ndim,) + N
    shape_one = (1,) + N
    shape_roi_one = (1,) + tuple(domain.roi_shape)
    out["shape"] = {"shape_ndim": shape_ndim, "shape_one": shape_one, "shape_roi":shape_roi_one}
    return out  
