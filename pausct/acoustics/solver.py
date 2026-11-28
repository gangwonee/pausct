import jax.numpy as jnp
from typing import Dict, List, Union, Tuple
from pausct.base.field import SpatialField as SF
from pausct.base.medium import Medium
from .operators import deriv_f, deriv_s, deriv_v, divergence, spatial_shift_sum_ROI, sum_over_dims, sum_over_dims_params
from .pml import apply_pml

# Author: Gangwon Jeong

def _roi(x):
    return x.ROI if isinstance(x, SF) else x

def forward(fields:List[SF], med:Medium, den_s:Union[SF, jnp.ndarray, float], n, add_m, add_u,
            *, params = None, save = {}, tangent=None):
    p, r, u = fields
    gamma = tangent is not None
    deriv_y = save["y_FULL"] or gamma
    
    fwd = {}

    pml_r, pml_u, dt = params["pml"]["pml_r"], params["pml"]["pml_u"], params["param"]["dt"]
    ndim = params["param"]["ndim"]

    Dp = deriv_s(p, 1, params = params) 
    uv = []
    if gamma:
        py, ry, uy = tangent
        Dpy = deriv_s(py, 1, params=params)
        uvy = []
    for m in range(ndim):
        pu = pml_u[m]
        if isinstance(den_s, SF):
            den = den_s.params[m]
        elif jnp.ndim(den_s):
            values = jnp.reshape(den_s, (-1,) + (1,)*ndim) if jnp.ndim(den_s) == 1 else den_s
            den = jnp.broadcast_to(values, u.shape)[m]
        else:
            den = den_s
        uv.append(pu * (pu * u.params[m] - dt * Dp.params[m] / den))
        if gamma:
            uvy.append(pu * (pu * uy.params[m] - dt * Dpy.params[m] / den))
    u = u.replace_params(jnp.stack(uv, axis=0))
    if gamma:
        uy = uy.replace_params(jnp.stack(uvy, axis=0))

    if add_u is not None:
        u = add_u(u, n) 

    Du = deriv_v(u, -1, params = params) 
    rho0_plus_rho = med.den if med.BonA is None else med.den + 2 * sum_over_dims(r)
    den = rho0_plus_rho.params[0] if isinstance(rho0_plus_rho, SF) else rho0_plus_rho
    rv = []
    if gamma:
        Duy = deriv_v(uy, -1, params=params)
        den_y = 0 if med.BonA is None else 2 * sum_over_dims_params(ry.params)[0]
        rvy = []
    for m in range(ndim):
        pr = pml_r[m]
        rv.append(pr * (pr * r.params[m] - dt * den * Du.params[m]))
        if gamma:
            rvy.append(pr * (pr * ry.params[m] - dt * (den * Duy.params[m] + den_y * Du.params[m])))
    r = r.replace_params(jnp.stack(rv, axis=0))
    if gamma:
        ry = ry.replace_params(jnp.stack(rvy, axis=0))
    if add_m is not None:
        r = add_m(r, n) 

    rho_sum = sum_over_dims(r) 

    pd = rho_sum 
        
    if med.y is not None:
        aa_input = med.den * sum_over_dims(Du)
        if params["param"]["batched_fft_lossy"]:
            aa_input = aa_input.replace_params(
                jnp.concatenate([aa_input.params, rho_sum.params], axis=0)
            )
            aa = deriv_f(
                aa_input, jnp.stack([
                    params["fourier"]["kA"],
                    params["fourier"]["kD"],
                ]),
                params=params, deriv_y=deriv_y,
            ) 
            if deriv_y:
                aa, aa_y = aa
                QA_y = aa_y.replace_params(aa_y.params[:1])
                QD_y = aa_y.replace_params(aa_y.params[1:])
            QA = aa.replace_params(aa.params[:1])
            QD = aa.replace_params(aa.params[1:])
        else:
            QA = deriv_f(aa_input,
                params["fourier"]["kA"],
                params=params, deriv_y=deriv_y,
            )
            QD = deriv_f(rho_sum,
                params["fourier"]["kD"],
                params=params, deriv_y=deriv_y,
            )
            if deriv_y:
                QA, QA_y = QA
                QD, QD_y = QD
        pd = pd + med.tau * QA - med.eta * QD 

    if med.BonA is not None:
        pd = pd + med.BonA * rho_sum**2 / (2 * med.den)

    p = med.vp**2 * pd

    if save["vp_ROI"]:
        fwd["vp"] = pd.ROI
        if med.y is not None:
            fwd["vp"] = fwd["vp"] + (med.y - 1)/2 * med.tau.ROI * QA.ROI - med.y / 2 * med.eta.ROI * QD.ROI

    if save["aa_ROI"]:
        fwd["aa"] = QA.ROI + med.tanc * _roi(med.vp) * QD.ROI

    if deriv_y:
        log_vp = med.vp.replace_params(jnp.log(med.vp.params)) if isinstance(med.vp, SF) else jnp.log(med.vp)
        sec2 = 1 / jnp.cos(jnp.pi * med.y / 2)**2
        Vy = med.tau * (log_vp * QA + QA_y) - med.eta * (log_vp * QD + QD_y) \
             + jnp.pi / 2 * med.tau * med.vp * sec2 * QD
        if save["y_FULL"]:
            fwd["y"] = Vy

    if gamma:
        rho_y = sum_over_dims(ry)
        aa_y = med.den * sum_over_dims(Duy)
        if params["param"]["batched_fft_lossy"]:
            aa_y = aa_y.replace_params(jnp.concatenate([aa_y.params, rho_y.params], axis=0))
            aa_y = deriv_f(aa_y, jnp.stack([params["fourier"]["kA"], params["fourier"]["kD"]]), params=params)
            QAy, QDy = aa_y.replace_params(aa_y.params[:1]), aa_y.replace_params(aa_y.params[1:])
        else:
            QAy = deriv_f(aa_y, params["fourier"]["kA"], params=params)
            QDy = deriv_f(rho_y, params["fourier"]["kD"], params=params)
        py = rho_y + med.tau * QAy - med.eta * QDy + Vy
        if med.BonA is not None:
            py = py + med.BonA * rho_sum * rho_y / med.den
        py = med.vp**2 * py

    if save["Dp_ROILeft"]:
        fwd["Dp"] = Dp.ROILeft

    if save["Du_sum_ROI"]:
        fwd["Du_sum"] = sum_over_dims_params(Du.ROI)

    if save["Du_FULL"]:
        fwd["Du"] = Du

    if save["r_sum_FULL"]:
        fwd["r_sum"] = rho_sum

    return [p, r, u, fwd, py, ry, uy] if gamma else [p, r, u, fwd]

def adjoint(fields:List, med:Medium, den_s:Union[SF, jnp.ndarray, float], MT, x:Tuple, 
           *, params=None, pars: Dict = None):

    lp, lr, lu, grad  = fields

    adj_src, fwd = x

    pml_r, pml_u, dt = params["pml"]["pml_r"], params["pml"]["pml_u"], params["param"]["dt"]

    lp = med.vp**2 * MT(divergence(lu, params=params), adj_src)

    inc_mass = lp
    rho0_plus_rho = med.den
    if med.BonA is not None:
        rho0_plus_rho = med.den + 2 * fwd["r_sum"][0]
        convective = 2 * sum_over_dims(lr * fwd["Du"][1])
        material = fwd["r_sum"][1] * lp * med.BonA / med.den 
        inc_mass = inc_mass - convective + material 

    inc_mmt = 0
    if med.y is not None:
        absorb = med.tau * lp
        disp = med.eta * lp
        if params["param"]["batched_fft_lossy"]:
            aa_input = absorb.replace_params(
                jnp.concatenate([absorb.params, disp.params],axis=0)
            )
            aa = deriv_f(aa_input, jnp.stack([params["fourier"]["kA"],params["fourier"]["kD"]]), params=params)
            QAa = aa.replace_params(aa.params[:1])
            QDa = aa.replace_params(aa.params[1:])
        else:
            QAa = deriv_f(absorb, params["fourier"]["kA"], params=params)
            QDa = deriv_f(disp, params["fourier"]["kD"], params=params)
        inc_mass = inc_mass - QDa
        inc_mmt = -med.den * QAa

    lr = lr.replace_params(jnp.stack([
        pr * (pr * lr.params[m] + dt * inc_mass.params[0])
        for m, pr in enumerate(pml_r)
    ], axis=0))

    inc_mmt = inc_mmt + rho0_plus_rho * lr
    inc_mmt = deriv_v(inc_mmt, 1, params = params) / den_s
 
    lu = lu.replace_params(jnp.stack([
        pu * (pu * lu.params[m] + dt * inc_mmt.params[m])
        for m, pu in enumerate(pml_u)
    ], axis=0))

    if pars["vp"]:
        grad["vp"] = grad["vp"] + lp.ROI * fwd["vp"]

    if pars["aa"]:
        grad["aa"] = grad["aa"] + lp.ROI * fwd["aa"]

    if pars["den"]:
        accum_sum = spatial_shift_sum_ROI(lu.ROILeft * fwd["Dp"] / den_s.ROILeft, params=params["param"])
        if med.BonA is None:
            Du_sum = fwd["Du_sum"]
            accum_sum = accum_sum - lr.ROI[:1] * Du_sum
        else:
            Du_ROI = fwd["Du"][0].ROI
            Du_sum = sum_over_dims_params(Du_ROI)
            accum_sum = accum_sum - sum_over_dims_params(lr.ROI * Du_ROI)

        if med.y is not None:
            accum_sum = accum_sum + QAa.ROI * Du_sum

        if med.BonA is not None:
            accum_sum = accum_sum - _roi(med.BonA) * lp.ROI * (fwd["r_sum"][1].ROI / med.den.ROI)**2/ 2

        grad["den"] = grad["den"] + accum_sum 
         
    if pars["BonA"]:
        grad["BonA"] = grad["BonA"] + lp.ROI * (fwd["r_sum"][1].ROI)**2 

    if pars["y_dta"]:
        grad["y_dta"] = grad["y_dta"] + jnp.sum(lp.params * fwd["y"].params)

    return [lp, lr, lu, grad]



def adjoint_at0(fields, med, MT, res0, *, params=None, Du1 = None):
    lp, lr, lu = fields
    lp = MT(divergence(lu, params=params), res0)
    convective = 0
    if med.BonA is not None:
        convective = 2 * params["param"]["dt"] * sum_over_dims(lr * Du1)
    lr = apply_pml(lr, params["pml"]["pml_r"]) - convective
    lu = apply_pml(lu, params["pml"]["pml_u"])
    return lp, lr, lu


def close_gradient(adj, pars, grad, med, *, params=None, p0=None, u0_roi=None):
    lp, lr, lu = adj
    dt = params["param"]["dt"]
    Dddt = 1/ (params["param"]["ndim"] * dt)
    if pars["p0"]:
        vp = med.vp.non_pml if isinstance(med.vp, SF) else med.vp
        grad["p0"] = lp.non_pml - 0.5 * divergence(lu,params=params).non_pml + Dddt * sum_over_dims(lr).non_pml / (vp**2)
    if pars["vp"]:
        grad["vp"] = 2 * grad["vp"] / med.vp.ROI
        if p0 is not None:
            grad["vp"] = grad["vp"] - 2 * Dddt * p0.ROI * sum_over_dims(lr).ROI / med.vp.ROI**3
    if pars["aa"]:
        grad["aa"] = -2 * _roi(med.vp) **(med.y-1) * grad["aa"]
    if pars["den"]:
        grad["den"] = grad["den"] - spatial_shift_sum_ROI(lu.ROILeft * u0_roi, params=params["param"]) / dt
    if pars["BonA"]:
        grad["BonA"] = grad["BonA"] / _roi(med.den) / 2
    return grad
