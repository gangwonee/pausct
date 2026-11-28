from jax import numpy as jnp
from jax.lax import cond, dynamic_slice_in_dim, scan
from jax.tree_util import tree_map
from pausct.base.medium import Medium
from pausct.base.domain import TimeAxis
from .solver import adjoint, adjoint_at0, close_gradient
from .utils import identity, combine_H, no_source, source_injector, build_fwd_save, bind_transducers
from .utils import _scan_fields, gamma_fields, scan_forward, pressure_traces
from .initialize import gradient_flags, initialize_fwd, initialize_adj, initialize_grad, prepare_operators
from .operators import apply_source_kappa, spatial_shift, sum_over_dims
from .pml import apply_pml

_DEFAULT_OPERATORS = {"receive": None, "transmit": None,
                      "filter": identity, "ETIR": identity, "up": identity}

def onetime_solver(med:Medium, time_axis:TimeAxis, *, 
                   params=None, data = None, loss= None, pars=(),
                   p0 = None, source_weights:jnp.ndarray = None,
                   receiver_weights:jnp.ndarray = None,
                   ops=None, batched_fft_lossy=False,
                   source_grad=False, response_grad=False,
                   return_pressure=False, return_data=False, prediction=None):
    ops = {**_DEFAULT_OPERATORS, **(ops or {})}
    receive, transmit = bind_transducers(ops)
    if data is not None and loss is None:
        raise ValueError("loss is required when data is supplied")
    if params is None:
        params = prepare_operators(
            med, time_axis, ops=ops, batched_fft_lossy=batched_fft_lossy,
        )
    H_forward, H_adjoint = combine_H(ops)

    pars = gradient_flags(pars)
    gamma_grad = pars["y"] and data is not None
    adjoint_grad = any(v for k, v in pars.items() if k != "y") or source_grad
    save = build_fwd_save(med, pars, data, source_grad=source_grad)
    if prediction is not None:
        if med.BonA is not None or any(v for k, v in pars.items() if k != 'p0'):
            raise ValueError('prediction supports only linear IP/source-waveform gradients')
        if response_grad or return_pressure:
            raise ValueError('prediction does not provide pre-response pressure traces')
        if data is None or loss is None:
            raise ValueError('prediction requires measured data and a loss')

    den_s = spatial_shift(med.den)
   
    M = receive.forward

    ns = jnp.arange(0, params["param"]["Nt"]) 
    
    if source_grad and transmit is None:
        raise ValueError("source_grad requires a transmit source")
    if response_grad and ops["ETIR"] is identity:
        raise ValueError("response_grad requires ops['ETIR']")
    source_nt = min(transmit.Nts, params["param"]["Nt"]) if transmit is not None else 0
    if transmit is not None and source_nt > 0:
        if source_weights is None:
            raise ValueError("source_weights is required with ops['transmit']")
        source_weights = jnp.asarray(source_weights, dtype=jnp.float32)
    output = {}
    if prediction is None:
        p0, r0, u0 = initialize_fwd(p0, med, den_s, params=params)
        fields0 = gamma_fields([p0, r0, u0]) if gamma_grad else [p0, r0, u0]
        if transmit is not None and source_nt > 0:
            injector = source_injector(transmit, source_weights, params)
            if transmit.source_mode == "velocity":
                add_m, add_u = no_source, injector
            else:
                add_m, add_u = injector, None
        else:
            add_m, add_u = no_source, None
        _, (pr, fwd) = scan_forward(
            fields0, ns, med, den_s, add_m, add_u, M, params=params, save=save
        )
        pr, pr_y = pressure_traces(pr, M(p0), gamma_grad)
        if return_pressure:
            output["pressure"] = pr
        vol, response_input = H_forward(pr, return_response_input=response_grad)
    else:
        vol, fwd = prediction, {}
    if return_data: 
        output["data"] = vol
        
    if data is not None:
        loss_kwargs = {} if receiver_weights is None else {"receiver_weights": receiver_weights}
        if not any(pars.values()) and not source_grad and not response_grad:
            output["loss"] = loss.eval(vol, data, **loss_kwargs)
            return output

        output["loss"], data_adjoint = loss.eval_grad(vol, data, **loss_kwargs)
        if gamma_grad:
            vol_y, _ = H_forward(pr_y)
            output["y"] = jnp.sum(data_adjoint * vol_y)
        if response_grad:
            q_response = ops["filter"].adjoint(data_adjoint)
            output["response"] = ops["ETIR"].response_gradient(response_input, q_response)
        if not adjoint_grad:
            return output

        grad = initialize_grad(pars, params=params["shape"])
        
        lp, lr, lu = initialize_adj(med.domain, params = params)

        adj_src = H_adjoint(data_adjoint)
        MT = receive.adjoint

        if source_grad:
            def waveform_gradient(lr, lu):
                if transmit.source_mode == "pressure":
                    source_adjoint = apply_pml(lr, params["pml"]["pml_r"], inverse=True) / params["param"]["dt"]
                else:
                    source_adjoint = apply_pml(lu * den_s, params["pml"]["pml_u"], inverse=True) / params["param"]["dt"]
                if transmit.source_kspace_correction:
                    source_adjoint = apply_source_kappa(source_adjoint, params=params)
                return transmit.waveform_adjoint(source_adjoint, source_weights)

        if save["Du_FULL"]:
            r_start = sum_over_dims(r0).params
            def scan_adj(fields, x):
                n, (adj_src_n, fwd_n) = x
                r_sum = fwd_n["r_sum"]
                r_prev = r_start
                if len(ns):
                    r_prev = cond(n == 0, lambda _: r_start,
                                  lambda _: fwd["r_sum"].params[n-1], None)
                fwd_n["r_sum"] = (r_sum.replace_params(r_prev), r_sum)
                Du = fwd_n["Du"]
                fwd_n["Du"] = (Du, fields[-1])
                fields_adj = adjoint(fields[:-1], med, den_s, MT, (adj_src_n, fwd_n), params=params, pars=pars)
                return [*fields_adj, Du], []
        else:
            def scan_adj(fields, x):
                fields = adjoint(fields, med, den_s, MT, x, params=params, pars=pars)
                return fields, []
        if source_grad:
            def scan_source(fields, x):
                fields, _ = scan_adj(fields, x)
                return fields, waveform_gradient(fields[1], fields[2])

        if save["Du_FULL"]:
            Du1 = u0.replace_params(jnp.zeros_like(u0.params))
            fields = [lp, lr, lu, grad, Du1]
            scan_fn = scan
        else:
            Du1 = None
            fields = [lp, lr, lu, grad]
            scan_fn = _scan_fields
        xs = (adj_src[1:], fwd)
        if save["Du_FULL"]:
            xs = (ns, xs)
        if source_grad:
            if source_nt < params["param"]["Nt"]:
                tail = tree_map(lambda x: x[source_nt:], xs)
                fields, _ = scan_fn(scan_adj, fields, tail, reverse=True)
            head = tree_map(lambda x: x[:source_nt], xs)
            fields_adj, source_gradient = scan_fn(scan_source, fields, head, reverse=True)
        else:
            fields_adj, _ = scan_fn(scan_adj, fields, xs, reverse=True)
        lp, lr, lu, grad = fields_adj[:4]
        if save["Du_FULL"]:
            Du1 = fields_adj[-1]
        u0_roi = u0.ROILeft if pars["den"] else None
        adj_last = adjoint_at0([lp, lr, lu], med, MT, adj_src[0], params = params, Du1 = Du1)
        grad = close_gradient(adj_last, pars, grad, med, params=params, p0=p0, u0_roi=u0_roi)
        grad = {
             k: jnp.squeeze(v, 0) if jnp.asarray(v).ndim > 0 else v
             for k, v in grad.items()
            }
        output.update(grad)
        if source_grad:
            source_gradient = source_gradient[:source_nt]
            if source_nt < transmit.Nts:
                padding = [(0, transmit.Nts - source_nt)] + [(0, 0)] * (source_gradient.ndim - 1)
                source_gradient = jnp.pad(source_gradient, padding)
            output["source"] = source_gradient

    return output


def checkpoint_solver(med:Medium, time_axis:TimeAxis, *,
                      params=None, data=None, loss=None, pars=(),
                      p0=None, source_weights:jnp.ndarray=None,
                      receiver_weights:jnp.ndarray=None,
                      ops=None, batched_fft_lossy=False,
                      Ncp:int=0,
                      source_grad=False, response_grad=False,
                      return_pressure=False, return_data=False):
    ops = {**_DEFAULT_OPERATORS, **(ops or {})}
    receive, transmit = bind_transducers(ops)
    if data is not None and loss is None:
        raise ValueError("loss is required when data is supplied")
    if params is None:
        params = prepare_operators(
            med, time_axis, ops=ops, batched_fft_lossy=batched_fft_lossy,
        )
    H_forward, H_adjoint = combine_H(ops)

    pars = gradient_flags(pars)
    gamma_grad = pars["y"] and data is not None
    adjoint_grad = any(v for k, v in pars.items() if k != "y") or source_grad
    save = build_fwd_save(med, pars, data, source_grad=source_grad)
    save_none = build_fwd_save(med, gradient_flags(()), None)

    den_s = spatial_shift(med.den)
    p0, r0, u0 = initialize_fwd(p0, med, den_s, params=params)
    fields0 = gamma_fields([p0, r0, u0]) if gamma_grad else [p0, r0, u0]
    M = receive.forward

    Nt = params["param"]["Nt"]
    if Ncp < 0 or Ncp >= Nt:
        raise ValueError("Ncp must be greater than or equal to 0 and less than Nt")
    q, r = divmod(Nt, Ncp + 1)
    lengths = [q + 1] * r + [q] * (Ncp + 1 - r)
    starts = []
    start = 0
    for length in lengths:
        starts.append(start)
        start += length

    if source_grad and transmit is None:
        raise ValueError("source_grad requires a transmit source")
    if response_grad and ops["ETIR"] is identity:
        raise ValueError("response_grad requires ops['ETIR']")
    source_nt = min(transmit.Nts, Nt) if transmit is not None else 0
    if transmit is not None and source_nt > 0:
        if source_weights is None:
            raise ValueError("source_weights is required with ops['transmit']")
        source_weights = jnp.asarray(source_weights, dtype=jnp.float32)
        injector = source_injector(transmit, source_weights, params)
        if transmit.source_mode == "velocity":
            add_m, add_u = no_source, injector
        else:
            add_m, add_u = injector, None
    else:
        add_m, add_u = no_source, None

    def run_scan(fields, start, length, save):
        indices = jnp.arange(length) + start
        return scan_forward(fields, indices, med, den_s, add_m, add_u, M, params=params, save=save)

    checkpoints = []
    pressure = []
    fields = fields0
    for start, length in zip(starts[:-1], lengths[:-1]):
        checkpoints.append(fields[:3])
        fields, out = run_scan(fields, start, length, save_none)
        pressure.append(out[0])

    checkpoints.append(fields[:3])
    fields, (pr, fwd_last) = run_scan(fields, starts[-1], lengths[-1], save)
    pr = jnp.concatenate([*pressure, pr], axis=0)
    pr, pr_y = pressure_traces(pr, M(p0), gamma_grad)

    output = {}
    if return_pressure:
        output["pressure"] = pr

    vol, response_input = H_forward(pr, return_response_input=response_grad)
    if return_data:
        output["data"] = vol

    if data is not None:
        loss_kwargs = {} if receiver_weights is None else {"receiver_weights": receiver_weights}
        if not any(pars.values()) and not source_grad and not response_grad:
            output["loss"] = loss.eval(vol, data, **loss_kwargs)
            return output

        output["loss"], data_adjoint = loss.eval_grad(vol, data, **loss_kwargs)
        if gamma_grad:
            vol_y, _ = H_forward(pr_y)
            output["y"] = jnp.sum(data_adjoint * vol_y)
        if response_grad:
            q_response = ops["filter"].adjoint(data_adjoint)
            output["response"] = ops["ETIR"].response_gradient(response_input, q_response)
        if not adjoint_grad:
            return output

        grad = initialize_grad(pars, params=params["shape"])
        lp, lr, lu = initialize_adj(med.domain, params=params)

        adj_src = H_adjoint(data_adjoint)
        MT = receive.adjoint

        if source_grad:
            def waveform_gradient(n, lr, lu):
                def evaluate(_):
                    if transmit.source_mode == "pressure":
                        source_adjoint = apply_pml(lr, params["pml"]["pml_r"], inverse=True) / params["param"]["dt"]
                    else:
                        source_adjoint = apply_pml(lu * den_s, params["pml"]["pml_u"], inverse=True) / params["param"]["dt"]
                    if transmit.source_kspace_correction:
                        source_adjoint = apply_source_kappa(source_adjoint, params=params)
                    return transmit.waveform_adjoint(source_adjoint, source_weights)
                shape = () if transmit.shared_waveform else (transmit.source.shape[1],)
                if source_nt == Nt:
                    return evaluate(None)
                return cond(n < source_nt, evaluate, lambda _: jnp.zeros(shape, jnp.float32), None)

        if save["Du_FULL"]:
            if source_grad:
                def scan_adj(fields, x):
                    n, (adj_src_n, fwd_n) = x
                    Du = fwd_n["Du"]
                    fwd_n["Du"] = (Du, fields[-1])
                    fields_adj = adjoint(fields[:-1], med, den_s, MT, (adj_src_n, fwd_n), params=params, pars=pars)
                    return [*fields_adj, Du], waveform_gradient(n, fields_adj[1], fields_adj[2])
            else:
                def scan_adj(fields, x):
                    adj_src_n, fwd_n = x
                    Du = fwd_n["Du"]
                    fwd_n["Du"] = (Du, fields[-1])
                    fields_adj = adjoint(fields[:-1], med, den_s, MT, (adj_src_n, fwd_n), params=params, pars=pars)
                    return [*fields_adj, Du], []
            Du_next = u0.replace_params(jnp.zeros_like(u0.params))
        else:
            if source_grad:
                def scan_adj(fields, x):
                    n, x = x
                    fields = adjoint(fields, med, den_s, MT, x, params=params, pars=pars)
                    return fields, waveform_gradient(n, fields[1], fields[2])
            else:
                def scan_adj(fields, x):
                    fields = adjoint(fields, med, den_s, MT, x, params=params, pars=pars)
                    return fields, []
            Du_next = None
        def run_adjoint(fields, checkpoint, start, length, fwd):
            step = scan_adj
            if save["r_sum_FULL"]:
                r_start = sum_over_dims(checkpoint[1]).params
                def step(fields, x):
                    n, (adj_src_n, fwd_n) = x
                    r_sum = fwd_n["r_sum"]
                    r_prev = cond(n == start, lambda _: r_start,
                                  lambda _: fwd["r_sum"].params[n-start-1], None)
                    fwd_n["r_sum"] = (r_sum.replace_params(r_prev), r_sum)
                    x = (adj_src_n, fwd_n)
                    return scan_adj(fields, (n, x) if source_grad else x)
            res = dynamic_slice_in_dim(adj_src, start + 1, length, axis=0)
            xs = (res, fwd)
            if source_grad or save["r_sum_FULL"]:
                xs = (jnp.arange(length) + start, xs)
            return scan(step, fields, xs, reverse=True)

        fields = [lp, lr, lu, grad, Du_next] if save["Du_FULL"] else [lp, lr, lu, grad]
        fields, source_gradient = run_adjoint(
            fields, checkpoints[-1], starts[-1], lengths[-1], fwd_last
        )
        source_gradient_parts = [source_gradient] if source_grad else []

        def run_segments(fields, indices, length):
            single = len(indices) == 1
            if single:
                indices = indices * 2
            checkpoint_group = tree_map(
                lambda *x: jnp.stack(x), *(checkpoints[i] for i in indices)
            )
            segment_starts = [starts[i] for i in indices]
            if single:
                segment_starts[-1] = -1
            start_group = jnp.asarray(segment_starts, dtype=jnp.int32)

            def scan_segment(fields, x):
                checkpoint, start = x
                def advance(fields):
                    _, out = run_scan(checkpoint, start, length, save)
                    return run_adjoint(fields, checkpoint, start, length, out[1])
                if single:
                    empty = jnp.zeros((length,) + source_gradient.shape[1:], jnp.float32) if source_grad else []
                    return cond(start >= 0, advance, lambda f: (f, empty), fields)
                return advance(fields)

            fields, out = scan(scan_segment, fields, (checkpoint_group, start_group))
            return fields, out[:1] if single and source_grad else out

        short = list(range(Ncp - 1, r - 1, -1))
        if short:
            fields, source_group = run_segments(fields, short, q)
            if source_grad:
                source_gradient_parts.append(source_group[::-1].reshape(
                    (-1,) + source_group.shape[2:]
                ))

        long = list(range(r - 1, -1, -1))
        if long:
            fields, source_group = run_segments(fields, long, q + 1)
            if source_grad:
                source_gradient_parts.append(source_group[::-1].reshape(
                    (-1,) + source_group.shape[2:]
                ))

        lp, lr, lu, grad = fields[:4]
        if save["Du_FULL"]:
            Du_next = fields[-1]

        u0_roi = u0.ROILeft if pars["den"] else None
        adj_last = adjoint_at0([lp, lr, lu], med, MT, adj_src[0], params=params, Du1=Du_next)
        grad = close_gradient(adj_last, pars, grad, med, params=params, p0=p0, u0_roi=u0_roi)
        grad = {
            k: jnp.squeeze(v, 0) if jnp.asarray(v).ndim > 0 else v
            for k, v in grad.items()
        }
        output.update(grad)
        if source_grad:
            source_gradient = jnp.concatenate(source_gradient_parts[::-1], axis=0)[:source_nt]
            if source_nt < transmit.Nts:
                padding = [(0, transmit.Nts - source_nt)] + [(0, 0)] * (source_gradient.ndim - 1)
                source_gradient = jnp.pad(source_gradient, padding)
            output["source"] = source_gradient

    return output


        
