from pausct.utils.load import load_apertures_npz
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import affine_transform
from scipy.signal import firwin

from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import Domain, TimeAxis
from pausct.base.medium import Medium
from pausct.data_fidelity import half_squared_sum
from pausct.optim.optimizer import BB
from pausct.optim.proximal import proj_box, TVpenalty
from pausct.transducer.conv import CausalConvolution, FrequencyFilter, fir_response
from pausct.transducer.interp import TimeInterp
from pausct.utils.load import load_receive_response_npz
from pausct.transducer.receive import FiniteApertureReceive
from pausct.utils.structure import AcousticProperty


path = Path(__file__).resolve().parent
inputs = path / 'inputs'
back = {'vp': 1520.6, 'den': 1000., 'aa': .0022}
dt_data, Nt_data = 60e-9, 2400
use_usct_sos = True
stages = ((1.2, 8e-6, 6e+11),
          (.8, 8e-6, 6e+11),
          (.5, 4e-5, 2e+12))


def run(h, weight, alpha, previous=None):
    case = 'pact' if use_usct_sos else 'pact_homogeneous'
    output = path / f'outputs/{case}/{h:.1f}mm'
    output.mkdir(parents=True, exist_ok=True)
    with np.load(path / f'outputs/grids/{h:.1f}mm.npz') as f:
        dx, mask = float(f['dx']), f['mask']
        domain = Domain(N=f['N'].tolist(), dx=(dx, dx, dx), pml=f['pml'].tolist(),
                        offsets=f['offsets'].tolist(), roi=f['roi'].tolist())
        med = AcousticProperty(vp=back['vp'], den=back['den'], aa=f['aa'], y=1.3, back=back)
    origin = np.array(domain.offsets) + np.array(domain.roi_lo)*dx
    if use_usct_sos:
        with np.load(path / 'outputs/usct/0.6mm/vp.npz') as f:
            sos_dx = float(f['dx'])
            shift = np.round((origin-f['offsets'])/sos_dx + 1, 10)
            med.vp = affine_transform(np.pad(f['vp'], 1, constant_values=back['vp']),
                                      np.eye(3)*dx/sos_dx, offset=shift, output_shape=mask.shape,
                                      order=1, mode='constant', cval=back['vp'], prefilter=False)
    box = proj_box(lb=0, support=mask, background=0)
    if previous is None:
        x0 = np.zeros(mask.shape, np.float32)
    else:
        x, old_dx, old_origin = previous
        shift = np.round((origin-old_origin)/old_dx + 1, 10)
        x0 = affine_transform(np.pad(x, 1), np.eye(3)*dx/old_dx,
                              offset=shift, output_shape=mask.shape, order=1,
                              mode='constant', cval=0, prefilter=False)
    p0 = box._prox(x0)
    properties = jax.device_put(med.as_dict)
    dt = h*200e-9
    time = TimeAxis(dt=dt, Nt=round(Nt_data*dt_data/dt))
    apertures = load_apertures_npz(inputs / 'apertures.npz')
    receive = FiniteApertureReceive(domain, apertures, tolerance=.075, batch_size=256)
    H = load_receive_response_npz(inputs / 'receive_response_60ns.npz')
    cutoff = np.float32(1400) / (np.float32(2) * np.max(np.array(dx, np.float32)))
    b = firwin(401, cutoff, fs=np.float32(1) / np.float32(dt_data),
               window='hamming').astype(np.float32)
    H_filter, n_fft = fir_response(b, Nt_data + 1, shift=len(b) // 2)
    ops = {
        'receive': receive,
        'filter': FrequencyFilter(H_filter, n_fft),
        'ETIR': CausalConvolution(H),
        'up': TimeInterp(time.to_array(), TimeAxis(dt_data, Nt_data).to_array()),
    }
    data = np.load(path / 'outputs/data/data_pact_noisy.npy', mmap_mode='r')
    data = eqx.filter_jit(ops['filter'].forward)(jnp.asarray(data))
    crop = tuple(slice(a-p, a-p+n) for a, p, n in zip(domain.roi_lo, domain.pml, mask.shape))

    @eqx.filter_jit
    def evaluate(x, properties, measured, pars=(), prediction=None):
        medium = Medium(domain, **properties, back=med.back, ref='max')
        out = onetime_solver(medium, time, p0=x, ops=ops,
                             data=measured, loss=half_squared_sum, pars=pars,
                             return_data=True, prediction=prediction, batched_fft_lossy=(h == 1.2))
        if pars:
            out['p0'] = out['p0'][crop]
        return out

    prediction = current_prediction = first_prediction = None

    def loss(x, step=1):
        nonlocal first_prediction, prediction
        if step == 1:
            out = evaluate(x, properties, data)
            prediction = first_prediction = out['data']
            return np.float32(out['loss'])
        prediction = current_prediction + step*(first_prediction-current_prediction)
        return np.float32(half_squared_sum.eval(prediction, data))

    def grad(x):
        nonlocal prediction, current_prediction
        out = evaluate(x, properties, data, pars=('p0',), prediction=prediction)
        current_prediction = prediction = out['data']
        return np.float32(out['loss']), np.asarray(out['p0'])*mask

    def save(it, x, value):
        np.savez(output / 'p0.partial.npz', p0=x, iteration=it, dx=dx, offsets=origin)
        (output / 'p0.partial.npz').replace(output / 'p0.npz')

    weight = np.float32(weight)
    tv = TVpenalty(mask.shape, box, dx=dx, maxiter=200, erel=1e-6)
    opt = BB(alpha_init=alpha, tol_rel=2e-4,
             prox=lambda x, s: tv._prox(x, weight*s), penalty=lambda x: weight*tv._eval(x))
    x, _ = opt.optimize(p0, loss, grad, max_iter=100, callback=save, eval_trial=loss)
    return x, dx, origin


if __name__ == '__main__':
    previous = None
    for h, weight, alpha in stages:
        previous = run(h, weight, alpha, previous)
        jax.clear_caches()
