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
from pausct.optim.optimizer import RDA
from pausct.optim.proximal import proj_box, TVpenalty
from pausct.transducer.transmit import FiniteSizeTransmit
from pausct.transducer.interp import TimeInterp
from pausct.transducer.conv import FrequencyFilter, fir_response
from pausct.utils.load import load_apertures_npz
from pausct.transducer.receive import FiniteApertureReceive
from pausct.utils.structure import AcousticProperty


path = Path(__file__).resolve().parent
inputs = path / 'inputs'
back = {'vp': 1520.6, 'den': 1000., 'aa': .0022}
dt_data, Nt_data = 60e-9, 2400
c_ref = 1600.
stages = ((1.2, .15, 1.6e5),
          (.9, .15, 7e4),
          (.6, .7, 1.6e4))


def run(h, weight, step, rng, previous=None):
    output = path / f'outputs/usct/{h:.1f}mm'
    output.mkdir(parents=True, exist_ok=True)
    with np.load(path / f'outputs/grids/{h:.1f}mm.npz') as f:
        dx, mask = float(f['dx']), f['mask']
        domain = Domain(N=f['N'].tolist(), dx=(dx, dx, dx), pml=f['pml'].tolist(),
                        offsets=f['offsets'].tolist(), roi=f['roi'].tolist())
        med = AcousticProperty(vp=f.get('vp', back['vp']), den=back['den'], aa=f['aa'], y=1.3, back=back)
    origin = np.array(domain.offsets) + np.array(domain.roi_lo)*dx
    box = proj_box(lb=1400, ub=1600, support=mask, background=back['vp'])
    x0 = med.vp
    if previous is not None:
        x, old_dx, old_origin = previous
        shift = np.round((origin-old_origin)/old_dx + 1, 10)
        x0 = affine_transform(np.pad(x, 1, constant_values=back['vp']), np.eye(3)*dx/old_dx,
                              offset=shift, output_shape=mask.shape, order=1,
                              mode='constant', cval=back['vp'], prefilter=False)
    x0 = box._prox(x0)
    properties = med.as_dict
    del properties['vp']
    properties = jax.device_put(properties)
    dt = h*200e-9
    time = TimeAxis(dt=dt, Nt=round(Nt_data*dt_data/dt))
    apertures = load_apertures_npz(inputs / 'apertures.npz')
    receive = FiniteApertureReceive(domain, apertures, tolerance=.075, batch_size=256)
    with np.load(inputs / 'usct_waveforms.npz') as f:
        waveform = f[f'{h:.1f}mm']
    transmit = FiniteSizeTransmit(domain, receive, waveform=waveform, dt=dt,
                                  vp_water=back['vp'], source_mode='pressure', shared=True)
    cutoff = np.float32(1400) / (np.float32(2) * np.max(np.array(dx, np.float32)))
    b = firwin(401, cutoff, fs=np.float32(1) / np.float32(dt_data),
               window='hamming').astype(np.float32)
    H_filter, n_fft = fir_response(b, Nt_data + 1, shift=len(b) // 2)
    ops = {
        'receive': receive,
        'transmit': transmit,
        'filter': FrequencyFilter(H_filter, n_fft),
        'up': TimeInterp(time.to_array(), TimeAxis(dt_data, Nt_data).to_array()),
    }
    filter_data = eqx.filter_jit(ops['filter'].forward)
    data = np.load(path / 'outputs/data/data_usct_noisy.npy', mmap_mode='r')
    tx_indices = np.load(inputs / 'tx_indices.npy')

    @eqx.filter_jit
    def evaluate(x, properties, w, measured, pars=()):
        medium = Medium(domain, vp=x, **properties, back=med.back, ref=c_ref)
        return onetime_solver(medium, time, data=measured, loss=half_squared_sum, pars=pars,
                              source_weights=w, ops=ops, batched_fft_lossy=(h == 1.2))

    def sample():
        signs = rng.choice(np.array([-1, 1], np.float32), len(tx_indices))
        measured = (signs @ data.reshape(len(tx_indices), -1)).reshape(data.shape[1:])
        w = np.zeros(receive.count, np.float32)
        w[tx_indices] = signs
        return jnp.asarray(w), filter_data(jnp.asarray(measured))

    def loss(x, w, measured):
        return np.float32(evaluate(x, properties, w, measured)['loss'])

    def grad(x, w, measured):
        out = evaluate(x, properties, w, measured, pars=('vp',))
        return np.float32(out['loss']), np.asarray(out['vp'])*mask

    def save(it, x, value):
        np.savez(output / 'vp.partial.npz', vp=x, iteration=it, dx=dx, offsets=origin)
        (output / 'vp.partial.npz').replace(output / 'vp.npz')

    weight = np.float32(weight)
    tv = TVpenalty(mask.shape, box, dx=dx, maxiter=200, erel=1e-6, bg_val=back['vp'])
    opt = RDA(gamma=step, alpha_max=1, bg_val=back['vp'],
              prox=lambda x, s: tv._prox(x, weight*s), penalty=lambda x: weight*tv._eval(x))
    x, _ = opt.optimize(x0, loss, grad, max_iter=200, sample=sample, callback=save)
    return x, dx, origin


if __name__ == '__main__':
    rng = np.random.default_rng(2026091702)
    previous = None
    for h, weight, step in stages:
        previous = run(h, weight, step, rng, previous)
        jax.clear_caches()
