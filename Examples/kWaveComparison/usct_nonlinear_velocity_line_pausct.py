from pathlib import Path

import jax
import numpy as np
from scipy.io import loadmat
from pausct.utils.load import load_apertures_npz
from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import Domain, TimeAxis
from pausct.base.medium import Medium
from pausct.utils.structure import AcousticProperty
from pausct.transducer.receive import FiniteApertureReceive
from pausct.transducer.transmit import FiniteSizeTransmit

path = Path(__file__).resolve().parent
inputs = path / 'inputs'
a = loadmat(inputs / 'input.mat', squeeze_me=True)
N, dx, pml = tuple(map(int, a['N'])), float(a['dx']), int(a['pml'])
domain = Domain(N, (dx, dx), (pml, pml), (-N[0]*dx/2, -N[1]*dx/2))
time_axis = TimeAxis(a['dt'], int(a['Nt']))
apertures = load_apertures_npz(inputs / 'apertures.npz')
receive = FiniteApertureReceive(domain, apertures, tolerance=float(a['tolerance']))
ops = {'receive':receive}
back = {'vp':float(a['vp'][0, 0]), 'den':float(a['den'][0, 0]),
        'aa':float(a['aa'][0, 0]), 'BonA':float(a['BonA'][0, 0])}
med = AcousticProperty(vp=a['vp'], den=a['den'], aa=a['aa'], y=a['y'],
                       BonA=a['BonA'], back=back)
back = med.back

waveform = a['velocity']
ops['transmit'] = FiniteSizeTransmit(domain, receive, waveform=waveform, dt=a['dt'],
    vp_water=back['vp'], source_mode='velocity', normal_vectors=apertures['normal_vectors'], source_kspace_correction=True, shared=True)
weights = np.zeros(len(a['centers']), np.float32)
weights[a['tx']] = 1

@jax.jit
def forward(properties, p0, weights):
    medium = Medium(domain, **properties, back=back, ref='max')
    return onetime_solver(medium, time_axis, p0=p0, ops=ops,
                          source_weights=weights, return_pressure=True, batched_fft_lossy=True)['pressure']


args = jax.device_put((med.as_dict, None, weights))
ops = jax.device_put(ops)
pressure = np.asarray(forward(*args))
out = path / 'results'
out.mkdir(exist_ok=True)
np.savez(out / 'usct_nonlinear_velocity_line_pausct.npz', pressure=pressure)
