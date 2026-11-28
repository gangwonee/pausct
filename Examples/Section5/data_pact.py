from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import Domain, TimeAxis
from pausct.base.medium import Medium
from pausct.log import setup_log, summary
from pausct.transducer.conv import CausalConvolution
from pausct.utils.load import load_receive_response_npz
from pausct.utils.load import load_apertures_npz, load_p0_npz
from pausct.transducer.receive import FiniteApertureReceive
from pausct.utils.structure import AcousticProperty


path = Path(__file__).resolve().parent
inputs, output = path / 'inputs', path / 'outputs/data'
back = {'vp': 1520.6, 'den': 993.359924, 'aa': .0022}
dx, pml, offsets = .0003, (20,)*3, (-.108, -.108, -.006)
dt, dt_data, Nt = 60e-9, 60e-9, 2400


def main():
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'data_pact.npy').exists():
        raise FileExistsError(output / 'data_pact.npy')
    setup_log(output / 'data_pact.log')
    with np.load(inputs / 'med.npz') as f:
        med = AcousticProperty(back=back, **f)
    p0 = load_p0_npz(inputs / 'p0.npz')
    domain = Domain(N=med.vp.shape, dx=(dx, dx, dx), pml=pml, offsets=offsets)
    time = TimeAxis(dt=dt, Nt=Nt)
    apertures = load_apertures_npz(inputs / 'apertures.npz')
    receive = FiniteApertureReceive(domain, apertures, tolerance=.075, batch_size=256)
    H = load_receive_response_npz(inputs / 'receive_response_60ns.npz')
    ops = {
        'receive': receive,
        'ETIR': CausalConvolution(H),
    }
    summary(domain=domain, time_axis=time, ops=ops, dt_data=dt_data)
    properties = jax.device_put(med.as_dict)

    @eqx.filter_jit
    def forward(properties, initial):
        medium = Medium(domain, **properties, back=med.back, ref='max')
        return onetime_solver(medium, time, p0=initial, ops=ops, return_data=True, batched_fft_lossy=False)['data']

    data = np.asarray(forward(properties, jax.device_put(p0)))
    np.save(output / 'data_pact.partial.npy', data)
    (output / 'data_pact.partial.npy').replace(output / 'data_pact.npy')


if __name__ == '__main__':
    main()
