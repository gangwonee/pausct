from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from pausct.acoustics.pstd import onetime_solver
from pausct.base.domain import Domain, TimeAxis
from pausct.base.medium import Medium
from pausct.log import setup_log, summary, log
from pausct.transducer.transmit import FiniteSizeTransmit
from pausct.transducer.conv import CausalConvolution
from pausct.utils.load import load_apertures_npz, load_receive_response_npz
from pausct.transducer.receive import FiniteApertureReceive
from pausct.utils.structure import AcousticProperty


path = Path(__file__).resolve().parent
inputs, output = path / 'inputs', path / 'outputs/data'
back = {'vp': 1520.6, 'den': 993.359924, 'aa': .0022}
dx, pml, offsets = .0003, (20,)*3, (-.108, -.108, -.006)
dt, dt_data, Nt = 60e-9, 60e-9, 2400


def main():
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'data_usct.npy').exists():
        raise FileExistsError(output / 'data_usct.npy')
    setup_log(output / 'data_usct.log')
    with np.load(inputs / 'med.npz') as f:
        med = AcousticProperty(back=back, **f)
    domain = Domain(N=med.vp.shape, dx=(dx, dx, dx), pml=pml, offsets=offsets)
    time = TimeAxis(dt=dt, Nt=Nt)
    apertures = load_apertures_npz(inputs / 'apertures.npz')
    receive = FiniteApertureReceive(domain, apertures, tolerance=.075, batch_size=256)
    with np.load(inputs / 'usct_waveforms.npz') as f:
        waveform = f['data_generation']
    transmit = FiniteSizeTransmit(domain, receive, waveform=waveform, dt=dt,
                                  vp_water=back['vp'], source_mode='pressure',
                                  source_kspace_correction=True, shared=True)
    H = load_receive_response_npz(inputs / 'receive_response_60ns.npz')
    ops = {
        'receive': receive,
        'transmit': transmit,
        'ETIR': CausalConvolution(H),
    }
    summary(domain=domain, time_axis=time, ops=ops, dt_data=dt_data)
    properties = jax.device_put(med.as_dict)
    tx_indices = np.load(inputs / 'tx_indices.npy')

    @eqx.filter_jit
    def forward(properties, weights):
        medium = Medium(domain, **properties, back=med.back, ref='max')
        return onetime_solver(medium, time, source_weights=weights, ops=ops, return_data=True, batched_fft_lossy=False)['data']

    data = np.lib.format.open_memmap(output / 'data_usct.partial.npy', mode='w+',
                                    dtype=np.float32, shape=(len(tx_indices), Nt+1, receive.count))
    for i, index in enumerate(tx_indices):
        weights = np.zeros(receive.count, np.float32)
        weights[index] = 1
        voltage = np.asarray(forward(properties, weights))
        if not np.isfinite(voltage).all() or not np.any(voltage):
            raise FloatingPointError(f'Invalid data for shot {i}')
        data[i] = voltage
        data.flush()
        log(f'Shot {i+1}/{len(tx_indices)}: element {index}')
    del data
    (output / 'data_usct.partial.npy').replace(output / 'data_usct.npy')


if __name__ == '__main__':
    main()
