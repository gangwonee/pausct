from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from pausct.base.domain import Domain
from pausct.transducer.aperture import make_line_quadrature
from pausct.transducer.functions import loc2ind
from pausct.transducer.geometry import pack_apertures
from pausct.utils.load import load_p0_npz, load_transmit_waveform_npz


def main():
    path = Path(__file__).resolve().parent
    shared = path.parent / 'Section4_2and3' / 'inputs'
    output = path / 'inputs'
    dx, dt, Nt, pml = 0.1e-3, 20e-9, 8640, 80

    with np.load(shared / 'med.npz') as f:
        medium = dict(f)
    p0 = load_p0_npz(shared / 'p0.npz')
    pressure = load_transmit_waveform_npz(shared / 'source_20ns.npz', dt)
    water_impedance = medium['den'][0, 0] * medium['vp'][0, 0]
    velocity = pressure / water_impedance

    vertices = np.load(shared / 'aperture_vertices.npy')
    centers = vertices.mean(axis=1).astype(np.float32)
    tx = np.arange(0, len(vertices), 24, dtype=np.int32)
    quadratures = [make_line_quadrature(v, (dx, dx), upsampling_rate=4) for v in vertices]
    points = np.empty((len(quadratures), 1), dtype=object)
    for i, quadrature in enumerate(quadratures):
        points[i, 0] = quadrature['positions'].T

    N = medium['vp'].shape
    domain = Domain(N, (dx, dx), (pml, pml), tuple(-n*dx/2 for n in N))
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        prepared = Path(temporary)
        apertures = pack_apertures(quadratures, path=prepared / 'apertures.npz')
        savemat(prepared / 'input.mat', {
            **medium, 'p0': p0, 'pressure': pressure, 'velocity': velocity,
            'centers': centers, 'indices': loc2ind(domain, centers),
            'points': points, 'measure': apertures['measure'],
            'normals': apertures['normal_vectors'], 'tx': tx,
            'N': np.array(N, dtype=np.int32), 'dx': dx, 'dt': dt, 'Nt': Nt,
            'pml': pml, 'pml_alpha': 40., 'tolerance': 0.05,
        }, do_compression=True)
        (prepared / 'apertures.npz').replace(output / 'apertures.npz')
        (prepared / 'input.mat').replace(output / 'input.mat')
    print(f'Prepared comparison inputs for transmit elements {tx.tolist()} (zero-based).')


if __name__ == '__main__':
    main()
