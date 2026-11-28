from pathlib import Path
import numpy as np
from scipy.io import loadmat

path = Path(__file__).resolve().parent / 'results'
for file in sorted(path.glob('*_pausct.npz')):
    name = file.stem.removesuffix('_pausct')
    other = path / (name + '_kwave.mat')
    if not other.exists():
        print(name, ': k-Wave not run')
        continue
    with np.load(file) as p:
        k = loadmat(other)
        a, b = p['pressure'].astype(np.float64), k['pressure'].astype(np.float64)
        error = 100 * np.linalg.norm(a-b) / np.linalg.norm(b)
        print(f'{name}: relative RMS {error:.5f}%')
