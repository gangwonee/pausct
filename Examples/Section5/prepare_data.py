from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter


path = Path(__file__).resolve().parent
inputs, output = path / 'inputs', path / 'outputs/data'
snr_db = 20.
usct_seed, pact_seed = 2026091701, 2026091801


def main():
    clean = np.load(output / 'data_usct.npy', mmap_mode='r')
    tx = np.load(inputs / 'tx_indices.npy')
    energy = 0.
    for shot, index in zip(clean, tx):
        energy += np.einsum('ij,ij->', shot, shot, dtype=np.float64)
        channel = shot[:, index].astype(np.float64)
        energy -= np.dot(channel, channel)
    count = len(clean)*clean.shape[1]*(clean.shape[2]-1)
    rms = np.sqrt(energy/count)
    sigma = np.float32(rms/10**(snr_db/20))

    target = output / 'data_usct_noisy.npy'
    if not target.exists():
        partial = target.with_suffix('.partial.npy')
        noisy = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                          shape=clean.shape)
        rng = np.random.default_rng(usct_seed)
        for i, shot in enumerate(clean):
            noisy[i] = shot + rng.standard_normal(shot.shape, dtype=np.float32)*sigma
            if (i+1) % 32 == 0 or i+1 == len(clean):
                print(f'USCT noise: {i+1}/{len(clean)} shots', flush=True)
        noisy.flush()
        del noisy
        partial.replace(target)

    target = output / 'data_pact_noisy.npy'
    if not target.exists():
        clean = np.load(output / 'data_pact.npy', mmap_mode='r')
        noise = np.random.default_rng(pact_seed).standard_normal(clean.shape, dtype=np.float32)
        noise *= sigma
        partial = target.with_suffix('.partial.npy')
        np.save(partial, clean + noise)
        partial.replace(target)

    target = output / 'noise.npz'
    if not target.exists():
        partial = target.with_suffix('.partial.npz')
        np.savez(partial, sigma_V=sigma, usct_nonself_rms_V=rms,
                 usct_target_snr_db=snr_db, usct_seed=usct_seed, pact_seed=pact_seed)
        partial.replace(target)
    print(f'Noise standard deviation: {sigma:.8g} V', flush=True)

    prepare_recon_inputs()


def prepare_recon_inputs():
    with np.load(inputs / 'recon_masks.npz') as f:
        support = f['support']
        region = tuple(slice(a, a+n) for a, n in zip(f['start'], support.shape))
        ref_dx, ref_origin = float(f['dx']), f['offsets']
        support_map = np.zeros(tuple(f['N']), dtype=bool)
        support_map[region] = support
        aa_water = np.float32(.0022)
        aa_map = np.full(support_map.shape, aa_water, dtype=np.float32)
        aa_map[region] = np.where(f['tissue'], f['aa_breast'], aa_water)

    grids = (
        (1.2, (180, 180, 100), 5, -.006),
        (.9, (240, 240, 134), 7, -.0063),
        (.6, (360, 360, 200), 10, -.006),
        (.8, (270, 270, 150), 8, -.0064),
        (.5, (432, 432, 240), 12, -.006),
    )
    folder = path / 'outputs/grids'
    folder.mkdir(parents=True, exist_ok=True)
    for h, N, pml, z_origin in grids:
        dx = h*1e-3
        offsets = np.array((-.108, -.108, z_origin))
        transform = dict(matrix=np.eye(3)*dx/ref_dx,
                         offset=np.round((offsets-ref_origin)/ref_dx, 10),
                         output_shape=N, mode='constant', prefilter=False)
        support = affine_transform(support_map, order=0, cval=False, **transform)
        interior = support[(slice(pml, -pml),)*3]
        roi = []
        crop = []
        for axis, size in enumerate(interior.shape):
            active = np.flatnonzero(interior.any(axis=tuple(i for i in range(3) if i != axis)))
            lo, hi = active[0], active[-1] + 1
            roi.append((lo, size-hi))
            crop.append(slice(lo+pml, hi+pml))
        crop = tuple(crop)
        mask = support[crop]
        aa = affine_transform(aa_map, order=1, cval=aa_water, **transform)
        aa = gaussian_filter(aa, ref_dx/dx, mode='nearest')[crop].copy()
        aa[~mask] = aa_water
        fields = dict(N=N, dx=dx, pml=(pml,)*3, offsets=offsets, roi=roi, mask=mask, aa=aa)
        if h == 1.2:
            with np.load(inputs / 'med.npz') as phantom:
                vp = affine_transform(phantom['vp'], order=1, cval=1520.6, **transform)
            vp = np.clip(gaussian_filter(vp, 8/h, mode='nearest')[crop], 1400., 1600.)
            vp[~mask] = 1520.6
            fields['vp'] = vp
        target = folder / f'{h:.1f}mm.npz'
        partial = target.with_suffix('.partial.npz')
        np.savez_compressed(partial, **fields)
        partial.replace(target)
        print(f'Reconstruction grid: {h:.1f} mm', flush=True)


if __name__ == '__main__':
    main()
