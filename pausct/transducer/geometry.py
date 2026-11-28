import numpy as np


def pack_apertures(quadratures, apodization=None, path=None):
    ndim = quadratures[0]["positions"].shape[1]
    positions, weights, apod = [], [], []
    measure = np.empty(len(quadratures), dtype=np.float32)
    normals = np.empty((len(quadratures), ndim), dtype=np.float32)
    centers = np.empty((len(quadratures), ndim), dtype=np.float32)

    for i, quadrature in enumerate(quadratures):
        n = len(quadrature["positions"])
        positions.append(np.asarray(quadrature["positions"], dtype=np.float32))
        weights.append(np.asarray(quadrature["quadrature_weights"], dtype=np.float32))
        a = 1 if apodization is None else apodization[i]
        apod.append(np.broadcast_to(a, (n,)).astype(np.float32))
        measure[i] = quadrature["measure"]
        normals[i] = quadrature["normal_vector"]
        centers[i] = np.sum(
            quadrature["positions"] * quadrature["quadrature_weights"][:, None],
            axis=0,
        )

    array_center = centers.mean(axis=0)
    for i in range(len(quadratures)):
        if np.dot(normals[i], array_center - centers[i]) < 0:
            normals[i] *= -1

    apertures = {
        "positions": positions,
        "apodization": apod,
        "quadrature_weights": weights,
        "measure": measure,
        "element_dim": np.int32(quadratures[0]["element_dim"]),
        "normal_vectors": normals,
    }
    if path is not None:
        arrays = dict(apertures)
        for key in ("positions", "apodization", "quadrature_weights"):
            arrays[key] = np.concatenate(apertures[key])
        arrays["point_offsets"] = np.cumsum([0] + [len(p) for p in positions])
        np.savez(path, **arrays)
    return apertures
