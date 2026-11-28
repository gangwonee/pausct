import numpy as np

from ._sampling import num_points


def make_ellipse_quadrature(center, axis_1, axis_2, dx, upsampling_rate):
    center = np.asarray(center, dtype=np.float32)
    axis_1 = np.asarray(axis_1, dtype=np.float32)
    axis_2 = np.asarray(axis_2, dtype=np.float32)
    dx = np.asarray(dx, dtype=np.float32)

    normal = np.cross(axis_1, axis_2)
    measure = np.float32(np.pi * np.linalg.norm(normal))
    n = num_points(measure, dx, 2, upsampling_rate)

    index = np.arange(n, dtype=np.float32)
    radius = np.sqrt((index + 0.5) / n)
    # Vogel-type golden-angle sampling: doi:10.1016/0025-5564(79)90080-4
    angle = np.float32(np.pi * (3 - np.sqrt(5))) * index
    positions = (
        center
        + (radius * np.cos(angle))[:, None] * axis_1
        + (radius * np.sin(angle))[:, None] * axis_2
    )
    normal /= np.linalg.norm(normal)

    return {
        "positions": positions.astype(np.float32),
        "quadrature_weights": np.full(n, 1 / n, dtype=np.float32),
        "measure": measure,
        "element_dim": 2,
        "normal_vector": normal,
    }
