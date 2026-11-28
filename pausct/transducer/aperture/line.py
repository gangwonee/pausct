import numpy as np

from ._sampling import num_points


def make_line_quadrature(vertices, dx, upsampling_rate):
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.shape != (2, 2) or np.array_equal(vertices[0], vertices[1]):
        raise ValueError('vertices must contain two distinct 2D points, with shape (2, 2).')
    center = vertices.mean(axis=0)
    edge = vertices[1] - vertices[0]
    length = np.linalg.norm(edge)
    tangent = edge / length
    normal = np.array([-tangent[1], tangent[0]])
    dx = np.asarray(dx, dtype=np.float32)

    n = num_points(length, dx, 1, upsampling_rate)
    offsets = (np.arange(n, dtype=np.float32) + 0.5) / n - 0.5
    positions = center + offsets[:, None] * edge

    return {
        "positions": positions,
        "quadrature_weights": np.full(n, 1 / n, dtype=np.float32),
        "measure": length,
        "element_dim": 1,
        "normal_vector": normal,
    }
