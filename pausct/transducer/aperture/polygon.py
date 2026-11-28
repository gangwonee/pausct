import numpy as np

from ._sampling import num_points


def _split_triangle(a, b, c, n, triangles):
    if n == 1:
        triangles.append((a, b, c))
        return

    # Recursively bisect the longest edge.
    edges = (np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))
    a, b, c = ((a, b, c), (b, c, a), (c, a, b))[np.argmax(edges)]
    middle = (a + b) / 2
    _split_triangle(a, middle, c, n // 2, triangles)
    _split_triangle(middle, b, c, n - n // 2, triangles)


def make_polygon_quadrature(vertices, dx, upsampling_rate):
    # Composite triangle-centroid quadrature for a convex planar polygon in 3D.
    vertices = np.asarray(vertices, dtype=np.float32)
    dx = np.asarray(dx, dtype=np.float32)

    center = vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(vertices - center, full_matrices=False)
    plane = (vertices - center) @ axes[:2].T
    order = np.argsort(np.arctan2(plane[:, 1], plane[:, 0]))
    vertices = vertices[order]
    start = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))[0]
    vertices = np.roll(vertices, -start, axis=0)
    if tuple(vertices[-1]) < tuple(vertices[1]):
        vertices = np.concatenate((vertices[:1], vertices[:0:-1]))

    edges = vertices - center
    areas = np.linalg.norm(np.cross(edges, np.roll(edges, -1, axis=0)), axis=1) / 2
    measure = areas.sum()

    n = max(num_points(measure, dx, 2, upsampling_rate), len(vertices))
    counts = np.maximum(1, np.ceil(n * areas / measure).astype(int))

    triangles = []
    for b, c, count in zip(vertices, np.roll(vertices, -1, axis=0), counts):
        _split_triangle(center, b, c, count, triangles)

    triangles = np.asarray(triangles)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    weights = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 / measure

    normal = axes[-1] / np.linalg.norm(axes[-1])
    return {
        "positions": (a + b + c) / 3,
        "quadrature_weights": weights,
        "measure": measure,
        "element_dim": 2,
        "normal_vector": normal,
    }
