import math

import numpy as np


def num_points(measure, dx, element_dim, upsampling_rate):
    unit_measure = np.prod(dx) ** np.float32(element_dim / len(dx))
    num = measure / unit_measure * upsampling_rate
    num_round = round(float(num))
    return num_round if math.isclose(num, num_round, rel_tol=1e-6, abs_tol=1e-3) else math.ceil(num)
