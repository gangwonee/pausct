import numpy as np

class SpatialDerivative:
    def __init__(self, shape, dx=1, weight=1):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.scale = np.float32(weight) * np.float32(dx) ** np.float32(self.ndim - 1)
        self.slices = [tuple(slice(None, -1) if j == i else slice(None)
                             for j in range(self.ndim)) for i in range(self.ndim)]

    def grad(self, x):
        x = np.asarray(x, dtype=np.float32)
        fields = [np.diff(x, axis=i) for i in range(self.ndim)]
        if self.scale != 1:
            fields = [self.scale * field for field in fields]
        return fields

    def div(self, fields):
        out = np.zeros(self.shape, dtype=fields[0].dtype)
        for i, (field, lo) in enumerate(zip(fields, self.slices)):
            hi = tuple(slice(1, None) if j == i else slice(None) for j in range(self.ndim))
            out[lo] -= field
            out[hi] += field
        if self.scale != 1:
            out *= self.scale
        return out

    def norm(self, fields):
        norm = np.zeros(self.shape, dtype=fields[0].dtype)
        for field, region in zip(fields, self.slices):
            norm[region] += field * field
        return np.sqrt(norm, out=norm)

    def tvnorm(self, x):
        return np.sum(self.norm(self.grad(x)))
