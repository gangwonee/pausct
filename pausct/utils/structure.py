from dataclasses import dataclass
from typing import Union
import copy
import numpy as np
from pausct.base.utils import db2neper

Scalar = Union[int, float, np.float32, np.float64, np.int32, np.int64]
Array = np.ndarray
All = Union[Scalar, Array]


class Float32Container:
    _fields = ()

    @staticmethod
    def _convert(x):
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            return x.astype(np.float32)
        return np.float32(x)

    def __getitem__(self, key: str):
        return getattr(self, key)

    def __setitem__(self, key: str, value):
        setattr(self, key, self._convert(value))

    @property
    def get_keys(self):
        return [key for key, value in self.as_dict.items() if value is not None]

    @property
    def as_dict(self):
        return {key: self[key] for key in self._fields}

    def apply(self, func, other=None, exclude=()):
        for key in self.get_keys:
            if key in exclude:
                continue

            if other is None:
                self[key] = func(self[key])
            else:
                self[key] = func(self[key], other[key])

    def copy(self):
        return copy.deepcopy(self)

    @staticmethod
    def _crop(x, slices):
        if np.ndim(x) == 0:
            return x
        return x[tuple(slices) + (slice(None),) * (x.ndim - len(slices))]

    def _crop_fields(self, slices, inplace):
        out = self if inplace else copy.copy(self)
        out.apply(lambda x: self._crop(x, slices))
        if not inplace:
            for key, value in self.__dict__.items():
                if getattr(out, key) is value:
                    setattr(out, key, copy.deepcopy(value))
        return out

    def ROI(self, domain, inplace=False):
        slices = [
            slice(lo, lo + n)
            for lo, n in zip(domain.roi_lo, domain.roi_shape)
        ]
        return self._crop_fields(slices, inplace)

    def non_pml(self, domain, inplace=False):
        slices = [
            slice(p, -p if p else None)
            for p in domain.pml
        ]
        return self._crop_fields(slices, inplace)


@dataclass
class AcousticProperty(Float32Container):
    back: dict
    vp: All = None
    den: All = None
    aa: All = None
    y: Scalar = None
    BonA: All = None
    _fields = ("vp", "den", "aa", "y", "BonA")

    def __post_init__(self):
        for key, value in self.as_dict.items():
            self[key] = value
        if self.aa is not None:
            if self.y is None:
                raise ValueError("y must be provided when aa is provided.")
            scale = db2neper(self.y)
            self.aa *= scale
            self.back = {**self.back, "aa": np.float32(self.back["aa"]) * scale}

    def apply(self, func, other=None, exclude=("y",)):
        super().apply(func, other=other, exclude=exclude)

    def save(self, path):
        data = {key: self[key] for key in self.get_keys}
        if self.aa is not None:
            data["aa"] = self.aa / db2neper(self.y)
        np.savez(path, **data)


class InitialPressure(Float32Container):
    # p0: (maps, *spatial_shape).
    _fields = ("p0",)

    def __init__(self, p0):
        self.p0 = np.asarray(p0, dtype=np.float32)
        if self.p0.ndim not in (3, 4) or len(self.p0) == 0:
            raise ValueError('p0 must contain one or more 2D or 3D maps.')
        self.back = {'p0': np.float32(0)}

    def apply(self, func, other=None, exclude=()):
        if 'p0' not in exclude:
            self.p0 = np.stack([func(p) if other is None else func(p, other['p0'])
                                for p in self.p0]).astype(np.float32, copy=False)

    def save(self, path):
        np.savez(path, p0=self.p0)


def apply_pad(xs: Union[AcousticProperty, InitialPressure], pml):
    pad_width = tuple((n, n) for n in pml)
    xs.apply(lambda x, value: np.pad(x, pad_width, constant_values=value)
             if np.ndim(x) else x, xs.back)
