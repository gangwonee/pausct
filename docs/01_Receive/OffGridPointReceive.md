# OffGridPointReceive
- `prepare_point_interpolation(domain, positions, *, tolerance=0.05, batch_size=256)` returns an `InterpolationCoefficients` object with the grid indices and truncated sinc weights for each point receiver.
- `OffGridPointReceive(point_coeffs)` uses these weights to interpolate pressure at the point positions.
- Supply `positions` in meters with shape `(elements, dimensions)`, in `(x, y)` or `(x, y, z)` order.

| Option | Description |
| :---: | :--- |
| `tolerance` | Controls the sinc support. Smaller values keep grid points farther from the element. |
| `batch_size` | Maximum number of elements processed together during coefficient preparation or evaluation. |

```python
from pausct.transducer.spatial_weights import prepare_point_interpolation
from pausct.transducer.receive import OffGridPointReceive

positions = [(-10.03e-3, 0.02e-3), (10.02e-3, -0.03e-3)]  # [m]
point_coeffs = prepare_point_interpolation(domain, positions)
op_receive = OffGridPointReceive(point_coeffs)
ops = {'receive': op_receive}
```
