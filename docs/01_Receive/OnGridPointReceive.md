# OnGridPointReceive

- `OnGridPointReceive(domain, positions)` samples pressure at the nearest k-PSTD grid point to each supplied position.
- Supply `positions` in meters with shape `(elements, dimensions)`, in `(x, y)` or `(x, y, z)` order.

```python
from pausct.transducer.receive import OnGridPointReceive

positions = [(-10e-3, 0.), (10e-3, 0.)]  # [m]
op_receive = OnGridPointReceive(domain, positions)
ops = {'receive': op_receive}
```
