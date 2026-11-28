# Reconstruction example

The [Section 5 example](../Examples/Section5/README.md) estimates sound speed from USCT data and uses it in the PACT reconstruction.

## Optimization

| Object | Description |
| :---: | :--- |
| [BB](../pausct/optim/optimizer.py) | Barzilai–Borwein steps with nonmonotone backtracking for PACT. |
| [RDA](../pausct/optim/optimizer.py) | Weighted regularized dual averaging with backtracking and a fixed iteration count for USCT. |
| [TVpenalty](../pausct/optim/proximal.py) | Isotropic total variation and its constrained proximal map, evaluated by fast gradient projection. |
| [proj_box](../pausct/optim/proximal.py) | Bounds within the support and a fixed background outside it. |

`optimize` takes `eval_loss` for the data-fidelity value and `eval_grad` for the value and gradient. In the USCT example, RDA's `sample` callback passes the current transmit weights and encoded data to both functions.
