# Domain setup

## Spatial domain

`Domain(N, dx, pml, offsets, roi=None)` defines the Cartesian grid, the PML, and the region of interest (ROI) for medium-property gradients.

| Parameter | Manuscript notation | Description |
| :---: | :---: | :--- |
| `N` | $(N_1,\ldots,N_d)$ | Full-grid shape, including the PML. |
| `dx` | $(d_{x_1},\ldots,d_{x_d})$ | Grid spacings [m]. |
| `pml` | $(N_{\mathrm{PML},1},\ldots,N_{\mathrm{PML},d})$ | PML thickness on each face in grid points. |
| `offsets` | $(x_1^{[\mathbf{0}]},\ldots,x_d^{[\mathbf{0}]})$ | Coordinates of the first full-grid point [m]. |
| `roi` | $\mathbb N_{\mathrm{ROI}}$ | Grid points to trim from each end of the non-PML region along each axis. Use `0` to keep an end at the non-PML boundary. `None` uses the full non-PML region. |

Supply `N`, `dx`, `pml`, and `offsets` as tuples in `(x, y)` or `(x, y, z)` order. For `roi`, give one `(left, right)` pair per axis in the same order, for example `((0, 40), (20, 40))` in 2D.

## Time axis

`TimeAxis(dt, Nt)` defines a uniform time grid from `0` to `Nt * dt`.

| Parameter | Manuscript notation | Description |
| :---: | :---: | :--- |
| `dt` | $d_t$ | _k_-PSTD time step [s]. |
| `Nt` | $L$ | Number of updates. The pressure trace has `Nt + 1` samples, including time zero. |

