---
title: Densities and potentials on a grid
short: Grids and potentials
summary: The integration grid, basis functions and densities at its points, and functionals of them.
runs: CPU, GPU
examples: ex09 ex15 ex38
notes: xc-grids
context: Grids
keywords: grid integration becke lebedev density on grid rho gradient potential evaluate functional func_compute orbital values own functional machine learning
---

A density at points, with weights to integrate it:

```python title="density_on_grid.py"
import numpy as np

from pyfock import Basis, DFT, Grids, Integrals, Mol, XC

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

grid = Grids(mol, level=3, ncores=4)
phi = Integrals.bf_val_helpers.eval_bfs(basis, grid.coords, parallel=True)     # (points, functions)
rho = Integrals.bf_val_helpers.eval_rho(phi, dmat)                             # density at every point

print('Points:', grid.size)
print('Electrons: %.5f' % (rho @ grid.weights))

# the exchange energy of the local density approximation for this density
energy_per_electron, potential = XC.func_compute(1, rho, use_gpu=False)
print('LDA exchange (Ha): %.6f' % (grid.weights @ (rho * energy_per_electron)))
```

```output
Points: 33698
Electrons: 10.00000
LDA exchange (Ha): -8.107379
```

`grid.coords` are the points in Bohr. Any other array of points with three columns works in `eval_bfs`, so you can also calculate the density along a line or on a plane.

## Gradients

`eval_bfs_and_grad` also returns the derivatives of the basis functions, and from them the gradient of the density:

```python
phi, dphi = Integrals.bf_val_helpers.eval_bfs_and_grad(basis, grid.coords, parallel=True)
gradient = 2 * np.einsum('xgi,ij,gj->xg', dphi, dmat, phi)
sigma = np.sum(gradient ** 2, axis=0)
```

## Functionals

`XC.func_compute(number, rho, sigma, tau)` evaluates a functional of PyFock by its LibXC number and returns the energy per electron and the derivatives. The [`XC` page](../../api/XC.html) has the details.

## The matrix of a potential

A potential given at the grid points becomes a matrix in the basis functions in one line. This is how to add your own term to an [SCF of your own](integrals.md):

```python
V = phi.T @ (phi * (grid.weights * potential)[:, None])
```

## Choosing the grid

| Option of `Grids` | Meaning |
|---|---|
| `level` | 0 to 9, 3 by default |
| `points_per_element` | radial and angular points per element, `{'O': (75, 302)}` |
| `pruning` | `None` keeps the full angular grid at every radius |
| `size_adjustment` | how the borders between atoms of different size are set |

The arguments go into `dft.grids_options` to use them in a DFT calculation, or pass a finished grid with `DFT(..., grids=grid)`.
