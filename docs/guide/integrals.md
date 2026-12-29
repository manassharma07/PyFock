---
title: Integrals over Gaussian functions
short: Integrals
summary: Overlap, kinetic energy, nuclear attraction, dipole and electron repulsion integrals as NumPy arrays.
runs: CPU, GPU
examples: ex34 ex35 ex36 ex37
context: Integrals
keywords: integrals overlap kinetic nuclear attraction eri electron repulsion 4c2e 3c2e 2c2e rys obara saika dipole matrix numpy teaching own scf hartree fock from scratch
---

The functions of `Integrals` take a `Basis` and return a matrix. That is enough to write a method of your own. A complete Hartree-Fock program:

```python title="my_hartree_fock.py"
import numpy as np

from pyfock import Basis, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

S = Integrals.overlap_mat_symm(basis)
H = Integrals.kin_mat_symm(basis) + Integrals.nuc_mat_symm(basis, mol)
eri = Integrals.rys_4c2e_symm(basis)               # (ij|kl), all of them

# orthonormal functions: X^T S X = 1
s, U = np.linalg.eigh(S)
X = U / np.sqrt(s)

# repulsion of the nuclei
R, Z = mol.coordsBohrs, mol.Zcharges
E_nuc = sum(Z[a] * Z[b] / np.linalg.norm(R[a] - R[b]) for a in range(mol.natoms) for b in range(a))

n = mol.nelectrons // 2
D = np.zeros_like(S)
energy = 0.0
for iteration in range(1, 101):
    J = np.einsum('ijkl,kl->ij', eri, D)
    K = np.einsum('ikjl,kl->ij', eri, D)
    F = H + J - 0.5 * K
    previous, energy = energy, 0.5 * np.sum(D * (H + F)) + E_nuc
    if abs(energy - previous) < 1e-9:
        break
    _, C = np.linalg.eigh(X.T @ F @ X)
    C = X @ C[:, :n]
    D = 2 * C @ C.T

print('Iterations:', iteration)
print('Energy (Ha):', energy)
```

```output
Iterations: 27
Energy (Ha): -75.96178906772653
```

[`DFT` with `xc='HF'`](hartree-fock.md) needs fewer iterations, because it extrapolates with DIIS and starts from a better density.

## One-electron integrals

| Function | Matrix |
|---|---|
| `Integrals.overlap_mat_symm(basis)` | overlap |
| `Integrals.kin_mat_symm(basis)` | kinetic energy |
| `Integrals.nuc_mat_symm(basis, mol)` | attraction to the nuclei of `mol` |
| `Integrals.dipole_moment_mat_symm(basis)` | dipole operator, three matrices for x, y, z |
| `Integrals.ecp_mat_symm(basis)` | effective core potential |
| `Integrals.cross_overlap_mat_symm(basis_a, basis_b)` | overlap between two basis sets |

## Two-electron integrals

| Function | Array |
|---|---|
| `Integrals.rys_4c2e_symm(basis)` | (ij\|kl), four basis functions |
| `Integrals.rys_3c2e_symm(basis, auxbasis)` | (ij\|P), for density fitting |
| `Integrals.rys_3c2e_tri(basis, auxbasis)` | the same for i ≥ j only, half the memory |
| `Integrals.rys_2c2e_symm(auxbasis)` | (P\|Q), the Coulomb metric |

The four-center array has N⁴ numbers: 100 basis functions need 0.8 GB. `rys_` stands for Rys quadrature. The same integrals from the Obara-Saika recurrences (`os_`) and from explicit formulas (`conv_`) are useful for checks and for teaching.

## A part of a matrix

```python
block = Integrals.kin_mat_symm(basis, slice=[2, 5, 3, 7])      # rows 2 to 4, columns 3 to 6
```

## Spherical functions

The integrals are over Cartesian functions. `basis.cart2sph_basis()` returns the matrix that transforms them:

```python
C = basis.cart2sph_basis()
S_spherical = C @ S @ C.T
```

## On a GPU

Functions that end in `_cupy` do the same on a GPU and return CuPy arrays: `Integrals.overlap_mat_symm_cupy(basis)`. The [API reference](../../api/Integrals-on-a-GPU.html) lists them.

## Derivatives

First derivatives with respect to the positions of the atoms are on [their own page](../../api/Derivatives-of-integrals.html).
