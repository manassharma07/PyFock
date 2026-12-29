---
title: DFT
summary: Kohn-Sham DFT with density fitting, the standard calculation of PyFock.
runs: CPU, [GPU](gpu.md)
examples: ex01 ex04 ex12
notes: df-algo12-multipoles, xc-algo3
keywords: density functional theory kohn-sham scf single point energy density fitting ri-j rij pbe
---

```python title="dft.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.sao = True
energy, dmat = dft.scf()

print('Energy (Ha):', energy)
```

```output
Energy (Ha): -76.37678993663572
```

## Settings you may want to change

Set them on the `dft` object before calling `scf()`.

| Setting | Default | Meaning |
|---|---|---|
| `xc` | LDA | the [functional](functionals.md) |
| `sao` | `False` | `True`: spherical basis functions, as def2 and most other basis sets are meant to be used |
| `ncores` | 1 | processor cores |
| `conv_crit` | 1e-7 | the SCF stops when the energy changes by less than this, in Hartree |
| `max_itr` | 50 | the largest number of SCF iterations |
| `gridsLevel` | 3 | quality of the [integration grid](accuracy.md#the-integration-grid), 0 to 9 |
| `dispersion` | none | a [D3 correction](dispersion.md), for example `'pbe'` |
| `use_gpu` | `False` | run on a [GPU](gpu.md) |
| `level_shift`, `damping` | 0 | help for an [SCF that does not converge](scf-convergence.md) |

There are many more, for example for the memory. See [Speed and memory](speed-and-memory.md) and the [API reference](../../api/DFT.html).

## Density fitting

The Coulomb energy of the electrons needs integrals over four basis functions, and there are very many of them. Density fitting (also called RI-J) expands the electron density in an auxiliary basis set, so that integrals over three functions are enough. This is much faster, needs less memory and changes the energy by about 10⁻⁵ Hartree per atom, almost the same amount in every geometry.

PyFock fits the density by default and chooses the [auxiliary basis set](basis-sets.md#auxiliary-basis-sets) itself. Integrals between distant parts of the molecule are replaced by multipoles, which makes long molecules cheaper still, at the same accuracy.

To calculate the Coulomb term without this approximation, see [Without density fitting](without-density-fitting.md).

## After the calculation

- [Read the energies and orbitals](results.md)
- [Forces](forces.md) and [geometry optimization](geometry-optimization.md)
- [Dipole moment and charges](charges-and-dipoles.md)
- [Cube files](cube-files.md) of the density and the orbitals
