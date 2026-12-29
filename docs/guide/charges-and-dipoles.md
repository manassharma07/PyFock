---
title: Dipole moment, charges and orbital energies
short: Dipole, charges, gap
summary: Properties that follow from the density matrix and the orbitals.
runs: CPU, GPU
examples: ex13
keywords: dipole moment debye mulliken charges population homo lumo gap ionization potential electron affinity orbital energies properties
---

## Dipole moment

```python title="dipole.py"
import numpy as np

from pyfock import Basis, DFT, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

dipole = mol.get_dipole_moment(Integrals.dipole_moment_mat_symm(basis), dmat)

print('Dipole moment (a.u.):', dipole)
print('Magnitude (Debye): %.4f' % (np.linalg.norm(dipole) * 2.541746))
```

```output
Dipole moment (a.u.): [-0.3732788  -0.03528801  0.66515561]
Magnitude (Debye): 1.9408
```

The dipole moment of an ion depends on the origin of the coordinates. That of a neutral molecule does not.

If the SCF used spherical functions (`dft.sao = True`), `dmat` is in the Cartesian functions all the same, so the code does not change.

## HOMO, LUMO and gap

```python
homo = mol.nelectrons // 2 - 1

print('HOMO (eV):', dft.mo_energies[homo] * 27.2114)
print('LUMO (eV):', dft.mo_energies[homo + 1] * 27.2114)
```

With semilocal functionals, the gap between these energies is much smaller than the optical gap. Hybrid and range-separated functionals are closer. For ionization energies, take the difference of two total energies instead:

```python
cation = Mol(coordfile='h2o.xyz', charge=1)
```

## Atomic charges

An [open-shell calculation](open-shells.md) prints Mulliken charges and spin populations and stores them in `atomic_charges` and `atomic_spin_populations`. For a closed shell, three lines give the same:

```python title="mulliken.py"
import numpy as np

from pyfock import Basis, DFT, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

S = Integrals.overlap_mat_symm(basis)
populations = np.bincount(basis.bfs_atoms, weights=np.einsum('ij,ji->i', dmat, S))
charges = mol.Zcharges - populations
print('Mulliken charges:', charges)
```

```output
Mulliken charges: [-0.28052797  0.14124753  0.13928044]
```

Mulliken charges depend strongly on the basis set. Compare them only between calculations with the same one.
