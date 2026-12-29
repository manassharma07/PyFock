---
title: Excited states
summary: Singlet excitations in the Tamm-Dancoff approximation, as a short script on top of a Hartree-Fock calculation.
runs: CPU
examples: ex39 ex40 ex41
keywords: excited states excitation energies tda tddft cis absorption spectrum oscillator strength uv vis vqe quantum computing
---

PyFock has no excited-state module yet. The orbitals and integrals are at hand, though, so that the simplest method takes thirty lines:

```python title="tda.py"
import numpy as np

from pyfock import Basis, DFT, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
hf = DFT(mol, basis, xc='HF', ncores=4)
hf.isDF = False
hf.scf()

n = mol.nelectrons // 2
occ, vir = hf.mo_coefficients[:, :n], hf.mo_coefficients[:, n:]
gaps = hf.mo_energies[None, n:] - hf.mo_energies[:n, None]
size = gaps.size

# integrals over orbitals: i, j occupied and a, b empty
eri = Integrals.rys_4c2e_symm(basis)
iajb = np.einsum('uvls,ui,va,lj,sb->iajb', eri, occ, vir, occ, vir, optimize=True)
ijab = np.einsum('uvls,ui,vj,la,sb->ijab', eri, occ, occ, vir, vir, optimize=True)

A = (2 * iajb - ijab.transpose(0, 2, 1, 3)).reshape(size, size) + np.diag(gaps.ravel())
energies, X = np.linalg.eigh(A)

# oscillator strengths from the transition dipole moments
dipole = np.einsum('xuv,ui,va->xia', Integrals.dipole_moment_mat_symm(basis), occ, vir).reshape(3, size)
strengths = 4 / 3 * energies * np.sum((dipole @ X) ** 2, axis=0)

for energy, strength in zip(energies[:5] * 27.2114, strengths):
    print('%8.4f eV   f = %.4f' % (energy, strength))
```

```output
  9.2242 eV   f = 0.0217
 10.9877 eV   f = 0.0000
 11.7918 eV   f = 0.1041
 13.5646 eV   f = 0.0990
 14.9341 eV   f = 0.3114
```

This is TDHF in the Tamm-Dancoff approximation, also known as CIS. It is good enough to assign states, but its energies are usually about 1 eV too high. The matrix has (occupied × empty)² elements, which limits the script to small molecules.

## Quantum computing

[ex40](../../examples/ex40_VQE_PennyLane.py) passes the integrals over Hartree-Fock orbitals to PennyLane and finds the ground state of H2 with a variational quantum eigensolver. [ex41](../../examples/ex41_VQE_dissociation_curves.py) calculates dissociation curves with it.
