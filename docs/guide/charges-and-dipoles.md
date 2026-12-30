---
title: Dipole moment, charges and orbital energies
short: Dipole, charges, gap
summary: Properties that follow from the density matrix and the orbitals.
runs: CPU, GPU
examples: ex13 ex48
notes: charges-and-localization
keywords: dipole moment debye mulliken lowdin löwdin bader qtaim atoms in molecules partial charges population spin homo lumo gap ionization potential electron affinity orbital energies properties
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

Three ways to divide the electrons between the atoms are available. Each function prints a table and returns the charges as an array:

```python title="charges.py"
from pyfock import Basis, Charges, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

mulliken = Charges.mulliken(mol, basis, dmat)
lowdin = Charges.lowdin(mol, basis, dmat, ncores=4)
bader = Charges.bader(mol, basis, dmat, ncores=4)
```

```output
------------------------------------------------------
Mulliken population analysis
------------------------------------------------------

Atom                  Charge
    1 o            -0.280528
    2 h             0.141248
    3 h             0.139280
Sum                 0.000000
------------------------------------------------------

------------------------------------------------------
Löwdin population analysis
------------------------------------------------------

Atom                  Charge
    1 o            -0.227937
    2 h             0.115302
    3 h             0.112635
Sum                 0.000000
------------------------------------------------------

------------------------------------------------------
Bader population analysis
------------------------------------------------------

Atom                  Charge
    1 o            -1.176108
    2 h             0.586728
    3 h             0.589380
Sum                 0.000000
------------------------------------------------------
Grid points: 90058, paths of steepest ascent: 45843, time: 0.13 seconds
```

| Function | Divides | Good to know |
|---|---|---|
| `Charges.mulliken` | the overlap of two basis functions equally between their atoms | depends strongly on the basis set |
| `Charges.lowdin` | the electrons among orthogonalized basis functions | depends strongly on the basis set, and fails with large ones |
| `Charges.bader` | the space, at the surfaces where the density between two atoms is lowest | depends little on the basis set; the charges are larger, and take seconds instead of milliseconds |

The charge of the oxygen atom in this molecule with PBE and spherical functions shows how much this matters:

| | def2-SVP | def2-TZVP | def2-QZVP |
|---|---:|---:|---:|
| Mulliken | −0.28 | −0.62 | −0.36 |
| Löwdin | −0.14 | −0.31 | +0.71 |
| Bader | −1.17 | −1.10 | −1.12 |

Compare charges only between calculations with the same method, and for Mulliken and Löwdin with the same, not too large basis set.

### Which charges to use

| You want | Use |
|---|---|
| a quick trend among similar molecules, with one small basis set | `Charges.mulliken` |
| charges with different or large basis sets, or the ionic character of a bond | `Charges.bader` |
| to compare with published Löwdin charges | `Charges.lowdin`, with the same basis set |

Do not use any of them as point charges, for example in a force field. The dipole moment of this water molecule is 2.03 Debye with def2-TZVP. Point charges at the atoms give 1.76 Debye with Mulliken, 0.87 with Löwdin and 3.11 with Bader. Bader charges are not wrong for that reason: the density inside the region of an atom is not centred on the nucleus, and a charge alone cannot express this. Calculate the [dipole moment](#dipole-moment) from the density.

### Radicals

Pass the densities of both spins to get the spin populations as well:

```python
energy, dmat_alpha, dmat_beta = dft.scf()
charges, spin_populations = Charges.bader(mol, basis, (dmat_alpha, dmat_beta), ncores=4)
```

An [open-shell calculation](open-shells.md) also prints the Mulliken analysis at its end and stores it in `atomic_charges` and `atomic_spin_populations`.

### Bader charges in detail

- `gridsLevel` is the level of the integration grid, 5 by default. Its error is a few thousandths of an electron. It does not fall smoothly with the level, so do not read more than two decimals.
- Some densities have a maximum between the atoms, as in Li₂. Its electrons belong to no atom. The function prints where it is and how many electrons it holds.
- With an [effective core potential](heavy-elements.md) the density of the valence electrons is divided.
- A hydrogen atom very close to a strongly electronegative atom can lose its own maximum of the density. It then gets no electrons, and its charge is exactly +1. In HF this happens at a distance of 0.70 Å, but not at the equilibrium distance of 0.92 Å.
- Ghost atoms get no electrons.
