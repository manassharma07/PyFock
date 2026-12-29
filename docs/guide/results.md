---
title: Reading the results
short: Results
summary: What PyFock prints, and where the energies, orbitals and matrices are after the SCF.
runs: CPU, GPU
examples: ex01 ex13
keywords: output energies orbitals homo lumo gap density matrix convergence save load units hartree
---

## After the SCF

`scf()` returns the energy and the density matrix. The other results are attributes of the same object:

```python title="results.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

homo = mol.nelectrons // 2 - 1
gap = dft.mo_energies[homo + 1] - dft.mo_energies[homo]

print('Converged:', dft.converged, 'in', dft.niter, 'iterations')
print('Kinetic energy (Ha):', dft.Kinetic_energy)
print('HOMO-LUMO gap (eV):', gap * 27.2114)
print('Density matrix:', dmat.shape)
```

```output
Converged: True in 8 iterations
Kinetic energy (Ha): 75.43641140548356
HOMO-LUMO gap (eV): 6.958664372171484
Density matrix: (25, 25)
```

| Attribute | Content |
|---|---|
| `converged`, `niter`, `scf_energies` | whether the SCF converged, the number of iterations, the energy of each |
| `Total_energy` | the energy that `scf()` returns, with the dispersion correction if there is one |
| `Kinetic_energy`, `Nuc_energy`, `J_energy`, `XC_energy`, `Nuclear_rep_energy` | its parts: kinetic, electron-nuclear, Coulomb, exchange-correlation, nuclear repulsion |
| `Exx_energy`, `NLC_energy`, `ECP_energy`, `Edisp` | exact exchange, nonlocal correlation, core potentials, D3, for the methods that have them |
| `mo_energies`, `mo_occupations` | orbital energies in ascending order, and their occupations (2 or 0) |
| `mo_coefficients` | one orbital per column |

Energies are in Hartree (1 Ha = 27.2114 eV = 627.5095 kcal/mol). Matrices have one row per basis function, in the order of `basis`. Open-shell calculations return three values and have separate orbitals for both spins, see [Radicals and open shells](open-shells.md).

> [!IMPORTANT]
> **Check that the SCF converged.** When the iterations run out, `scf()` prints a message and still returns the last energy. In a script that runs many calculations, test `dft.converged`.

## The printed output

PyFock prints the settings, a table of energies for every iteration, and how long each part took:

```output
------Iteration 8--------

Energies (in Hartrees)

Electron-Nuclear Energy         -198.3848305571460
Nuclear repulsion Energy           9.1306668752190
Kinetic Energy                    75.4364114054836
Coulomb Energy                    46.7920670700269
Exchange-Correlation Energy       -9.2484092792781
--------------------------------------------------
Total Energy                     -76.2740944856945
--------------------------------------------------

Energy difference :  2.106190777340089e-10

SCF Converged after 8 iterations!
```

Two lines are worth a look in every calculation:

- **`Number of electrons`** is the density integrated on the grid. It should agree with the number of electrons of the molecule to about four digits. If not, use a finer [grid](accuracy.md#the-integration-grid).
- **`HOMO-LUMO gap`** close to zero is a warning: the SCF may have found the wrong state, or the molecule wants to be an [open shell](open-shells.md).

To keep the output, redirect it: `python water.py > water.out`. On Windows, set the environment variable `PYTHONUTF8=1` first, because the output contains Unicode characters.

## Saving a density and starting from it

The density matrix is a NumPy array. A later calculation of the same molecule in the same basis can start from it:

```python
import numpy as np

np.save('water_dmat.npy', dmat)

dft = DFT(mol, basis, xc='R2SCAN', ncores=4)
dft.dmat = np.load('water_dmat.npy')
energy, dmat = dft.scf()
```
