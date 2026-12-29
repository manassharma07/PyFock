---
title: Molecules
summary: Geometry, charge, spin state and ghost atoms, all in one `Mol` object.
examples: ex02 ex30 ex45
context: Mol
keywords: geometry coordinates xyz charge multiplicity ions ghost atoms angstrom bohr structure input
---

```python title="molecules.py"
from pyfock import Mol

# from an xyz file
water = Mol(coordfile='h2o.xyz')

# from a list of [element, x, y, z] in Angstrom, here a cation
hydronium = Mol(atoms=[['O', 0.000000, 0.000000, 0.000000],
                       ['H', 0.930470, 0.000000, -0.294635],
                       ['H', -0.465235, 0.805811, -0.294635],
                       ['H', -0.465235, -0.805811, -0.294635]], charge=1)

# a triplet
oxygen = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]], multiplicity=3)

for mol in (water, hydronium, oxygen):
    print(mol.natoms, 'atoms,', mol.nelectrons, 'electrons, charge', mol.charge)
```

```output
3 atoms, 10 electrons, charge 0
4 atoms, 10 electrons, charge 1
2 atoms, 16 electrons, charge 0
```

## Charge and spin

| Argument | Meaning |
|---|---|
| `charge` | total charge, `1` for a cation, `-1` for an anion |
| `multiplicity` | 2S+1: 1 singlet, 2 doublet, 3 triplet |
| `unpaired_electrons` | the same information as a number of electrons: 0, 1, 2 |

Without a multiplicity, an even number of electrons is a closed shell and an odd number a doublet. A single atom gets its ground state. An impossible combination, such as a singlet with nine electrons, stops with an error that names the possible values. [Radicals and open shells](open-shells.md) covers the calculations themselves.

> [!TIP]
> An unexpected note about a doublet in the output usually means that the charge is missing.

## Coordinates

`mol.coords` holds the positions in Angstrom and `mol.coordsBohrs` in Bohr, as arrays with one row per atom. `mol.exportXYZ('name')` writes them to `name.xyz`.

## Ghost atoms

An atom named `Ghost-O`, `Ghost-H` and so on carries basis functions, but no nucleus and no electrons. Ghost atoms work in xyz files and in lists. Their main use is the counterpoise correction of [interaction energies](interaction-energies.md).

## Looking at a molecule

With PyOpenGL installed (`pip install PyOpenGL`), this opens a window with the molecule in 3D:

```python
from pyfock import Graphics

Graphics.visualize(mol)
```

## From other tools

The [ASE](https://ase-lib.org) calculator takes ASE `Atoms`, so every format that ASE reads is available there, see [Geometry optimization](geometry-optimization.md). For a plain `Mol`, convert them in one line:

```python
from ase.io import read

atoms = read('structure.cif')
mol = Mol(atoms=[[symbol, *position] for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions)])
```

Periodic cells are ignored: PyFock calculates molecules.
