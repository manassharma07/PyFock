---
title: Basis sets
summary: 245 basis sets come with PyFock. Search them by name or element, combine them per element, or bring your own.
examples: ex03 ex06 ex31
context: Basis
keywords: basis set library def2 cc-pvdz pople 6-31g sto-3g turbomole auxiliary spherical cartesian custom per element diffuse
---

```python title="basis_sets.py"
from pyfock import Basis, Mol

mol = Mol(coordfile='h2o.xyz')

# the same basis set on every atom
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
print(basis.bfs_nao, 'basis functions')

# one per element: the keys are element symbols in lower case
mixed = Basis(mol, {'o': Basis.load(atom='O', basis_name='def2-TZVP'),
                    'h': Basis.load(atom='H', basis_name='def2-SVP')})
print(mixed.bfs_nao, 'basis functions')
```

```output
48 basis functions
46 basis functions
```

`Basis.load(mol=mol, ...)` works in a dictionary per element, too: each element takes only its own functions, and its effective core potential, from the text under its symbol.

## Which one to take

| Basis set | Use |
|---|---|
| `def2-SVP` | a first look, geometries of large molecules |
| `def2-TZVP` | the usual choice for energies and geometries with DFT |
| `def2-QZVP` | close to the basis-set limit of DFT |
| `def2-TZVPD`, `def2-TZVPPD` | with diffuse functions: anions, polarizabilities |
| `cc-pVDZ`, `cc-pVTZ`, ... | wavefunction methods on top of PyFock |

The def2 series covers hydrogen to radon, with [effective core potentials](heavy-elements.md) from rubidium on.

## Spherical or Cartesian functions

A d shell has five spherical functions or six Cartesian ones, an f shell seven or ten. PyFock uses **Cartesian** functions by default. The common basis sets are made for spherical functions, which most programs use, so switch to them when you compare energies:

```python
dft.sao = True
```

For water with PBE and def2-SVP this changes the energy from −76.274094 to −76.272385 Hartree. Energy differences hardly change, as long as all calculations use the same setting.

## Auxiliary basis sets

[Density fitting](dft.md#density-fitting) needs a second basis set for the electron density. PyFock chooses it: `def2-universal-jfit` for LDA, GGA and meta-GGA functionals, `def2-universal-jkfit` for Hartree-Fock and hybrids. To use another one:

```python
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jkfit')})
dft = DFT(mol, basis, auxbasis, xc='PBE')
```

## Your own basis set

PyFock reads the TURBOMOLE format, which the [Basis Set Exchange](https://www.basissetexchange.org) offers for all its basis sets. Read a file with `Basis.loadfromfile`, or pass the text itself:

```python
basis = Basis(mol, {'all': Basis.loadfromfile(mol=mol, basis_name='my_basis.txt')})
```

## The library

Names are not sensitive to upper and lower case. Type part of a name, or an element.

{{ basis-sets }}
