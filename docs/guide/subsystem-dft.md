---
title: Subsystem DFT for clusters
short: Subsystem DFT
summary: Every molecule of a cluster gets its own orbitals in the density of all the others. The cost grows linearly with the number of molecules.
runs: CPU, [GPU](gpu.md)
examples: ex24 ex25 ex26 ex28
notes: fde-sdft
context: sDFT
keywords: sdft subsystem dft water cluster large system linear scaling kinetic energy functional kedf lc94 harris molecular liquid embedding fragment
---

```python title="subsystem.py"
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

sdft = sDFT(mol, basis, xc='PBE', ncores=4)
energy, dmats = sdft.scf()

print('Subsystems:', sdft.nsub)
print('Energy (Ha):', energy)
```

```output
Subsystems: 20
Energy (Ha): -1525.6180573267272
```

This takes 3 seconds on a laptop, and 100 water molecules take 22 seconds.

## The idea

A Kohn-Sham calculation solves for the orbitals of the whole cluster. Subsystem DFT solves for those of every molecule separately, in the electrostatic field and the density of its neighbours, and repeats this until all densities fit together. What is missing is the kinetic energy that arises where the densities overlap. A kinetic-energy functional (`kedf`) approximates it.

This works for molecules that touch: hydrogen bonds, van der Waals complexes, solvent shells. It does not work across a covalent bond.

## Closer to Kohn-Sham DFT: the Harris step

One evaluation of the Kohn-Sham energy with the final density removes most of the error:

```python
sdft.harris_step = True
energy, dmats = sdft.scf()

print(sdft.Harris_energy)
```

Differences to a Kohn-Sham calculation of the whole cluster, PBE/def2-TZVP, in millihartree:

| System | Subsystem DFT | with the Harris step |
|---|---:|---:|
| (H2O)5 | 6.59 | −0.09 |
| (H2O)20 | 13.22 | −0.25 |
| (H2O)47 | 34.76 | −0.22 |
| (H2O)100 | 95.34 | −0.67 |

The step needs the matrices of the whole system once, so its memory grows with the square of the size. It gives an energy, but no forces.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `subsystems` | the molecules | lists of atom indices, `[[0, 1, 2], [3, 4, 5]]`. By default PyFock looks for bonded atoms |
| `charges` | all 0 | charge of each subsystem |
| `kedf` | `'LC94'` | kinetic-energy functional. LC94 (also called PW91k) is the best of those we tested for water |
| `basis_expansion` | `'monomolecular'` | `'supermolecular'` gives each molecule the basis functions of all atoms: small clusters only |
| `xc` | `'PBE'` | LDA, GGA, meta-GGA, or a global hybrid such as `PBE0`, whose exact exchange is then that within each molecule |
| `use_gpu` | `False` | run on a GPU; the calculation stops if there is none |

Use def2-TZVP or larger for energies. With def2-SVP, Kohn-Sham DFT itself has a large [superposition error](interaction-energies.md) that subsystem DFT does not have, so that the two differ more.

## Thousands of atoms

Above about 120 water molecules, PyFock switches to an iterative density fit whose memory grows linearly. One more setting makes the grid linear, too:

```python
sdft.sao = True
sdft.grids_options = {'partition_radius': 18.0}
sdft.max_memory_ints3c2e = 8       # GB
```

1000 water molecules then take about 7 minutes and 12 GB with 16 threads on a workstation.

## Limits

- Closed-shell subsystems only.
- No range-separated hybrids and no nonlocal correlation (VV10).
- No effective core potentials with the supermolecular expansion.
- No forces.

If you care about one molecule in particular, [frozen-density embedding](frozen-density-embedding.md) is the better choice.
