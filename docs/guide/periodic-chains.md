---
title: Periodic chains as rings
short: Periodic chains
summary: Bend a one-dimensional crystal into a ring and approach the periodic limit with molecular calculations.
runs: CPU, GPU
examples: ex33
context: PBC_ring
keywords: periodic boundary conditions pbc ring torus polymer chain crystal 1d nanotube unit cell solid
---

PyFock calculates molecules. A chain that repeats along one direction can be approximated by a ring of N unit cells: the larger the ring, the smaller its curvature, and the energy per cell approaches that of the infinite chain.

```python title="ring.py"
from pyfock import Basis, DFT, Mol, PBC_ring

cell = Mol(coordfile='LiH.xyz')
N = 10
ring = PBC_ring.ring(cell, N=N, periodicity=3.2, periodic_dir='x', output_xyz=True, xyz_filename='LiH_ring')

basis = Basis(ring, {'all': Basis.load(mol=ring, basis_name='sto-3g')})
dft = DFT(ring, basis, xc='LDA', ncores=4)
energy, dmat = dft.scf()

print('Energy per cell (Ha):', energy / N)
```

```output
Energy per cell (Ha): -7.856485699431556
```

`periodicity` is the length of the unit cell in Angstrom, along `periodic_dir`. The ring is written to an xyz file; look at it before you spend time on a calculation.

Repeat with 10, 20 and 40 cells until the energy per cell no longer changes. For chains that are thick compared with the radius, small rings compress the inner side. [`PBC_ring`](../../api/PBC_ring.html) has functions that keep the bond lengths, and [`PBC_torus`](../../api/PBC_torus.html) does the same for two directions.
