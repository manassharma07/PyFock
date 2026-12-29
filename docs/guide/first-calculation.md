---
title: A first calculation
summary: The energy of a water molecule with DFT, line by line. Every other calculation is a variation of this script.
runs: CPU, [GPU](gpu.md)
examples: ex01 ex02
keywords: tutorial getting started quickstart hello world water first steps how to
---

Save the geometry as [`h2o.xyz`](../../examples/h2o.xyz). An xyz file has the number of atoms, a comment line and one line per atom, in Angstrom:

```text title="h2o.xyz"
3
water
O   1.531750   0.005922  -0.120880
H   0.575968  -0.005249   0.024966
H   1.906249  -0.037561   0.763218
```

And this script next to it:

```python title="water.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

print('Energy (Ha):', energy)
```

Run it with `python water.py`. The last lines are

```output
SCF Converged after 8 iterations!

-------------------------------------
Total Energy =  -76.27409448569453
-------------------------------------

Energy (Ha): -76.27409448569453
```

## What the lines do

- `Mol(coordfile='h2o.xyz')` is the molecule: the elements, the positions, the charge and the spin state. [More about molecules](molecules.md)
- `Basis(mol, {'all': ...})` puts basis functions on the atoms. The key `'all'` gives every element the same basis set; `Basis.load` takes one from the library that comes with PyFock. [More about basis sets](basis-sets.md)
- `DFT(mol, basis, xc='PBE', ncores=4)` combines them with an exchange-correlation functional and says how many processor cores to use. Nothing is calculated yet, so this is the place to change settings. [More about functionals](functionals.md)
- `dft.scf()` solves the Kohn-Sham equations. It returns the total energy in Hartree and the density matrix; everything else is on the `dft` object afterwards. [More about results](results.md)

## Changing the calculation

A few settings are arguments of `DFT`; all of them are attributes that you set before `scf()`:

```python
dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.conv_crit = 1e-9       # converge the energy to 1e-9 Hartree
dft.gridsLevel = 5         # a finer integration grid
dft.sao = True             # spherical basis functions, as most other programs use
energy, dmat = dft.scf()
```

The [DFT page](dft.md) lists the settings that matter in practice, and the [API reference](../../api/DFT.html) all of them.

## Where to go from here

- Another method: [hybrid functionals](hybrid-functionals.md), [Hartree-Fock](hartree-fock.md), [open shells](open-shells.md)
- Relax the geometry: [geometry optimization](geometry-optimization.md)
- Look at orbitals: [cube files](cube-files.md)
- A larger molecule: [on a GPU](gpu.md), [speed and memory](speed-and-memory.md)
