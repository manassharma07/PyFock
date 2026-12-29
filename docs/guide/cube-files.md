---
title: Orbitals and densities as cube files
short: Cube files
summary: Write the density, the spin density or an orbital to a file and look at it in a viewer.
runs: CPU, [GPU](gpu.md)
examples: ex14 ex47
notes: cube-files
keywords: cube file orbital homo lumo density visualization plot vmd avogadro vesta spin density isosurface image picture
---

```python title="cube.py"
from pyfock import Basis, DFT, Mol, Utils

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

Utils.write_density_cube(mol, basis, dmat, 'density.cube', nx=80, ny=80, nz=80, ncores=4)

homo = mol.nelectrons // 2 - 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo], 'homo.cube', nx=80, ny=80, nz=80, ncores=4)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo + 1], 'lumo.cube', nx=80, ny=80, nz=80, ncores=4)
```

VMD, Avogadro, VESTA, Jmol and py3Dmol open cube files. Good values for the surface are 0.05 for orbitals and 0.02 for the density.

`nx`, `ny` and `nz` are the numbers of points along the axes. The box has 5 Bohr of space around the molecule. Both functions print the integral of what they wrote:

```output
Cube file density.cube: 80 x 80 x 80 points, integral of the density 10.15382353
Cube file homo.cube: 80 x 80 x 80 points, norm of the orbital 0.99999944
Cube file lumo.cube: 80 x 80 x 80 points, norm of the orbital 0.99948172
```

The density should give the number of electrons and an orbital 1. The regular points resolve the sharp density at the nuclei badly, so a deviation of a few percent in the density is normal and cannot be seen in a picture. An orbital that is far from 1 needs more points.

With `use_gpu=True` the values are calculated on the GPU, no matter where the SCF ran.

## Spin density

```python title="spin_density.py"
from pyfock import Basis, DFT, Mol, Utils

mol = Mol(atoms=[['C', 0.0, 0.0, 0.0], ['H', 1.079, 0.0, 0.0],
                 ['H', -0.5395, 0.9344, 0.0], ['H', -0.5395, -0.9344, 0.0]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat_alpha, dmat_beta = dft.scf()

Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, 'spin_density.cube', nx=80, ny=80, nz=80,
                         ncores=4, quantity='spin density')
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients_alpha[:, dft.nalpha - 1], 'somo.cube',
                         nx=80, ny=80, nz=80, ncores=4)
```

## In a notebook

```python
import py3Dmol

view = py3Dmol.view()
view.addModel(open('homo.cube').read(), 'cube')
view.setStyle({'stick': {}, 'sphere': {'scale': 0.25}})
view.addVolumetricData(open('homo.cube').read(), 'cube', {'isoval': 0.05, 'color': '#1f5fbd', 'opacity': 0.8})
view.addVolumetricData(open('homo.cube').read(), 'cube', {'isoval': -0.05, 'color': '#ffb700', 'opacity': 0.8})
view.zoomTo()
view.show()
```

## Values at other points

For the density at points of your own choice, see [Grids and potentials](grids-and-potentials.md).
