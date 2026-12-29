---
title: Reaction paths and barriers
short: Reaction paths
summary: The nudged elastic band method finds the path between two structures and its highest point.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[ase]"`
examples: ex19
context: PyFockCalculator
keywords: neb nudged elastic band transition state barrier activation energy reaction path climbing image ts ase saddle point
---

The nudged elastic band (NEB) method puts a chain of structures, the images, between two minima and relaxes all of them together. With the climbing image, the highest one moves to the transition state. The rotation about the C–C bond of ethane:

```python title="neb.py"
from ase.io import read, write
from ase.mep.neb import NEB
from ase.optimize import BFGS

from pyfock import PyFockCalculator

options = dict(functional='PBE', basis='def2-SVP', sao=True, ncores=4)

# 1. Relax both ends
reactant = read('ethane_staggered_reactant.xyz')
product = read('ethane_staggered_product.xyz')
reactant.calc = PyFockCalculator(**options, directory='neb/reactant')
product.calc = PyFockCalculator(**options, directory='neb/product')
BFGS(reactant).run(fmax=0.05)
BFGS(product).run(fmax=0.05)

# 2. Put images between them
images = [reactant] + [reactant.copy() for _ in range(7)] + [product]
band = NEB(images, climb=True, k=0.5)
band.interpolate(method='idpp')
for i, image in enumerate(images[1:-1], start=1):
    image.calc = PyFockCalculator(**options, directory=f'neb/image_{i}')

# 3. Relax the band
BFGS(band, trajectory='neb/band.traj').run(fmax=0.05)

energies = [image.get_potential_energy() for image in images]
print('Barrier: %.3f eV' % (max(energies) - energies[0]))
write('neb/path.xyz', images)
```

The two xyz files are in the [examples](../../examples/ex19_ASE_NEB_ethane_rotation.py). The experimental barrier is 0.13 eV (3.0 kcal/mol).

## Making it work

- **The atoms of both ends must have the same order.** This is the most common mistake: with a different order the path passes through nonsense.
- **Give every image its own `directory`.** The calculator keeps the density of the last step there.
- **Relax the ends first**, with the same settings as the band.
- **Start with a loose `fmax`** such as 0.1 without `climb=True`, then continue with the climbing image.
- **Expect many calculations:** the number of images times the number of steps. Try the path with def2-SVP and a semilocal functional first. A [GPU](gpu.md) helps.

## Is it a transition state?

A transition state has exactly one imaginary frequency. Take the highest image and calculate its [vibrations](vibrations.md):

```python
highest = images[energies.index(max(energies))]
```

For better energies, repeat single points with a hybrid functional and a larger basis set at the geometries of the path.
