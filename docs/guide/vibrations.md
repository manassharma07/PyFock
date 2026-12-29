---
title: Vibrational frequencies
short: Vibrations
summary: Harmonic frequencies and the zero-point energy, from finite differences of the forces.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[ase]"`
context: PyFockCalculator
keywords: vibrational frequencies normal modes hessian ir raman zero point energy zpe thermochemistry imaginary free energy enthalpy entropy
---

ASE displaces every atom in every direction and builds the matrix of second derivatives from the forces. That makes six calculations per atom.

```python title="vibrations.py"
from ase.io import read
from ase.optimize import BFGS
from ase.vibrations import Vibrations

from pyfock import PyFockCalculator

water = read('h2o.xyz')
water.calc = PyFockCalculator(functional='PBE', basis='def2-SVP', ncores=4,
                              conv_crit=1e-9, grid_response=True,
                              run_in_process=True, directory='water_vib')

BFGS(water).run(fmax=0.005)       # frequencies need a well-relaxed structure

vib = Vibrations(water, name='water_vib/displacements')
vib.run()
vib.summary()
```

```output
---------------------
  #    meV     cm^-1
---------------------
  0    3.8i     30.3i
  1    0.1i      0.5i
  2    0.0i      0.0i
  3    0.2       1.5
  4    3.1      25.3
  5    4.5      36.2
  6  199.4    1608.2
  7  456.8    3684.0
  8  468.9    3782.2
---------------------
Zero-point energy: 0.566 eV
```

The last three are the vibrations of water: the bending mode and the two stretching modes. The first six are the translations and rotations of the whole molecule and should be close to zero. (A linear molecule has five of them.)

## Good frequencies need good forces

- `fmax=0.005` or less. Away from the minimum, the frequencies mean nothing.
- `conv_crit=1e-9` and `grid_response=True`, see [Forces](forces.md#accuracy).
- `gridsLevel=4` or 5 for meta-GGA functionals and for low frequencies.

`Vibrations` keeps finished displacements in the folder `name` and continues from there if it is interrupted. Delete the folder, or call `vib.clean()`, before you change a setting.

## Imaginary frequencies

They are printed with an `i`. A minimum has none, apart from the small ones of translation and rotation. A transition state has exactly one. If a minimum shows a large one, move the atoms along the mode and optimize again: `vib.write_mode(n)` writes it as a trajectory to look at.

## Zero-point and free energies

```python
from ase.thermochemistry import IdealGasThermo
from ase.vibrations import Vibrations

print(vib.get_zero_point_energy())

thermo = IdealGasThermo(vib_energies=vib.get_energies()[-3:], geometry='nonlinear',
                        potentialenergy=water.get_potential_energy(), atoms=water,
                        symmetrynumber=2, spin=0)
print(thermo.get_gibbs_energy(temperature=298.15, pressure=101325))
```

PyFock has no analytical second derivatives and no infrared intensities yet.
