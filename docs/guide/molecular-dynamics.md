---
title: Molecular dynamics
summary: Born-Oppenheimer dynamics with ASE and PyFock forces.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[ase]"`
context: PyFockCalculator
keywords: molecular dynamics md aimd born-oppenheimer verlet langevin nvt nve thermostat trajectory temperature
---

```python title="dynamics.py"
import numpy as np
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from pyfock import PyFockCalculator

water = read('h2o.xyz')
water.calc = PyFockCalculator(functional='PBE', basis='def2-SVP', ncores=4,
                              run_in_process=True, directory='water_md')

MaxwellBoltzmannDistribution(water, temperature_K=300, rng=np.random.default_rng(1))
Stationary(water)

md = VelocityVerlet(water, timestep=0.5 * units.fs, trajectory='water_md.traj')


def status():
    print('%5.1f fs   total energy %.4f eV   %4.0f K'
          % (md.get_time() / units.fs, water.get_total_energy(), water.get_temperature()))


md.attach(status, interval=2)
md.run(20)
```

The lines with the energy are

```output
  0.0 fs   total energy -2075.4625 eV    146 K
  1.0 fs   total energy -2075.4622 eV    135 K
  2.0 fs   total energy -2075.4617 eV     85 K
  3.0 fs   total energy -2075.4616 eV     71 K
  4.0 fs   total energy -2075.4620 eV    110 K
  5.0 fs   total energy -2075.4625 eV    139 K
  6.0 fs   total energy -2075.4621 eV    101 K
  7.0 fs   total energy -2075.4614 eV     51 K
  8.0 fs   total energy -2075.4619 eV     78 K
  9.0 fs   total energy -2075.4624 eV    128 K
 10.0 fs   total energy -2075.4622 eV    120 K
```

The total energy tells whether the dynamics is sound. It may oscillate a little with the vibrations, here by 0.001 eV, but it must not drift. The temperature of a single molecule fluctuates strongly.

## Settings

- **Time step.** 0.5 fs with hydrogen atoms, 1 fs without.
- **`run_in_process=True`** saves the start of Python at every step. The output of the SCF then appears between the lines of your script.
- **`density_guess='extrapolate'`** starts each SCF from the last five densities, which saves iterations.
- If the total energy drifts, use `conv_crit=1e-9` and `grid_response=True`.

For a constant temperature, replace the integrator:

```python
from ase.md.langevin import Langevin

md = Langevin(water, timestep=0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs)
```

Look at the trajectory with `ase gui water_md.traj`.

A picosecond takes 2000 calculations. For long runs, large systems or many structures, calculate a sample with DFT and train a machine-learned potential on it, or see how far [subsystem DFT](subsystem-dft.md) goes for a molecular liquid.
