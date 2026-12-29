---
title: Geometry optimization
summary: Relax a structure with the optimizers of ASE and the forces of PyFock.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[ase]"`
examples: ex17 ex18 ex21
notes: geometry-guess
context: PyFockCalculator
keywords: geometry optimization relax structure minimize bfgs lbfgs ase calculator optimise bond length fmax constraints pyfockcalculator
---

[ASE](https://ase-lib.org) has the optimizers, and `PyFockCalculator` connects them to PyFock:

```python title="optimize.py"
from ase.io import read, write
from ase.optimize import BFGS

from pyfock import PyFockCalculator

water = read('h2o.xyz')
water.calc = PyFockCalculator(functional='PBE', basis='def2-SVP', sao=True, ncores=4,
                              directory='water_opt')

BFGS(water).run(fmax=0.02)

write('h2o_optimized.xyz', water)
print('Energy (eV):', water.get_potential_energy())
print('O-H (Angstrom): %.4f' % water.get_distance(0, 1))
print('H-O-H (degrees): %.1f' % water.get_angle(1, 0, 2))
```

```output
      Step     Time          Energy          fmax
BFGS:    0 13:04:07    -2075.472637        0.821996
BFGS:    1 13:04:08    -2075.479067        0.280725
BFGS:    2 13:04:09    -2075.479851        0.109795
BFGS:    3 13:04:10    -2075.480171        0.077455
BFGS:    4 13:04:11    -2075.480398        0.051146
BFGS:    5 13:04:12    -2075.480431        0.003990
Energy (eV): -2075.4804312730084
O-H (Angstrom): 0.9746
H-O-H (degrees): 102.1
```

ASE works in eV and Angstrom. `fmax` is the largest force that remains on an atom, in eV/Angstrom; 0.02 to 0.05 is common.

## Options of the calculator

Every [setting of `DFT`](../../api/DFT.html) is also an option of the calculator, under the same name. `functional` may be used for `xc`. In addition:

| Option | Default | Meaning |
|---|---|---|
| `basis`, `auxbasis` | `'def2-SVP'`, automatic | names of basis sets |
| `charge`, `multiplicity` | 0, automatic | as in [`Mol`](molecules.md#charge-and-spin) |
| `directory` | `'pyfock_calc'` | folder for the files of all steps. Give every molecule its own |
| `run_in_process` | `False` | see below |
| `dispersion`, `dispersion_kwargs` | off | [D3](dispersion.md): `dispersion=True, dispersion_kwargs={'xc': 'pbe'}` |
| `grid_response` | `None` | [more accurate forces](forces.md#accuracy) |
| `density_guess` | `'previous'` | the starting density of the next step |

### One process or many

By default every step runs in a process of its own and leaves its script, geometry and full output in a folder, `water_opt/step_0001` and so on. A step that fails cannot stop the optimizer in the middle of its work, but every step starts Python again, which costs a few seconds.

With `run_in_process=True` all steps run in your script and print their output there. For small molecules this is several times faster.

### Fewer SCF iterations

The SCF of a step starts from the density of the step before. `density_guess='extrapolate'` uses the last five steps and saves about 15 % of the iterations.

## Constraints, symmetry, other optimizers

These come from ASE and need nothing from PyFock:

```python
from ase.constraints import FixAtoms, FixBondLength

water.set_constraint(FixBondLength(0, 1))
```

`BFGS` and `LBFGS` are good choices for molecules. For a transition state, see [Reaction paths](reaction-paths.md).

## After the optimization

- Check that the structure is a minimum: [vibrations](vibrations.md)
- `water.calc.get_homo_lumo_gap()` returns the gap in eV, and `water.calc.pyfock_results` a dictionary with the PyFock results of the last step
- For orbitals and densities, run a normal [DFT calculation](dft.md) at the final geometry

## If it does not work

- **The SCF fails in one step.** The calculator stops with `PyFockConvergenceError`. The output of the step is in its folder. See [SCF convergence](scf-convergence.md); `convergence_check='warning'` continues in spite of it.
- **The energy goes up and down near the end.** The forces are not accurate enough for a small `fmax`. Use `conv_crit=1e-8` and `gridsLevel=4`, or a larger `fmax`.
- **The spin state changes on the way.** Give the `multiplicity`.
