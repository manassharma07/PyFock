---
title: Interaction energies
summary: The binding energy of two molecules, with the counterpoise correction for the basis-set superposition error.
runs: CPU, [GPU](gpu.md)
examples: ex30 ex28 ex31
keywords: binding energy interaction dimer bsse counterpoise boys bernardi ghost atoms hydrogen bond noncovalent complexation
---

The interaction energy is the energy of the complex minus the energies of its parts. In the complex, each molecule also uses the basis functions of its partner, which lowers its energy a little: the basis-set superposition error (BSSE). The counterpoise correction calculates the parts in the basis of the whole complex, with ghost atoms in the place of the partner.

```python title="counterpoise.py"
from pyfock import Basis, DFT, Mol

water1 = [['O', -1.551007, -0.114520, 0.000000],
          ['H', -1.934259, 0.762503, 0.000000],
          ['H', -0.599677, 0.040712, 0.000000]]
water2 = [['O', 1.350625, 0.111469, 0.000000],
          ['H', 1.680398, -0.373741, -0.758561],
          ['H', 1.680398, -0.373741, 0.758561]]


def ghosts(atoms):
    return [['Ghost-' + symbol, x, y, z] for symbol, x, y, z in atoms]


def energy(atoms):
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    dft = DFT(mol, basis, xc='R2SCAN', ncores=4)
    dft.sao = True
    return dft.scf()[0]


dimer = energy(water1 + water2)
plain = dimer - energy(water1) - energy(water2)
corrected = dimer - energy(water1 + ghosts(water2)) - energy(ghosts(water1) + water2)

print('Interaction energy (kcal/mol):  %.2f' % (plain * 627.5095))
print('with counterpoise correction:   %.2f' % (corrected * 627.5095))
```

```output
Interaction energy (kcal/mol):  -7.80
with counterpoise correction:   -5.08
```

With def2-SVP, a third of the binding energy is an artefact of the small basis set. It shrinks quickly with larger ones: use at least def2-TZVP for interaction energies.

## Choosing the method

- Dispersion matters here. Use a functional with [nonlocal correlation or D3](dispersion.md).
- `gridsLevel = 4` or more: these are small differences of large numbers.
- Do not combine ghost atoms with [Skala](skala.md).

The geometry of the parts is that of the complex in this script. To include the energy of their deformation, relax the isolated molecules and take their energies.

## Large clusters

For clusters of many molecules, [subsystem DFT](subsystem-dft.md) calculates the interaction with a basis set per molecule, so that no BSSE arises.
