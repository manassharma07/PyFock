---
title: Heavy elements
summary: Effective core potentials come with the basis set. There is nothing to switch on.
runs: CPU, [GPU](gpu.md)
examples: ex11
keywords: ecp effective core potential pseudopotential iodine gold relativistic transition metal lanthanides def2
---

```python title="ecp.py"
from pyfock import Basis, DFT, Mol

mol = Mol(atoms=[['H', 0.0, 0.0, 0.0], ['I', 0.0, 0.0, 1.609]])
print('Electrons:', mol.nelectrons)

basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
print('Electrons with the core potential:', mol.nelectrons)

dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()
print('Energy (Ha):', energy)
```

```output
Electrons: 54
Electrons with the core potential: 26
Energy (Ha): -298.27984618374745
```

From rubidium on, the def2 basis sets describe the inner electrons by an effective core potential (ECP), which also contains the main relativistic effects. `Basis.load` reads the potential together with the basis functions, and `Basis` removes the core electrons from `mol.nelectrons`. The [table of basis sets](basis-sets.md#the-library) shows which sets have an ECP for which elements.

> [!WARNING]
> Total energies with an ECP do not contain the core electrons. Compare only energies that were calculated with the same potential on the same elements.

## Transition metals and lanthanides

Many of their compounds have unpaired electrons. Read [Radicals and open shells](open-shells.md), and compare several multiplicities. If the SCF oscillates, use [level shift and damping](scf-convergence.md).

## Limits

- [Forces](forces.md) work; their ECP part is calculated on the CPU also when the rest runs on the GPU.
- In [subsystem DFT](subsystem-dft.md) and [embedding](frozen-density-embedding.md), ECPs need the default basis expansion, `'monomolecular'`.
- Spin-orbit coupling is not included.
