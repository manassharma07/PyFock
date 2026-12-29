---
title: Hybrid functionals
summary: Functionals with exact exchange: global hybrids such as B3LYP and PBE0, and range-separated ones such as ωB97M-V.
runs: CPU, [GPU](gpu.md)
examples: ex05 ex43
notes: ri-k-exchange, range-separated-hybrids-and-vv10
keywords: hybrid b3lyp pbe0 cam-b3lyp wb97x-v wb97m-v hse06 range separated exact exchange ri-k omega tuning
---

```python title="hybrid.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='B3LYP', ncores=4)
energy, dmat = dft.scf()

print('Energy (Ha):', energy)
print('Exact exchange in it (Ha):', dft.Exx_energy)
```

```output
Energy (Ha): -76.3598101968613
Exact exchange in it (Ha): -1.7877183746989211
```

Nothing changes in the script but the name. The exact exchange is density-fitted (RI-K) with the auxiliary basis set `def2-universal-jkfit`, which PyFock takes by default for hybrids. The smaller `jfit` sets are not good enough for exchange: do not pass one.

## Range-separated hybrids

These functionals use more exact exchange between distant electrons than between close ones, which improves charge-transfer states, anions and long molecules.

```python
dft = DFT(mol, basis, xc='wB97M-V', ncores=4)
energy, dmat = dft.scf()

print('at short range:', dft.exx_coef)                       # 0.15
print('at long range: ', dft.exx_coef + dft.exx_coef_lr)     # 1.0
print('omega (1/Bohr):', dft.exx_omega)                      # 0.3
```

`CAM-B3LYP`, `LC-BLYP` and the ωB97 family are built in. HSE06 and other range-separated hybrids that divide the exchange with the error function run through [LibXC](installation.md#libxc): `xc=[428]` is HSE06.

`wB97X-V` and `wB97M-V` contain the nonlocal correlation VV10, which describes [dispersion](dispersion.md); PyFock evaluates it in the SCF.

All hybrids are in the [table of functionals](functionals.md#global-hybrid).

## What a hybrid costs

The exact exchange needs all significant three-center integrals in memory, so both the time and the memory are larger than with PBE. If the memory is short:

- limit the stored integrals, `dft.max_memory_ints3c2e = 4` (GB); the others are recalculated in every iteration
- or use [four-center integrals](without-density-fitting.md) with `dft.isDF = False` and `dft.direct_scf = True`, which need very little memory

[Forces](forces.md), [geometry optimizations](geometry-optimization.md) and [open shells](open-shells.md) work with all hybrids.
