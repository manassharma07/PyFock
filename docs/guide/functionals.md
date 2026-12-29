---
title: Functionals
summary: LDA, GGA, meta-GGA, hybrid and range-separated functionals, by name.
runs: CPU, GPU
examples: ex04 ex05 ex43 ex44
keywords: functional exchange correlation xc lda gga meta-gga hybrid pbe b3lyp libxc list available names r2scan camb3lyp wb97x
---

A functional is the `xc` argument of `DFT`:

```python title="functionals.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

for xc in ['LDA', 'PBE', 'R2SCAN', 'B3LYP']:
    dft = DFT(mol, basis, xc=xc, ncores=4)
    energy, dmat = dft.scf()
    print(xc, energy)
```

Upper and lower case do not matter. `xc='HF'` is [Hartree-Fock](hartree-fock.md), and `xc='skala-1.1'` the neural functional [Skala](skala.md).

## Which one to take

| Task | Reasonable choice |
|---|---|
| Geometries, large systems | `PBE` with [D3](dispersion.md), or `R2SCAN` |
| Reaction energies, barriers | hybrids: `PBE0`, `B3LYP`, `WB97X-V` |
| Noncovalent interactions | a functional with nonlocal correlation (`WB97M-V`, `B97M-V`), or any other one with [D3](dispersion.md) |
| Charge transfer, diffuse orbitals | range-separated hybrids: `CAM-B3LYP`, `WB97X` |
| Comparison with old results | the functional of the paper; note that B3LYP exists in two versions, `B3LYP` with VWN-RPA and `B3LYP5` with VWN5 correlation |

Hybrids cost more than semilocal functionals, because the exact exchange needs its own three-center integrals. See [Hybrid functionals](hybrid-functionals.md).

## Functionals of LibXC

A functional can also be given by its LibXC numbers: a list with the exchange and the correlation part, or with the one number of a combined functional.

```python
DFT(mol, basis, xc=[101, 130])     # PBE exchange and PBE correlation, the same as xc='PBE'
DFT(mol, basis, xc=[402])          # B3LYP
DFT(mol, basis, xc=[428])          # HSE06, needs pylibxc
```

Functionals that are not in the tables below are evaluated by [LibXC](installation.md#libxc), on the CPU as part of any calculation. `dft.use_libxc = True` uses LibXC for the others, too, which is a good check of an implementation.

## All functionals of PyFock

These need no other package and run on the CPU and on the GPU.

{{ functionals }}

> [!NOTE]
> `WB97X-D` and `WB97X-D3` are the electronic part only. The empirical dispersion terms that they were fitted with are not included, and PyFock says so in its output.
