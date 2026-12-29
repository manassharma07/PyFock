---
title: Forces
summary: Analytical nuclear gradients after any SCF.
runs: CPU, [GPU](gpu.md)
examples: ex16
notes: gradients
context: DFT_Grad
keywords: forces gradient nuclear analytical derivative dft_grad numerical finite difference grid response hellmann feynman
---

```python title="forces.py"
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.conv_crit = 1e-9
energy, dmat = dft.scf()

result = DFT_Grad(dft).calculate()
print(result['forces'])
```

```output
[[ 0.00371614  0.00084578 -0.0163027 ]
 [-0.00609372 -0.00021082  0.00367596]
 [ 0.00237922 -0.00063299  0.01262484]]
```

The forces are in Hartree/Bohr, with one row per atom. `result['gradient']` is the same with the opposite sign, and `result['energy']` the energy that the gradient belongs to.

To relax a structure you do not need this page: the [ASE calculator](geometry-optimization.md) calls `DFT_Grad` itself.

## What is covered

LDA, GGA, meta-GGA, hybrid and range-separated functionals, nonlocal correlation, Hartree-Fock and Skala; with and without density fitting; closed and open shells; effective core potentials; D3. The gradient follows the SCF: whatever `scf()` put into the energy is differentiated, on the GPU if the SCF ran there.

Not covered are meta-GGAs of LibXC that depend on the Laplacian of the density, and the energies of [subsystem DFT](subsystem-dft.md), [embedding](frozen-density-embedding.md) and the Harris step.

## Accuracy

Converge the SCF well, `conv_crit = 1e-9`: an error in the density enters the forces directly.

The forces neglect by default that the integration grid moves with the atoms. The error is about 10⁻⁵ Hartree/Bohr, which does not matter for geometry optimizations. For [vibrations](vibrations.md), [molecular dynamics](molecular-dynamics.md) and flat potentials, include it:

```python
result = DFT_Grad(dft, grid_response=True).calculate()
```

The forces then add up to zero within the precision of the computer:

| Sum of the forces, H2O/def2-SVP (Ha/Bohr) | Default | `grid_response=True` |
|---|---:|---:|
| LDA | 1.3e-05 | 2.9e-14 |
| PBE | 7.8e-06 | 1.5e-14 |
| r2SCAN | 8.9e-05 | 1.9e-14 |

## Checking against finite differences

`DFT_NumGrad` repeats the SCF at displaced geometries, six times per atom. It is slow and meant for tests:

```python
from pyfock import DFT_NumGrad

numerical = DFT_NumGrad(dft, step_size=1e-3, step_unit='bohr', method='central').calculate()
```
