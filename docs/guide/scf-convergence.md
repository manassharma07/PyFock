---
title: SCF convergence
summary: What to do when the iterations do not come to an end.
runs: CPU, GPU
examples: ex08
notes: sano-guess
keywords: scf does not converge oscillating convergence problem level shift damping diis initial guess sano core small gap max iterations
---

An SCF starts from a density built from free atoms, the SANO guess, and is accelerated by DIIS. Most molecules need 8 to 15 iterations. If yours does not converge after 50, go through these steps in order.

## 1. Check the input

Many convergence problems are wrong molecules.

- Are the coordinates in Angstrom? Are atoms on top of each other?
- Is the [charge](molecules.md#charge-and-spin) right?
- Does the molecule have unpaired electrons? A closed-shell calculation of a triplet oscillates or ends with a tiny gap. See [Radicals and open shells](open-shells.md).

## 2. Look at the energies

The energies of all iterations are in `dft.scf_energies`.

| What you see | What helps |
|---|---|
| Slow, but steady | more iterations: `dft.max_itr = 200` |
| Jumping between two values | `dft.level_shift = 0.3` |
| Large jumps in the first iterations | `dft.damping = 0.3` |
| Almost converged, then stuck at 10⁻⁶ | a finer grid: `dft.gridsLevel = 4`, in particular for meta-GGAs |

```python
dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.level_shift = 0.3        # Hartree: keeps occupied and empty orbitals apart
dft.damping = 0.3            # share of the old density in the new one
dft.max_itr = 200
energy, dmat = dft.scf()
```

Neither changes the converged energy or the printed orbital energies. They only make the way there slower and safer.

## 3. Start from a better density

A calculation with an easier method often converges where the wanted one does not:

```python
easy = DFT(mol, basis, xc='PBE', ncores=4)
easy.scf()

dft = DFT(mol, basis, xc='wB97M-V', ncores=4)
dft.dmat = easy.dmat
energy, dmat = dft.scf()
```

`dmat_guess_method = 'core'` starts from the bare nuclei instead of the atoms. It is worse in nearly all cases, but leads to a different path.

## 4. Ask whether the state exists

Semilocal functionals have small gaps. Long polyenes, zwitterions, metal clusters and stretched bonds can have none at all, and then no setting helps. A functional with more exact exchange opens the gap: `PBE0`, `CAM-B3LYP`, `wB97X`.

## In a geometry optimization

`PyFockCalculator` takes the same settings: `PyFockCalculator(..., level_shift=0.3, max_itr=200)`. If only one step fails, its geometry is often unreasonable. Start from a better structure or limit the step, `BFGS(atoms, maxstep=0.05)`.
