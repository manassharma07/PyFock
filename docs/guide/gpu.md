---
title: Calculations on a GPU
short: On a GPU
summary: Set `use_gpu=True`. The integrals, the grid, the functional, the matrix algebra and the forces run on an NVIDIA GPU.
runs: GPU
needs: an NVIDIA GPU and `pip install cupy-cuda12x`
examples: ex01 ex12 ex16 ex17 ex45
notes: df-algo11-gpu, gradients, ri-k-exchange
keywords: gpu cuda cupy nvidia acceleration speedup multi-gpu dynamic precision single precision kaggle graphics card
---

```python title="gpu.py"
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(coordfile='Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4, use_gpu=True)
energy, dmat = dft.scf()
forces = DFT_Grad(dft).calculate()['forces']

print('Ran on the GPU:', dft.use_gpu)
```

If CuPy or a GPU is missing, the calculation runs on the CPU and prints a message, so the same script works everywhere. `dft.use_gpu` tells afterwards what happened.

The first GPU calculation compiles the kernels, which takes a few minutes. Numba keeps them on disk for the next runs.

## When it pays off

Small molecules do not fill a GPU. Water takes as long as on a few CPU cores; from about 20 atoms on, or with a triple-zeta basis set, the GPU is several times faster. These are the forces with PBE, on an RTX 5070 and on 8 CPU cores:

| Molecule | Atoms | CPU, def2-SVP | GPU, def2-SVP | Ratio | Ratio, def2-TZVP |
|---|---:|---:|---:|---:|---:|
| Water | 3 | 0.08 s | 0.07 s | 1.0 | 1.5 |
| Benzene | 12 | 1.09 s | 0.23 s | 4.7 | 6.7 |
| Caffeine | 24 | 4.57 s | 0.67 s | 6.8 | 9.5 |
| Cholesterol | 74 | 32.0 s | 3.54 s | 9.0 | |

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `dynamic_precision` | `True` | calculate in single precision while the energy still changes, and in double precision at the end. The converged energy is the same, and consumer cards are much faster. Meta-GGAs and Skala always use double precision |
| `max_memory_ints3c2e` | all | GB of GPU memory for the three-center integrals; the rest is recalculated in every iteration. Lower it when the memory of the card runs out |
| `ncores` | 1 | CPU threads for the parts that stay on the processor |
| `n_gpus` | 1 | number of GPUs |

## What runs where

| Feature | GPU |
|---|---|
| DFT with LDA, GGA, meta-GGA, hybrids, range-separated hybrids, VV10 | yes |
| Hartree-Fock | yes |
| With and without density fitting | yes |
| Forces, geometry optimization | yes; the part of effective core potentials stays on the CPU |
| Cube files | yes, `use_gpu=True` in the function |
| Subsystem DFT, frozen-density embedding | yes, but they need a GPU and stop without one; exact exchange stays on the CPU |
| Skala | yes |
| [Open shells](open-shells.md), with all of the above | yes |

`use_gpu=True` is also an option of [`PyFockCalculator`](geometry-optimization.md), `Grids`, `FDE` and `sDFT`.

## Without a GPU of your own

Kaggle offers one at no cost, see [the notebooks](gui-and-notebooks.md#notebooks).
