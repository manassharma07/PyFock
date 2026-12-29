---
title: Skala, a neural functional
short: Skala
summary: The machine-learned functional of Microsoft Research, with energies, forces and open shells.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[skala]"`
examples: ex20 ex21
notes: skala
keywords: skala machine learning neural network functional microsoft pytorch torch deep learning xc
---

[Skala](https://github.com/microsoft/skala) aims at the accuracy of hybrid functionals at the cost of a semilocal one. It is selected by name:

```python title="skala.py"
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='skala-1.1', dispersion=True, ncores=4)
energy, dmat = dft.scf()
forces = DFT_Grad(dft).calculate()['forces']

print('Energy (Ha):', energy)
print('D3 part (Ha):', dft.Edisp)
```

The model (2.4 MB) is downloaded from Hugging Face at the first use and kept.

`dispersion=True` adds the D3 correction that Skala was trained together with. Switch it on for everything where dispersion matters.

## Without internet access

Download `skala-1.1-rev1.fun` from [huggingface.co/microsoft/skala-1.1](https://huggingface.co/microsoft/skala-1.1) and give its path in an environment variable:

```bash
export SKALA_LOCAL_MODEL_PATH=/path/to/skala-1.1-rev1.fun
```

PyFock checks the downloaded model against the published checksum, but not a file given in this way. Loading a model runs code from it, so use only a file that you trust.

## On a GPU

| Setting | What runs on the GPU |
|---|---|
| `use_gpu=True` | the whole calculation; needs CuPy and a CUDA version of PyTorch |
| `skala_gpu=True` | only the neural network, which takes most of the time; needs PyTorch, but no CuPy |

## Geometry optimization

Loading the model takes longer than a step of a small molecule. Keep everything in one process:

```python
from pyfock import PyFockCalculator

atoms.calc = PyFockCalculator(functional='skala-1.1', basis='def2-SVP', dispersion=True, ncores=4,
                              run_in_process=True)
```

The rest is as on the [geometry optimization](geometry-optimization.md) page.

## Things to know

- **Time.** Skala takes several times longer per iteration than r2SCAN on a CPU. A GPU pays off early.
- **Memory.** About 26 kB per grid point, 10 GB for the default of 250 000 points at a time. Lower `dft.skala_max_points_per_chunk` if this is too much.
- **Grid.** Use the default grid. Skala works on whole atomic grids, so do not remove points from them.
- **Ghost atoms.** Do not use them with Skala on the default grid; the result can be wrong by far. The [developer documentation](../developers/skala.md) describes a way around it.
- **Digits.** The model has a numerical noise of about 10⁻⁹ Hartree.
