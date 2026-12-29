# Skala: the neural exchange-correlation functional

[Skala](https://github.com/microsoft/skala) is a machine-learned exchange-correlation functional from
Microsoft Research AI for Science that reaches hybrid-like accuracy at semilocal cost. Pass its name as
the `xc` argument and nothing else changes:

```python
from pyfock import Basis, DFT, Grids, Mol

mol      = Mol(coordfile='h2o.xyz')
basis    = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dftObj = DFT(mol, basis, auxbasis, xc='skala-1.1', grids=Grids(mol, level=3))
dftObj.conv_crit = 1e-8
energy, dmat = dftObj.scf()
```

Available names are `skala-1.1` (recommended), `skala-1.1-rev1`, `skala-1.1-rev0` and `skala-1.0`.
See [`examples/ex20_Skala_neural_functional.py`](../../examples/ex20_Skala_neural_functional.py) for a runnable
version, with and without the dispersion correction.

Two Kaggle notebooks walk through the integration and can be run in the browser:
[Skala in PyFock vs. PySCF](https://www.kaggle.com/code/ducktape07/skala-pyfock-vs-pyscf) runs Skala on the CPU, checks PyFock's results against PySCF,
compares the timings (PyFock is considerably faster) and finishes with a geometry optimization;
[PyFock + Skala on a Tesla T4](https://www.kaggle.com/code/ducktape07/pyfock-skala-on-gpu-tesla-t4) shows how to run Skala on the GPU and benchmarks it.

## Getting the model

`pip install "pyfock[skala]"` is all that is needed (see
[Optional Dependencies](../guide/installation.md#packages-for-some-features)) — notably *not* the `skala` package itself, which is
why this works on Windows despite Skala's own packaging being Linux/macOS only.

The 2.4 MB checkpoint is downloaded from Hugging Face on first use and cached afterwards. Its SHA-256 is
verified against the digests published by Microsoft before it is loaded, because TorchScript
deserialization executes code from the file. To run without network access — or without
`huggingface_hub` at all — download `skala-1.1-rev1.fun` from
[huggingface.co/microsoft/skala-1.1](https://huggingface.co/microsoft/skala-1.1) and set:

```bash
export SKALA_LOCAL_MODEL_PATH=/path/to/skala-1.1-rev1.fun
```

Note that this path bypasses hash verification, so only point it at a file you trust.

## What is different about it

Every other functional in PyFock is pointwise: the energy density at a grid point depends only on the
density at that point. Skala is not — its non-local layers aggregate over the points of each atomic grid,
so it consumes the whole grid at once and returns the total XC energy as a single number, and the
potential comes from automatic differentiation of that number. PyFock therefore evaluates it in three
passes (density over the whole grid → one model call → potential), rather than in the single fused
blocked loop used for LDA/GGA/meta-GGA. The derivatives the model returns are exactly the
`vrho`/`vsigma`/`vtau` intermediates the meta-GGA path already contracts with the AO values, so the
potential assembly itself is unchanged.

Consequences worth knowing:

- **Grids must be the native `'treutler'` ones** (the default). Skala needs both the Becke-partitioned
  weights and the raw single-atom weights.
- **Do not density-prune the grid.** The model's non-local features are integrals over each atom's full
  grid.
- **The GPU is supported**, either way round: `use_gpu=True` runs the whole SCF on the device, and
  `skala_gpu=True` moves only the neural functional there and leaves the rest on the CPU. See
  [Skala on the GPU](#skala-on-the-gpu). Forces follow the SCF, so `use_gpu=True` puts both halves of
  a geometry step on the device.
- **Open shells work as with any other functional**, on the CPU and on the GPU ([docs/developers/spin_polarized.md](spin_polarized.md)).
- **Analytical nuclear gradients are supported**, so Skala works for geometry optimization like any
  other functional — see
  [Analytical Forces & Geometry Optimization](gradients.md). Unlike the
  semilocal path, the Skala gradient includes the full grid response (Becke weight derivatives and the
  grid-translation term); its features are integrals over each atomic grid, so a frozen grid would cost
  ~1e-2 Ha/Bohr rather than the ~1e-4 it costs a meta-GGA.
- **Dispersion is off by default** — pass `dispersion=True` to include it, see below.
- **Do not use Skala with ghost atoms on the default grid** (counterpoise corrections). Every atom that
  owns grid points is part of Skala's functional — its non-local features are anchored at the atoms of
  the grid — and PyFock gives ghost atoms grid points like any other atom. A ghost atom has no density of
  its own, which is far outside what the model was trained on, and its potential can bind electrons on
  the ghost basis functions: for CH4@(H2O)20 in def2-TZVPPD the SCF of the water cage with a ghost CH4
  inside diverged, its first HOMO-LUMO gap 0.06 eV against 10.2 eV for the complex. Conventional
  functionals are unaffected. What does work is evaluating each fragment on the grid of its real atoms
  only, so that the ghost atoms contribute basis functions and nothing else — at grid level 4 or finer,
  `grids=Grids(real_atoms_mol, level=4)`, since ghost functions in a cavity are then sampled only by the
  outer shells of their neighbours' grids, and at level 3 that was too coarse for Skala in the (H2O)24
  cage (a spurious bound ghost state again). Use the same level for the complex.
- **Memory grows with the grid points per model call**: about 26 kB per point on the CPU, autograd graph
  included, so the default 250 000 points per call take about 10 GB. Lower
  `dftObj.skala_max_points_per_chunk` (also used by `DFT_Grad`) on a machine with little memory; only
  the noise described next changes.
- **The model carries about 1e-9 Ha of its own numerical noise.** Presenting the network with differently
  shaped batches (a different `skala_max_points_per_chunk`) shifts the energy at that level. Within one
  calculation the chunking is fixed, so the shift is systematic rather than random and SCF convergence to
  `1e-8` is unaffected — but do not expect two runs with different chunk sizes to agree bit for bit.

## Dispersion

Skala 1.1 is parametrised *together with* a DFT-D3 correction — the checkpoint declares it, and
`dftObj.skala.d3_settings()` returns `'b3lyp5'`, meaning D3(BJ) damping with B3LYP5 parameters and no
three-body term. Leaving it out is fine for comparisons against Skala's own reference energies (which
exclude it) but wrong for anything where dispersion matters, such as non-covalent interactions or
conformer ranking.

D3 depends only on the atomic numbers, the coordinates and those damping parameters — not on the
density. It never enters the Kohn-Sham matrix and cannot change the SCF, so PyFock evaluates it once
after convergence and adds it to the total energy — and `DFT_Grad` adds its gradient to the forces:

```bash
pip install dftd3
```

```python
dftObj = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True)
energy, dmat = dftObj.scf()      # dispersion-corrected total energy
print(dftObj.Edisp)              # the correction on its own, in Hartree
forces = DFT_Grad(dftObj).calculate()['forces']   # dispersion-corrected too
```

`dispersion=True` uses whatever the functional declares. For any other functional, name the
parametrisation yourself — `dispersion='pbe'`, `dispersion='b3lyp'` — and tune the damping through
`dftObj.dispersion_version` (default `'d3bj'`) and `dftObj.dispersion_atm` (default `False`).
[`pyfock.Dispersion`](../../pyfock/Dispersion.py) also exposes `d3_energy` and `d3_energy_and_gradient`
directly, the latter giving `dE_disp/dR` — which `DFT_Grad` forces already contain, so do not add it to
them a second time. See
[`examples/ex10_DFT_D3_dispersion.py`](../../examples/ex10_DFT_D3_dispersion.py).

The ASE calculator uses the same backend by default, and like `DFT` it takes Skala's parametrisation
from the checkpoint, so Skala needs no `dispersion_kwargs`; any other functional must name its own:

```python
PyFockCalculator(functional='skala-1.1', dispersion=True)   # D3(BJ) with b3lyp5, as Skala declares
PyFockCalculator(functional='PBE', dispersion=True, dispersion_kwargs={'xc': 'pbe'})
```

`torch-dftd` (`pip install pyfock[dispersion-gpu]`) remains available there for GPU runs, where it
evaluates the correction on the device. Select it with `backend='torch-dftd'`, or implicitly by asking
for a non-CPU device (with Skala, `xc` can be left out here too; it becomes torch-dftd's `'b3-lyp'` with
BJ damping):

```python
dispersion_kwargs={'xc': 'pbe', 'backend': 'torch-dftd', 'device': 'cuda'}
```

Note that Skala's own `skala.dispersion` module routes D3 through PySCF (`pyscf.dispersion.dftd3` or
`dftd3.pyscf`), which is why PyFock does not use it. PyFock calls `dftd3.interface` from the same
`simple-dftd3` package instead — identical numbers, no PySCF, and Windows wheels are available.

## Validating against the published reference energies

Skala ships the total energies behind its benchmark report as `benchmark/reference/measurements.json`
(a Git-LFS file, ~7.8 MB): 1221 converged runs over skala-1.1, r2scan, m06-2x and b3lyp5, each at
def2-SVP/TZVP/QZVP, for ~30 molecules from GMTKN55 and a conformer benchmark. The geometries are pulled
from `grimme-lab/GMTKN55` at a pinned commit.

One detail is easy to get wrong: the **Skala energies there include the D3 correction**, because the
runner builds the method through `SkalaKS`, whose constructor defaults to `with_dftd3=True`. The plain
PySCF functionals in the same set do not. Comparing a bare PyFock Skala energy against them leaves a
residual exactly equal to the dispersion energy.

`benchmarks_tests/validate_skala_reference.py` downloads both, runs PyFock under the matching protocol
(spherical orbitals via `dftObj.sao = True`, density fitting with `def2-universal-jkfit`, grid level 3,
`conv_crit = 5e-6`, `dispersion=True` for Skala only) and tabulates the differences:

```bash
python validate_skala_reference.py --molecules H2O --basis def2-tzvp
```

It runs r2SCAN alongside Skala as a control: PyFock's r2SCAN is independently validated, so whatever it
shows against the same reference measures the grid, basis and density-fitting baseline rather than
anything to do with Skala. Over H2, H2O, H2O2 and H3N at def2-SVP and def2-TZVP:

| | mean abs. difference | max |
|---|---|---|
| skala-1.1 | 3.2e-08 Ha | 1.1e-07 Ha |
| r2SCAN (control) | 7.0e-08 Ha | 2.2e-07 Ha |

PyFock reproduces the published Skala energies to within the reference data's own run-to-run spread.
`tests/test_skala.py` keeps one of these values (H2 at def2-SVP) as a permanent regression check.

## Cost

Skala is several times more expensive per SCF iteration than a semilocal functional. Measured with
`benchmarks_tests/benchmark_skala.py` (def2-SVP, level-3 grid, 4 CPU cores, density fitting):

| | H2O (3 atoms, 25 AOs, 34k grid points) | Caffeine (24 atoms, 260 AOs, 295k grid points) |
|---|---|---|
| PBE | -76.2740944860 Ha, 7 iter, 0.9 s | -679.1219071931 Ha, 15 iter, 20.1 s |
| r2SCAN | -76.3187302439 Ha, 7 iter, 1.1 s | -679.5341593969 Ha, 12 iter, 29.2 s |
| **skala-1.1** | **-76.3236300555 Ha, 7 iter, 10.0 s** | **-679.5460711592 Ha, 14 iter, 194.8 s** |

One XC evaluation on an identical density and grid, which isolates the functional from any difference
in iteration count:

| | H2O | Caffeine |
|---|---|---|
| PBE | 0.036 s | 1.17 s |
| r2SCAN | 0.109 s | 2.11 s |
| skala-1.1 | 0.791 s | 12.57 s |
| *of which the model itself* | *0.709 s (90%)* | *8.69 s (69%)* |
| **slowdown vs PBE / r2SCAN** | **21.7x / 7.3x** | **10.8x / 5.9x** |

Two things are worth reading out of this. First, the three-pass restructuring that non-locality forces
on PyFock is *not* where the time goes: the extra density and potential passes cost 0.07 s of H2O's
0.79 s, and the neural network is essentially the whole overhead. Second, the relative cost **falls** as
the system grows (21.7x to 10.8x against PBE), because the model's cost tracks the number of grid points
while the semilocal functionals also carry AO work that grows with the basis.

## Skala on the GPU

There are two ways to use a GPU, and they compose with the rest of PyFock exactly as they do for any
other functional. `use_gpu=True` runs the whole SCF on the device — integrals, Coulomb term, AO values,
density, the model and the Vxc assembly:

```python
dftObj = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True, use_gpu=True)
```

`skala_gpu=True` instead moves only the neural functional and leaves the rest of the SCF on the CPU.
That is useful when the GPU path is unavailable or unwanted, since the model alone is most of Skala's
cost:

```python
dftObj = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True, skala_gpu=True)
atoms.calc = PyFockCalculator(functional='skala-1.1', skala_gpu=True, dispersion=True)  # same in ASE
```

Both need a CUDA build of PyTorch (`pip install torch --index-url
https://download.pytorch.org/whl/cu128` for current cards); PyFock downloads the CUDA checkpoint, which
is a separate file from the CPU one. `use_gpu=True` additionally needs CuPy, as it does for every
functional. Skala is a float64 model, so `dynamic_precision` is switched off for it automatically.

Non-locality is the only thing that changes on the device: Skala cannot be folded into the per-block
loop of `eval_xc_3_cupy`, where each block calls the functional on its own points, so it gets the same
three-pass driver as on the CPU (`Integrals.eval_xc_skala_cupy`). Everything inside those passes is the
semilocal GPU code.

`benchmarks_tests/benchmark_skala_gpu.py` measures the speedup and the CPU/GPU agreement, for
single points and for geometry optimizations. Forces run on the device too -- `DFT_Grad` follows the
SCF -- so a `use_gpu=True` geometry optimization never returns to the host for a step; see
[Forces on the GPU](gradients.md#forces-on-the-gpu).

The [PyFock + Skala on a Tesla T4](https://www.kaggle.com/code/ducktape07/pyfock-skala-on-gpu-tesla-t4) Kaggle notebook shows the GPU setup end to end and
benchmarks the PyFock + Skala integration on Kaggle's free T4.
