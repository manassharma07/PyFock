# Analytical gradients

`DFT_Grad` differentiates the energy of the last `scf()`: LDA, GGA, meta-GGA, global and range-separated hybrids,
Hartree-Fock, nonlocal correlation and Skala, with and without density fitting, for closed and open shells, with
effective core potentials and D3, on the CPU and the GPU. The user guide shows [how to call it](../guide/forces.md); its
[docstring](../../pyfock/DFT_Grad.py) lists the terms. This note has the timings on the GPU and the grid response. Other
notes describe the gradient of single terms:

- Coulomb term with multipoles: [section 7 of the note on `DF_algo=12`](df_algo12_multipoles.md#7-analytical-gradients)
- exact exchange: [RI-K](ri_k_exchange.md) and [four-center integrals](four_center_integrals.md)
- exchange-correlation term: [`XC_algo=3`](xc_algo3.md), with the analytic derivatives of the meta-GGAs
- spin-polarized gradients: [Spin polarization](spin_polarized.md)

```python
from pyfock import DFT_Grad

# dftObj must already be converged (dftObj.scf() called)
grad = DFT_Grad(dftObj)
result = grad.calculate()
forces = result["forces"]      # (natoms, 3) in Ha/Bohr
gradient = result["gradient"]  # = -forces
```

If the SCF applied a D3 correction (`dispersion=...`), the gradient includes its term, so it is always
the gradient of the energy `scf()` returned, which is also `result["energy"]`.

## Forces on the GPU

`DFT_Grad` follows the SCF: converge with `use_gpu=True` and the gradient runs on the device too, so
a geometry step never returns to the host. Pass `use_gpu` explicitly to override that in either
direction:

```python
DFT_Grad(dftObj).calculate()                  # follows dftObj.use_gpu
DFT_Grad(dftObj, use_gpu=True).calculate()    # device gradient after a CPU SCF
DFT_Grad(dftObj, use_gpu=False).calculate()   # host gradient after a GPU SCF
```

Every term has a device implementation except the ECP one, which stays on the CPU. The 3c2e
derivative, the fitting coefficients and the nuclear attraction are shell-triplet CUDA kernels; the
XC term (semilocal and Skala, with or without the grid response) is CuPy over the grid blocks.
Open shells use the same kernels, with the exchange and the exchange-correlation terms of the two
spins ([spin_polarized.md](spin_polarized.md), section 7).

Gradient wall time only, from the same converged SCF (RTX 5070 against 8 CPU cores, PBE,
`def2-universal-jfit`, level-3 grid):

| molecule | atoms | def2-SVP CPU | def2-SVP GPU | speed-up | def2-TZVP speed-up |
|---|---|---|---|---|---|
| H2O | 3 | 0.08 s | 0.07 s | 1.0x | 1.5x |
| Benzene | 12 | 1.09 s | 0.23 s | 4.7x | 6.7x |
| Caffeine | 24 | 4.57 s | 0.67 s | 6.8x | 9.5x |
| Serotonin | 25 | 3.96 s | 0.64 s | 6.2x | 8.8x |
| Adenine-Thymine | 30 | 7.56 s | 0.94 s | 8.1x | |
| Cholesterol | 74 | 32.0 s | 3.54 s | 9.0x | |
| C60 | 60 | 92.2 s | 10.7 s | 8.6x | |

Small molecules do not fill the device -- water breaks even -- and the gain arrives once the shell
triplets outnumber the cores by enough, then grows with the basis. The device and host gradients
agree to 1e-12 - 1e-11 Ha/Bohr on forces of order 1e-1, which is round-off in the contraction, and
against finite differences (grid response on, 1e-3 Bohr step) the GPU gradient is right to 1.0e-6
Ha/Bohr for water and 2.6e-7 for benzene -- the truncation floor of the reference, not of the
gradient.

Two functionals sit apart from that picture, for reasons that are properties of the functional
rather than of the gradient.

*r2SCAN* reached only 2.5 - 2.7x in this benchmark, which was run when its native implementation still
obtained the potential from finite differences of the energy expression: seven evaluations of ~160
elementwise operations, launch-bound on the device (24 ms on a 20k-point block, 21 ms on a 120k-point
one). The potential is analytic now, a single evaluation (see
[docs/developers/xc_algo3.md](xc_algo3.md#41-functional-derivatives-of-the-meta-ggas)); the GPU timings have
not been repeated since.

*Skala* reaches ~5x on caffeine, but its per-molecule ratios are worth reading as +-50%: the model
call is a PyTorch forward/backward whose cost varies by an order of magnitude between identical
calls, and with ~7 GB of the card reserved by PyTorch the CuPy pool takes several gradients to reach
a steady state. Serotonin measures 3.0x inside the benchmark suite and 4.6x on its own. Time it with
`--repeats`, and treat the first two gradients in a process as warm-up.

`benchmarks_tests/benchmark_DFT_gradients_gpu.py` reproduces all of the above, including the
finite-difference check; `tests/test_grad_gpu.py` checks each device routine against its CPU
counterpart.

For geometry optimization, use the ASE calculator (requires `ase`). It uses
the analytical forces by default and falls back to finite differences only for
configurations the analytical gradients do not yet cover (e.g. HF, no DF):

```python
from ase import Atoms
from ase.optimize import BFGS
from pyfock import PyFockCalculator

water = Atoms("OHH", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
water.calc = PyFockCalculator(functional="PBE", basis="def2-SVP",
                              auxbasis="def2-universal-jfit", ncores=4)
BFGS(water).run(fmax=0.02)
```

By default each step runs in a fresh subprocess, which keeps a crashing or non-converging step from
taking the optimizer down and leaves a full PyFock output on disk for every step. The price is that
every step repeats the cold start — the imports, loading the Skala checkpoint and warming up
TorchScript, and a CUDA context when `skala_gpu` is on — which for small molecules costs more than the
step itself. (PyFock's own Numba kernels are compiled with `cache=True`, so they reload from disk and
are a small part of it.) `run_in_process=True` runs the steps here instead and keeps all of that alive
between them:

```python
PyFockCalculator(functional="skala-1.1", run_in_process=True)
```

It is the faster choice for Skala by a wide margin; keep the subprocess for long unattended runs. The
SCF and the gradient limit NumPy's BLAS threads (OpenBLAS, MKL) to `ncores` themselves; only Apple's
Accelerate, which NumPy 2 uses on macOS, takes its thread count from `VECLIB_MAXIMUM_THREADS` at start-up. See
[`examples/ex21_Skala_geometry_optimization.py`](../../examples/ex21_Skala_geometry_optimization.py).

## Starting densities along an optimization path

Every SCF of an optimization starts from the converged density of the previous step. With
`density_guess='extrapolate'` the densities of the last five steps are instead carried along with
the atoms — their occupied natural orbitals re-orthonormalized in the new overlap metric — and
extrapolated to the new geometry with weights fitted to the geometries, then made N-representable.

```python
PyFockCalculator(functional="PBE", basis="def2-SVP", density_guess="extrapolate")   # default: 'previous'
```

## Grid response

By default the XC gradient treats the quadrature grid as fixed — its dependence on the nuclear
positions is not differentiated. Passing `grid_response=True` adds the two terms
that removes: the grid points of an atom translating with it, and the Becke weights depending on every
nucleus. The forces then become exactly translationally invariant:

```python
DFT_Grad(dftObj, grid_response=True).calculate()
PyFockCalculator(functional="PBE", basis="def2-SVP", grid_response=True)   # same flag in ASE
```

| net force (H2O / def2-SVP) | fixed grid | with grid response |
|---|---|---|
| LDA | 1.3e-05 | **2.9e-14** |
| PBE | 7.8e-06 | **1.5e-14** |
| r2SCAN | 8.9e-05 | **1.9e-14** |

It costs one extra pass over the partitioning and needs the native (`'treutler'`) grids. For semilocal
functionals it is a small correction and off by default, so existing results are unchanged. For Skala it
is **mandatory** and on by default — its features are integrals over each atomic grid, so a frozen grid
would be wrong by ~1e-2 Ha/Bohr, the size of the forces themselves.
