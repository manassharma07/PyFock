# Range-separated hybrids, VV10/rVV10 nonlocal correlation and hybrid meta-GGAs

PyFock evaluates the following functionals itself, on the CPU and on the GPU, with density fitting or with four-center
integrals, for energies and analytical gradients:

| Class | Names (`DFT(..., xc=...)`) |
|---|---|
| Range-separated hybrids | `CAM-B3LYP`, `LC-BLYP`, `wB97`, `wB97X`, `wB97X-D`, `wB97X-D3` |
| ... with VV10 | `wB97X-V`, `wB97M-V` |
| ... with rVV10 | `wB97X-rV`, `wB97M-rV` |
| Semilocal with VV10 | `VV10`, `B97M-V`, `SCAN-VV10` |
| Semilocal with rVV10 | `rVV10`, `B97M-rV`, `SCAN-rVV10`, `r2SCAN-rVV10` |
| Meta-GGA and global hybrid meta-GGAs | `SCAN`, `SCAN0`, `TPSSh`, `TPSS0`, `r2SCANh`, `r2SCAN0`, `r2SCAN50` |

Upper and lower case do not matter. LibXC numbers work as well (`xc=[531]` for wB97M-V), and with `use_libxc=True`
the semilocal part comes from pylibxc instead of the native kernels. Any other range-separated hybrid of LibXC that
attenuates the exchange with the error function runs that way too, for example HSE06 (`[428]`), LC-wPBE (`[478]`) or
CAM-QTP-01 (`[482]`); their short-range exchange functionals have no native kernel. Yukawa and Gaussian attenuation
stop with a message.

```python
dft = DFT(mol, basis, xc='wB97M-V', ncores=4)   # auxiliary basis: def2-universal-jkfit by default
energy, dmat = dft.scf()
gradient = DFT_Grad(dft).calculate()['gradient']

dft.nlc = ('vv10', 5.9, 0.0093)     # adds a nonlocal correlation to another functional; False removes it
dft.nlc_grids_level = 2             # grid of the nonlocal correlation (default 1)
```

`wB97X-D` and `wB97X-D3` are the electronic part only: the empirical dispersion energies they were fitted with are not
included, and PyFock says so in the output. Subsystem DFT and FDE accept neither range-separated hybrids nor nonlocal
correlation.

Examples: [`ex43_DFT_range_separated_hybrids.py`](../../examples/ex43_DFT_range_separated_hybrids.py),
[`ex44_DFT_nonlocal_correlation.py`](../../examples/ex44_DFT_nonlocal_correlation.py) and their GPU versions.

## 1. Method

### 1.1 Exact exchange

The Coulomb operator of the exchange is split with the error function [1, 2],

    1/r = erfc(omega r)/r + erf(omega r)/r ,

and the functional uses the fraction `a_SR` of exact exchange for the first and `a_LR` for the second part:

    K = a_SR K[1/r] + (a_LR - a_SR) K[erf(omega r)/r] .

The three numbers are the attributes `dft.exx_coef` (`a_SR`), `dft.exx_coef_lr` (`a_LR - a_SR`) and `dft.exx_omega`.

**Integrals.** Rys quadrature needs one change for `erf(omega r)/r`: with `rho` the reduced exponent of the quartet and
`theta = omega^2 / (omega^2 + rho)`, the roots and weights are taken at `theta T` instead of `T`, the weights are
multiplied by `sqrt(theta)`, and the roots are mapped to `theta u / [1 + (1 - theta) u]`
(`pyfock/Integrals/rys_attenuation.py`). The same kernels evaluate both operators.

**Density fitting.** `K[1/r]` is the RI-K matrix of the hybrid functionals ([ri_k_exchange.md](ri_k_exchange.md)).
The long-range part has a fit of its own in the metric of `erf(omega r)/r`. This metric is numerically singular,
because the operator is smooth: sharp auxiliary functions with the same multipole moments become the same function. A
pivoted Cholesky decomposition selects the auxiliary functions that are linearly independent to 1e-8 (relative), and
the fit uses these only. That makes the long-range rows smaller than the ordinary ones (773 of 1146 functions for
decane/def2-SVP). Functionals without exchange at short range (LC-BLYP, wB97) skip `K[1/r]` and keep the
multipole-accelerated Coulomb term (`DF_algo=12`).

**Gradient.** The derivatives of the long-range three- and two-center integrals are contracted with the exchange
weights of the selected auxiliary functions, with the kernels of the RI-K gradient. Without density fitting the
whole exchange operator is differentiated in one pass.

### 1.2 Semilocal parts

`pyfock/XC/pointwise.py` holds the energy densities and their analytical derivatives as Numba functions that are
inlined into the grid kernel of `XC_algo=3` and compiled for the GPU from the same source:

- `short_range.py`: the attenuation function of the short-range exchange with its expansions for small arguments;
- `b97_series.py`: the wB97 family [3-5], wB97X-V [6], wB97M-V [7] and B97M-V [8];
- `gga_x_rpw86.py`: the refitted PW86 exchange [9]; `mgga_scan.py`: SCAN [10].

### 1.3 Nonlocal correlation

VV10 [11] and rVV10 [12] are double integrals over the density,

    E = int rho(r) [ beta + 1/2 int rho(r') Phi(r, r') dr' ] dr .

`pyfock/XC/nonlocal_correlation.py` evaluates the sum over all pairs of grid points with one division per pair and
updates both points at once. rVV10 differs from VV10 only by the variables that enter the same kernel. The points are
sorted into compact leaves of 128; the pairs of two leaves are summed in single precision with coordinates relative to
the leaf, and accumulated in double precision, which keeps the energy to about 1e-9 Hartree. The energy density and
its derivatives then enter the Kohn-Sham matrix and the gradient like those of a GGA. The term is part of every SCF
iteration and of the gradient.

**Grid.** The integrand is much smoother than that of a semilocal functional, so the term has a grid of its own.

**SCF.** The cost grows with the square of the number of points. The SCF therefore evaluates the term on a grid of
level 0 (a quarter of the points, a sixteenth of the pairs) in every iteration, and adds the small difference between
the two grids to first order in the change of the density since the last evaluation on the full grid. The full grid is
used again when the estimated second-order error exceeds a hundredth of the convergence threshold. The converged
energies agree with those of an SCF on the full grid to 3e-10 Hartree, and the number of iterations is the same.
Keeping the potential itself for some iterations is not an alternative: it leaves inconsistent matrices in the
history of DIIS, which can stop the SCF 3e-8 Hartree above the minimum.

### 1.4 GPU

With `use_gpu=True` every step above runs on the GPU: the long-range three-center integrals and their derivatives use
the CUDA kernels of the ordinary ones with the attenuated Rys roots, the pivoted Cholesky selection stays on the CPU,
the functionals are compiled from the same source as on the CPU, and the nonlocal correlation evaluates all pairs of
points in single precision relative to the leaves and accumulates in double precision. The four-center path
(`dft.isDF = False`) evaluates the whole exchange operator in one pass, see [four_center_integrals.md](four_center_integrals.md).

## 2. Accuracy

### 2.1 Against PySCF

def2-SVP, def2-universal-jkfit (hybrids) or def2-universal-jfit, grid level 3, defaults otherwise; PySCF 2.9.0 with the
same settings and a level-3 grid for the nonlocal correlation (PyFock: the default level 1). PySCF evaluates VV10 only,
also for its functional `SCAN_RVV10`; the references of the rVV10 functionals use an independent NumPy implementation
of the double sum ([`tests/pyscf_references/rvv10.py`](../../tests/pyscf_references/rvv10.py)) inside PySCF's SCF. These
are the directory tests of `tests/short`.

| Functional | Case | Energy (Ha) | Difference (Ha) | Largest gradient difference (Ha/Bohr) |
|---|---|---|---|---|
| CAM-B3LYP | H2O, SAO | -76.329847211 | +4.5e-10 | 1.4e-07 |
| CAM-B3LYP | H2O, CAO | -76.331297833 | -1.5e-09 | - |
| CAM-B3LYP | CH4, SAO, four-center | -40.453715560 | +8.9e-10 | 2.4e-09 |
| LC-BLYP | CH4, SAO | -40.334086679 | +6.7e-09 | 1.8e-09 |
| wB97 | CH4, SAO | -40.471303485 | -1.1e-08 | - |
| wB97X | H2O, SAO | -76.337711335 | +8.1e-09 | 1.2e-07 |
| wB97X-D | CH4, SAO | -40.472669547 | -9.5e-10 | - |
| wB97X-D3 | CH4, SAO | -40.473412338 | -5.0e-09 | - |
| wB97X-V | H2O, SAO | -76.329055843 | +1.2e-08 | - |
| wB97M-V | H2O, SAO | -76.325543192 | +1.2e-08 | 1.5e-06 |
| wB97M-V | H2O, CAO, four-center | -76.326361074 | +1.3e-08 | - |
| wB97M-V | H2O, SAO, LibXC | -76.325543192 | +1.2e-08 | - |
| HSE06 | H2O, SAO, LibXC | -76.282665387 | +8.8e-09 | - |
| B97M-V | CH4, SAO | -40.479655043 | -8.8e-08 | - |
| VV10 | CH4, SAO | -40.537284063 | -1.1e-07 | 8.5e-08 |
| SCAN | H2O, SAO | -76.326658147 | +1.6e-10 | 2.5e-07 |
| SCAN0 | H2O, SAO | -76.314141450 | +2.1e-10 | 5.2e-08 |
| TPSSh | CH4, SAO | -40.491488587 | +1.1e-09 | - |
| r2SCAN0 | CH4, SAO | -40.450522748 | +9.2e-10 | - |
| SCAN-rVV10 | H2O, SAO | -76.315765614 | +1.4e-10 | 2.6e-07 |
| r2SCAN-rVV10 | CH4, SAO | -40.436037574 | +1.1e-09 | - |
| B97M-rV | CH4, SAO | -40.479780135 | +1.2e-09 | - |
| wB97X-rV | CH4, SAO | -40.470504235 | -9.3e-10 | - |
| wB97M-rV | H2O, SAO | -76.327560173 | +8.3e-09 | - |

The differences of about 1e-8 Ha of the range-separated hybrids come from the selection of the auxiliary functions,
those of 1e-7 Ha (and the 1.5e-6 Ha/Bohr in the gradient of wB97M-V) from the grid of the nonlocal correlation. With
that term on a level-3 grid in both codes the gradients of wB97X-V and wB97M-V agree to 2e-8 Ha/Bohr.

### 2.2 Grid of the nonlocal correlation

wB97M-V/def2-SVP, nonlocal correlation energy of the converged density relative to level 3 (`dft.nlc_grids_level`), and
the time of one evaluation on 4 cores of an Apple M4.

| Molecule | Atoms | Level 0 | Level 1 (default) | Level 2 | Level 3 |
|---|---|---|---|---|---|
| Water | 3 | 2266 points, -2.5e-6 Ha/atom | 9226, 1.2e-9 | 19684, -1.2e-9 | 29927 |
| Caffeine | 24 | 19335 points, -8.8e-6 Ha/atom, 0.10 s | 81364, -2.2e-7, 0.92 s | 170370, 1.4e-8, 3.7 s | 239219, 6.9 s |
| Decane | 32 | 22249 points, -4.1e-6 Ha/atom, 0.11 s | 88366, -3.5e-7, 1.1 s | 185842, 1.5e-8, 4.4 s | 286859, 10.3 s |

Level 1 is within 0.0003 kcal/mol per atom. Level 2 costs four times as much and is within 1e-5 kcal/mol per atom.

### 2.3 Consistency checks

- The native functionals and the same functionals through pylibxc give the same SCF energy to 3e-12 Ha.
- Analytical gradients agree with finite differences of the energy to 1e-7 (CAM-B3LYP), 2e-7 (wB97X-V) and 6e-7 Ha/Bohr
  (wB97M-V), with and without density fitting (water, grid level 6).
- The fitted long-range exchange gradient agrees with the four-center one to 2e-8 Ha/Bohr.

## 3. Time and memory

Complete SCF calculations and one analytical gradient, grid level 3, nonlocal correlation on level 1 in both codes,
SCF converged to 1e-7 Ha, without the compilation of the Numba kernels
([`benchmarks_tests/benchmark_range_separated_hybrids.py`](../../benchmarks_tests/benchmark_range_separated_hybrids.py)).
Memory is the largest resident memory of the process. PyFock needs one iteration more than PySCF for the hybrids.

### 3.1 24 cores of a server

Decane (32 atoms), def2-TZVP, 24 cores of a Xeon Platinum 8360Y, PySCF 2.10.

| Functional | SCF PyFock (s) | PySCF (s) | Ratio | Gradient PyFock (s) | PySCF (s) | Ratio | Memory PyFock (GB) | PySCF (GB) |
|---|---|---|---|---|---|---|---|---|
| wB97M-V | 9.5 | 54.0 | 5.7 | 4.5 | 28.0 | 6.2 | 3.8 | 6.4 |
| wB97X-V | 8.6 | 39.8 | 4.7 | 4.4 | 17.8 | 4.0 | 3.8 | 6.5 |
| wB97X | 6.6 | 18.3 | 2.8 | 4.2 | 14.4 | 3.4 | 3.5 | 5.3 |
| CAM-B3LYP | 7.0 | 18.3 | 2.6 | 4.2 | 14.2 | 3.4 | 3.6 | 5.4 |
| LC-BLYP | 5.7 | 18.0 | 3.1 | 3.0 | 14.6 | 4.8 | 3.2 | 4.4 |
| SCAN0 | 6.2 | 35.5 | 5.8 | 2.7 | 15.5 | 5.7 | 2.7 | 4.8 |
| B97M-V | 7.3 | 61.1 | 8.3 | 1.7 | 17.1 | 10 | 1.9 | 5.0 |
| VV10 | 6.7 | 43.6 | 6.5 | 1.5 | 12.7 | 8.3 | 1.9 | 5.1 |
| SCAN | 5.2 | 38.1 | 7.4 | 1.3 | 14.1 | 11 | 1.6 | 3.9 |

Cholesterol (74 atoms), def2-SVP, same machine:

| Functional | SCF PyFock (s) | PySCF (s) | Ratio | Gradient PyFock (s) | PySCF (s) | Ratio | Memory PyFock (GB) | PySCF (GB) |
|---|---|---|---|---|---|---|---|---|
| wB97M-V | 31.3 | 304.0 | 9.7 | 15.4 | 120.5 | 7.8 | 8.8 | 20.1 |
| CAM-B3LYP | 22.2 | 104.9 | 4.7 | 14.2 | 83.8 | 5.9 | 8.6 | 20.3 |

The energies of the two codes agree to 2e-6 Ha in all these calculations.

### 3.2 Scaling with the number of cores

Decane, def2-SVP, same machine. Speedup and parallel efficiency (speedup / threads) are PyFock's, for the SCF and, after
the slash, for the gradient.

| Functional | Threads | SCF PyFock (s) | PySCF (s) | Gradient PyFock (s) | PySCF (s) | Speedup | Efficiency | Memory PyFock (GB) | PySCF (GB) |
|---|---|---|---|---|---|---|---|---|---|
| wB97M-V | 1 | 36.0 | 501.6 | 19.3 | 136.2 |  |  | 1.3 | 3.2 |
|  | 4 | 13.2 | 130.4 | 6.0 | 37.1 | 2.7 / 3.2 | 68 % / 81 % | 1.3 | 3.3 |
|  | 8 | 8.5 | 68.7 | 4.9 | 20.7 | 4.2 / 4.0 | 53 % / 50 % | 1.4 | 3.3 |
|  | 24 | 4.8 | 32.3 | 2.2 | 11.0 | 7.5 / 8.7 | 31 % / 36 % | 1.7 | 3.5 |
| CAM-B3LYP | 1 | 21.9 | 89.7 | 15.6 | 64.1 |  |  | 1.3 | 2.6 |
|  | 4 | 9.4 | 26.6 | 6.4 | 18.7 | 2.3 / 2.4 | 58 % / 61 % | 1.4 | 2.6 |
|  | 8 | 5.9 | 15.9 | 4.2 | 11.2 | 3.7 / 3.7 | 47 % / 47 % | 1.4 | 2.6 |
|  | 24 | 3.3 | 8.8 | 2.0 | 7.0 | 6.6 / 8.0 | 27 % / 33 % | 1.5 | 2.8 |
| SCAN0 | 1 | 23.1 | 160.1 | 10.5 | 73.5 |  |  | 1.0 | 2.4 |
|  | 4 | 9.4 | 43.6 | 4.7 | 20.2 | 2.4 / 2.2 | 61 % / 55 % | 1.1 | 2.4 |
|  | 8 | 5.6 | 25.2 | 2.7 | 11.9 | 4.1 / 3.8 | 52 % / 48 % | 1.1 | 2.5 |
|  | 24 | 2.8 | 13.8 | 1.2 | 6.9 | 8.2 / 8.5 | 34 % / 35 % | 1.3 | 2.6 |

### 3.3 Laptop

Decane on an Apple M4 (4 performance cores, 16 GB, NumPy 1.26 with OpenBLAS).

| Functional | Basis | Threads | SCF (s) | Gradient (s) | Speedup (SCF / gradient) | Efficiency | Memory (GB) |
|---|---|---|---|---|---|---|---|
| wB97M-V | def2-SVP | 1 | 22.95 | 9.72 | | | 1.35 |
| | | 2 | 12.16 | 5.36 | 1.9 / 1.8 | 94 % / 91 % | 1.37 |
| | | 4 | 7.89 | 3.52 | 2.9 / 2.8 | 73 % / 69 % | 1.39 |
| CAM-B3LYP | def2-SVP | 1 | 11.48 | 7.21 | | | 1.30 |
| | | 2 | 6.27 | 3.96 | 1.8 / 1.8 | 92 % / 91 % | 1.32 |
| | | 4 | 4.08 | 2.60 | 2.8 / 2.8 | 70 % / 69 % | 1.34 |
| SCAN0 | def2-SVP | 1 | 13.98 | 4.95 | | | 1.04 |
| | | 2 | 7.56 | 2.80 | 1.8 / 1.8 | 92 % / 88 % | 1.03 |
| | | 4 | 4.80 | 1.80 | 2.9 / 2.8 | 73 % / 69 % | 1.04 |
| wB97M-V | def2-TZVP | 4 | 17.33 | 8.11 | | | 3.34 |
| CAM-B3LYP | def2-TZVP | 4 | 9.81 | 6.47 | | | 3.23 |
| SCAN0 | def2-TZVP | 4 | 12.12 | 4.76 | | | 2.32 |

PySCF 2.9.0 as installed there has no OpenMP, so only one thread can be compared (def2-SVP): 97.6 s for wB97M-V, 9.8 s
for CAM-B3LYP and 13.2 s for SCAN0, and 25.6, 14.1 and 9.4 s for the gradients, with 2.8 to 3.1 GB. On one thread PyFock
is therefore 4.3 times faster for wB97M-V, but 17 % slower for the SCF of CAM-B3LYP and 6 % slower for that of SCAN0;
its gradients are 1.9 to 2.6 times faster. PySCF uses Apple's Accelerate library there, whose matrix products run on a
separate unit of the chip (measured: about 470 GFlop/s from a single thread).

The first calculation after an installation or an update additionally compiles the Numba kernels, which takes a few
minutes and happens once.

### 3.4 GPU

PyFock on a Tesla P100 (16 GB, from 2016) with 4 CPU cores, against the 24 cores of section 3.1 (def2-SVP and
def2-TZVP as given; everything else as there):

| Functional | Molecule, basis | SCF (s) | Gradient (s) | PyFock, 24 cores (s) | PySCF, 24 cores (s) |
|---|---|---|---|---|---|
| wB97M-V | Decane, def2-TZVP | 5.9 | 4.0 | 9.5 / 4.5 | 54.0 / 28.0 |
| wB97X-V | Decane, def2-TZVP | 4.9 | 3.8 | 8.6 / 4.4 | 39.8 / 17.8 |
| CAM-B3LYP | Decane, def2-TZVP | 4.5 | 3.8 | 7.0 / 4.2 | 18.3 / 14.2 |
| SCAN0 | Decane, def2-TZVP | 4.0 | 2.4 | 6.2 / 2.7 | 35.5 / 15.5 |
| B97M-V | Decane, def2-TZVP | 3.7 | 1.4 | 7.3 / 1.7 | 61.1 / 17.1 |
| SCAN-rVV10 | Decane, def2-TZVP | 3.6 | 1.5 | | |
| wB97M-V | Cholesterol, def2-SVP | 17.2 | 11.8 | 31.3 / 15.4 | 304.0 / 120.5 |
| CAM-B3LYP | Cholesterol, def2-SVP | 12.1 | 11.2 | 22.2 / 14.2 | 104.9 / 83.8 |
| B97M-V | Cholesterol, def2-SVP | 7.7 | 3.3 | | |

The last two columns give SCF / gradient. The device memory in use reaches 11 to 16 GB in every case. This is not the
amount needed: the batches of the grid are sized by the free memory, and CuPy keeps blocks it has released. Host memory
is 1.1 to 1.4 GB for decane and 1.3 to 2.6 GB for cholesterol. The energies of the GPU and the CPU agree to 1e-9 Ha.

On an NVIDIA A100 (80 GB), against GPU4PySCF 1.7.6 on the same card, both with density fitting:

| Functional | Molecule, basis | SCF PyFock (s) | GPU4PySCF (s) | Gradient PyFock (s) | GPU4PySCF (s) | Device memory PyFock (GB) | GPU4PySCF (GB) |
|---|---|---|---|---|---|---|---|
| wB97M-V | Decane, def2-TZVP | 2.26 | 3.17 | 1.88 | 1.72 | 19.9 | 8.4 |
| CAM-B3LYP | Decane, def2-TZVP | 1.98 | 1.18 | 1.76 | 1.01 | 15.6 | 8.3 |
| wB97X-V | Decane, def2-TZVP | 2.13 | 1.95 | 1.82 | 1.11 | 18.5 | 8.3 |
| LC-BLYP | Decane, def2-TZVP | 1.64 | 1.14 | 1.35 | 0.80 | 16.0 | 8.3 |
| B97M-V | Decane, def2-TZVP | 1.47 | 2.30 | 0.70 | 0.56 | 17.8 | 2.3 |
| SCAN0 | Decane, def2-TZVP | 1.53 | 1.40 | 1.10 | 0.77 | 16.6 | 8.4 |
| wB97M-V | Cholesterol, def2-SVP | 7.35 | 8.94 | 4.82 | 4.74 | 37.3 | 29.8 |
| CAM-B3LYP | Cholesterol, def2-SVP | 4.79 | 3.47 | 4.73 | 3.75 | 25.0 | 29.7 |
| B97M-V | Cholesterol, def2-SVP | 3.16 | 7.15 | 1.41 | 1.59 | 31.5 | 5.7 |
| wB97M-V | Cholesterol, def2-TZVP | 14.79 | 13.37 | 11.62 | 10.74 | 49.9 | 50.6 |
| CAM-B3LYP | Cholesterol, def2-TZVP | 14.93 | 7.62 | 11.55 | 11.82 | 44.4 | 50.5 |

PyFock is faster for B97M-V, which has nonlocal correlation but no exact exchange, and slower for the hybrids without
nonlocal correlation (CAM-B3LYP, LC-BLYP, SCAN0), so its fitted exact exchange is the slower part on such a card. The two
balance in wB97M-V and wB97X-V. For CAM-B3LYP, cholesterol, def2-TZVP the SCF also takes 13 iterations instead of 9.

### 3.5 Without density fitting

The timings with four-center integrals (`dft.isDF = False`) are in
[four_center_integrals.md](four_center_integrals.md).

## References

1. A. Savin, in Recent Developments and Applications of Modern Density Functional Theory, edited by J. M. Seminario
   (Elsevier, 1996), p. 327; H. Iikura, T. Tsuneda, T. Yanai, and K. Hirao, J. Chem. Phys. 115, 3540 (2001).
2. T. Yanai, D. P. Tew, and N. C. Handy, Chem. Phys. Lett. 393, 51 (2004) (CAM-B3LYP).
3. J.-D. Chai and M. Head-Gordon, J. Chem. Phys. 128, 084106 (2008) (wB97, wB97X).
4. J.-D. Chai and M. Head-Gordon, Phys. Chem. Chem. Phys. 10, 6615 (2008) (wB97X-D).
5. Y.-S. Lin, G.-D. Li, S.-P. Mao, and J.-D. Chai, J. Chem. Theory Comput. 9, 263 (2013) (wB97X-D3).
6. N. Mardirossian and M. Head-Gordon, Phys. Chem. Chem. Phys. 16, 9904 (2014) (wB97X-V).
7. N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 144, 214110 (2016) (wB97M-V).
8. N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 142, 074111 (2015) (B97M-V).
9. E. D. Murray, K. Lee, and D. C. Langreth, J. Chem. Theory Comput. 5, 2754 (2009) (rPW86).
10. J. Sun, A. Ruzsinszky, and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015) (SCAN); K. Hui and J.-D. Chai,
    J. Chem. Phys. 144, 044114 (2016) (SCAN0).
11. O. A. Vydrov and T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010) (VV10).
12. R. Sabatini, T. Gorni, and S. de Gironcoli, Phys. Rev. B 87, 041108(R) (2013) (rVV10).
13. N. Mardirossian, L. Ruiz Pestana, J. C. Womack, C.-K. Skylaris, T. Head-Gordon, and M. Head-Gordon, J. Phys. Chem.
    Lett. 8, 35 (2017) (B97M-rV, wB97X-rV, wB97M-rV).
14. H. Peng, Z.-H. Yang, J. P. Perdew, and J. Sun, Phys. Rev. X 6, 041005 (2016) (SCAN+rVV10); J. Ning et al., Phys.
    Rev. B 106, 075422 (2022) (r2SCAN+rVV10).
