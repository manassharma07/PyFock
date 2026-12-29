# Coulomb and exchange without density fitting

With `dft.isDF = False` the Coulomb matrix and the exact exchange come from four-center integrals `(ab|cd)`, without an
auxiliary basis and without its error. Hartree-Fock, global hybrids and range-separated hybrids work, with analytical
gradients, on the CPU and on the GPU:

```python
dft = DFT(mol, basis, xc="CAM-B3LYP")
dft.isDF = False
dft.direct_scf = True      # evaluate the integrals in every iteration (default: store them)
dft.scf()
```

See [`examples/ex07_DFT_without_density_fitting.py`](../../examples/ex07_DFT_without_density_fitting.py) and its
[GPU version](../../examples/gpu/ex07_DFT_without_density_fitting_gpu.py).

| Setting | Meaning |
|---|---|
| `direct_scf = False` (default), `coul_algo = 2` | the integrals that pass the Schwarz test are stored once |
| `direct_scf = True` | nothing is stored; the integrals are evaluated for the change of the density in every iteration |
| `max_memory_4c2e` | budget for the store in GB (default: 80 % of the free memory); above it the SCF runs direct |
| `threshold_4c2e = 1e-11` | screening threshold of the density-weighted integrals |
| `scheme_4c2e = None` | `'md'` (default): the kernels described here; `'rys'`, `'os'`: Rys quadrature and Obara-Saika recurrences, slower, as an independent check |

On the GPU the integrals are evaluated on the device in every iteration, whatever `direct_scf` says.

## 1. Method

The code is in [`jk_4c2e_batched.py`](../../pyfock/Integrals/jk_4c2e_batched.py),
[`jk_4c2e_grad_batched.py`](../../pyfock/Integrals/jk_4c2e_grad_batched.py) and, for the vector instructions,
[`simd_lanes.py`](../../pyfock/Integrals/simd_lanes.py).

**Batches of quartets.** The integrals follow the McMurchie-Davidson scheme [1]. The products of two Gaussians are
expanded in Hermite Gaussians once, when the shell pairs are formed. 32 shell quartets with the same bra pair and ket pairs
of one class (angular momenta and similar contraction lengths) are evaluated together, one per lane of the vector registers.
The kernels state the vector instructions explicitly for blocks of eight lanes, which the compiler maps to AVX-512, AVX2
or NEON; nothing is specific to a processor. The ket is contracted first, while the integrals still have few components
on the bra side.

**Coulomb matrix.** `J` needs no shell quartets: the density is expanded in the Hermite Gaussians of the primitive pairs,
their potential is evaluated at the other primitive pairs, and the result is contracted with the expansion coefficients
[2, 3]. This is several times cheaper than `J` from quartets, and it is what a functional without exact exchange uses. When
J and K are needed for the same operator, both come from the quartets.

**Range-separated hybrids.** The two parts of the exchange, `c1 / r` and `c2 erf(omega r) / r`, differ only in the Boys
functions at the start of the recurrences. The kernels combine them there, so the whole exchange of CAM-B3LYP or wB97M-V
costs one pass instead of two.

**Gradient.** The Coulomb part uses the Hermite potential of one order more. In the exchange part the products of two
density matrices are contracted with the integrals before the derivatives are formed; one center of each pair is
differentiated through the expansion coefficients, the sum of both centers raises the Hermite order by one, and the
fourth center follows from translational invariance.

**Screening.** A quartet is skipped when its Schwarz bound [4] times the largest element of the density blocks it is
multiplied with is below `threshold_4c2e`, and primitive quartets below a hundredth of it.

**Store.** The stored integrals are grouped like the batches and contain no indices. Blocks with a Schwarz bound
below 1e-6 are kept in single precision, which leaves an error below 1e-13 per integral.

**Threads.** Every thread takes the next few bra pairs from a common counter and adds to matrices of its own. The sums are
therefore not formed in the same order in every run: results are reproducible to rounding (about 1e-13), not bit by bit.

**GPU.** [`jk_4c2e_cupy.py`](../../pyfock/Integrals/jk_4c2e_cupy.py) evaluates `J` in the same way, with one thread for one
primitive pair and 64 primitive pairs of the other side. For `K` the quartets are screened with the density on the device, for
one pair of classes at a time, and evaluated by Rys quadrature [5] with a kernel compiled for their angular momenta. The
threads of a block share a quartet with more than 108 components.

## 2. Accuracy

The new kernels against Rys quadrature, largest difference of a matrix element (J, K; Hartree) or of a gradient component
(Hartree/Bohr), and total energies against PySCF:

| Molecule, basis | J | K | Gradient, Coulomb | Gradient, exchange |
|---|---|---|---|---|
| H2O, def2-SVP | 2.3e-13 | 1.1e-13 | 1e-11 | 1e-11 |
| H2O, def2-QZVP (g functions) | 3.5e-12 | 1.0e-11 | | |
| Ethane, def2-TZVP | | | 5.5e-9 | 1.7e-11 |
| Decane, def2-SVP | | | 2.5e-8 | 7.5e-11 |

The differences of the Coulomb gradient are errors of the reference: against a calculation with the
threshold 1e-16, Rys quadrature deviates by 2.2e-8 and the new kernels by 3.3e-9 at the threshold 1e-11.

| Decane | PyFock (Ha) | PySCF (Ha) | Difference |
|---|---|---|---|
| PBE, def2-SVP | -393.464987049 | -393.464987075 | 2.6e-8 |
| PBE0, def2-SVP | -393.561955709 | -393.561955728 | 1.9e-8 |
| CAM-B3LYP, def2-SVP | -393.794314580 | -393.794314614 | 3.4e-8 |
| wB97M-V, def2-SVP | -393.786797884 | -393.786797922 | 3.8e-8 |
| PBE0, def2-TZVP | -393.974526141 | -393.974526250 | 1.1e-7 |
| CAM-B3LYP, def2-TZVP | -394.228217991 | -394.228218063 | 7.2e-8 |

(SCF converged to 1e-7 Ha.) The directory tests `*_no_df*` in [`tests/short`](../../tests/short) compare energies and gradients
with PySCF, and `tests/test_jk_4c2e.py` compares the matrices of the three schemes.

## 3. Timings

Decane (32 atoms), grid level 3, SCF converged to 1e-7 Ha, complete calculations without the compilation of the kernels
([`benchmarks_tests/benchmark_range_separated_hybrids.py`](../../benchmarks_tests/benchmark_range_separated_hybrids.py) with
`--no-ri` and, for direct SCF, `--direct`). Memory is the largest resident memory of the process.

### 3.1 Server, against the previous kernels and PySCF

Xeon Platinum 8360Y, PySCF 2.10. "Before" are the Rys kernels (`scheme_4c2e = 'rys'`), which were the default until
December 2026. The ratios are PySCF / PyFock.

| Basis | Integrals | Cores | Functional | SCF (s) | Before (s) | PySCF (s) | Ratio | Gradient (s) | Before (s) | PySCF (s) | Ratio | Memory (GB) | PySCF (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| def2-SVP | direct | 24 | PBE | 2.63 | 9.87 | 27.1 | 10.3 | 0.30 | 4.46 | 11.8 | 39 | 0.72 | 2.28 |
| def2-SVP | direct | 24 | PBE0 | 3.35 | 9.62 | 25.7 | 7.7 | 0.56 | 4.42 | 9.61 | 17 | 0.82 | 2.29 |
| def2-SVP | direct | 24 | CAM-B3LYP | 3.63 | 15.2 | 38.2 | 10.5 | 0.61 | 7.31 | 18.9 | 31 | 0.77 | 2.32 |
| def2-SVP | direct | 24 | wB97M-V | 5.00 | 16.7 | 63.9 | 12.8 | 0.88 | 7.61 | 22.7 | 26 | 1.07 | 3.05 |
| def2-SVP | direct | 1 | PBE0 | 34.5 | 124.7 | 158.2 | 4.6 | 7.76 | 67.5 | 124.7 | 16 | 0.42 | 2.13 |
| def2-SVP | direct | 1 | CAM-B3LYP | 40.6 | 220.4 | 254.8 | 6.3 | 7.61 | 115.5 | 278.0 | 37 | 0.42 | 2.13 |
| def2-SVP | stored | 24 | PBE0 | 2.61 | 4.38 | 8.16 | 3.1 | 0.59 | 4.64 | 10.3 | 18 | 2.49 | 6.43 |
| def2-SVP | stored | 24 | CAM-B3LYP | 3.10 | 5.88 | 21.1 | 6.8 | 0.61 | 7.64 | 19.4 | 32 | 2.37 | 6.38 |
| def2-TZVP | direct | 24 | PBE0 | 13.5 | 49.2 | 54.1 | 4.0 | 3.00 | 37.2 | 38.6 | 13 | 1.29 | 3.86 |
| def2-TZVP | direct | 24 | CAM-B3LYP | 14.7 | 84.4 | 76.4 | 5.2 | 3.13 | 60.9 | 90.3 | 29 | 1.23 | 3.95 |
| def2-TZVP | direct | 1 | PBE0 | 191.8 | | | | 46.0 | | | | 0.57 | |
| def2-TZVP | direct | 1 | CAM-B3LYP | 215.4 | | | | 50.0 | | | | 0.58 | |

Cholesterol (74 atoms, 650 basis functions), def2-SVP, CAM-B3LYP, direct SCF on 24 cores: PyFock 33.5 s for the SCF (9
iterations), 5.45 s for the gradient and 1.2 GB; PySCF 298 s (8 iterations), 309 s and 5.5 GB. The energies are
-1130.279620368 and -1130.279621069 Ha.

The first run of a new installation also compiles the kernels, which Numba then keeps on disk: a PBE calculation of water
(def2-SVP, direct SCF) takes 161 s with an empty cache and 9 s, mostly the import, from then on (before: 270 s and 10 s).

### 3.2 Scaling with the number of cores

def2-SVP, direct SCF, same machine. Speedup and efficiency (speedup / threads) of the SCF and, after the slash, of the
gradient. The SCF contains the diagonalization and DIIS, which do not scale. With def2-TZVP the
speedup from 1 to 24 cores is 14.2 (PBE0) and 14.7 (CAM-B3LYP) for the SCF and 15.3 and 16.0 for the gradient, an efficiency
of 59 to 67 %.

| Functional | Threads | SCF (s) | Gradient (s) | Speedup | Efficiency |
|---|---|---|---|---|---|
| PBE | 1 | 23.0 | 3.35 | | |
| | 2 | 13.0 | 1.80 | 1.8 / 1.9 | 88 % / 93 % |
| | 4 | 8.39 | 1.25 | 2.7 / 2.7 | 68 % / 67 % |
| | 8 | 5.14 | 0.70 | 4.5 / 4.8 | 56 % / 60 % |
| | 24 | 2.63 | 0.30 | 8.7 / 11.2 | 36 % / 47 % |
| PBE0 | 1 | 34.5 | 7.76 | | |
| | 2 | 18.6 | 4.01 | 1.9 / 1.9 | 93 % / 97 % |
| | 4 | 11.8 | 2.17 | 2.9 / 3.6 | 73 % / 89 % |
| | 8 | 7.05 | 1.48 | 4.9 / 5.2 | 61 % / 66 % |
| | 24 | 3.35 | 0.56 | 10.3 / 13.9 | 43 % / 58 % |
| CAM-B3LYP | 1 | 40.6 | 7.61 | | |
| | 2 | 22.1 | 4.25 | 1.8 / 1.8 | 92 % / 90 % |
| | 4 | 12.6 | 2.17 | 3.2 / 3.5 | 80 % / 88 % |
| | 8 | 7.76 | 1.43 | 5.2 / 5.3 | 65 % / 67 % |
| | 24 | 3.63 | 0.61 | 11.2 / 12.5 | 47 % / 52 % |
| wB97M-V | 1 | 55.2 | 12.2 | | |
| | 2 | 29.1 | 6.14 | 1.9 / 2.0 | 95 % / 100 % |
| | 4 | 15.9 | 3.17 | 3.5 / 3.9 | 87 % / 97 % |
| | 8 | 10.3 | 1.98 | 5.3 / 6.2 | 67 % / 77 % |
| | 24 | 5.00 | 0.88 | 11.0 / 13.9 | 46 % / 58 % |

### 3.3 Laptop

Apple M4, 4 performance cores, def2-SVP, direct SCF:

| Functional | Threads | SCF (s) | Gradient (s) | Speedup | Efficiency | Memory (GB) |
|---|---|---|---|---|---|---|
| PBE0 | 1 | 16.4 | 4.38 | | | 0.52 |
| | 2 | 9.43 | 2.50 | 1.7 / 1.8 | 87 % / 88 % | 0.55 |
| | 4 | 5.67 | 1.47 | 2.9 / 3.0 | 72 % / 74 % | 0.59 |
| CAM-B3LYP | 1 | 21.5 | 4.76 | | | 0.56 |
| | 2 | 13.6 | 2.85 | 1.6 / 1.7 | 79 % / 84 % | 0.56 |
| | 4 | 7.47 | 1.75 | 2.9 / 2.7 | 72 % / 68 % | 0.54 |

One evaluation of the matrices for the converged density on 4 threads, without the rest of the SCF:

| | Before (s) | Now (s) |
|---|---|---|
| J and K | 2.3 | 0.45 |
| J alone (functional without exact exchange) | 2.05 | 0.19 |
| J and K of a range-separated hybrid | 4.3 | 0.65 |
| J and K from the stored integrals | | 0.13 |
| Gradient, J and K | 9.6 | 1.2 |

The store takes 1.7 GB for any of these functionals (before: 2.7 GB, and 4.7 GB for a range-separated hybrid).

### 3.4 GPU

Decane on an NVIDIA A100 (40 GB) with 24 processor threads, against GPU4PySCF 1.7.6 on the same card, both in direct SCF
without density fitting:

| Basis | Functional | SCF PyFock (s) | GPU4PySCF (s) | Ratio | Gradient PyFock (s) | GPU4PySCF (s) | Ratio | Device memory PyFock (GB) | GPU4PySCF (GB) |
|---|---|---|---|---|---|---|---|---|---|
| def2-SVP | PBE0 | 1.17 | 4.19 | 3.6 | 0.35 | 7.03 (a) | | 8.9 | 1.8 |
| def2-SVP | CAM-B3LYP | 2.03 | 5.56 | 2.7 | 0.45 | 0.83 | 1.8 | 6.4 | 1.8 |
| def2-TZVP | PBE0 | 5.75 | 13.4 | 2.3 | 1.64 | 6.37 | 3.9 | 12.8 | 2.0 |
| def2-TZVP | CAM-B3LYP | 6.92 | 18.4 | 2.7 | 2.15 | 4.99 | 2.3 | 12.8 | 2.0 |

(a) Larger than for CAM-B3LYP, so it probably contains the start-up of the first gradient; no ratio is given.

PyFock uses more device memory, most of it for the batches of the exchange-correlation term.

One evaluation of the matrices on a Tesla P100, against 4 threads of the processor next to it and the previous device
kernels, which existed for the gradient only (`scheme_4c2e = 'rys'`), in seconds:

| Basis | Operator of the exchange | J | K | J and K, 4 threads | Gradient of K | 4 threads | Previous device kernels |
|---|---|---|---|---|---|---|---|
| def2-SVP | 1/r | 0.15 | 0.10 | 1.4 | 0.29 | 2.9 | 3.6 |
| def2-SVP | CAM-B3LYP | 0.15 | 0.17 | 2.0 | 0.51 | 2.9 | |
| def2-TZVP | 1/r | 1.40 | 0.92 | 11.4 | 2.9 | 19.6 | 45.9 |
| def2-TZVP | CAM-B3LYP | 1.40 | 1.49 | 17.7 | 4.9 | 18.7 | |

The matrices and gradients of the device agree with those of the processor to 5e-10.

The kernels are compiled for every class of angular momenta when it first occurs, one to two seconds each. The first
calculation of a new installation therefore takes minutes: 48 s for J, 105 s for K and 62 s for the gradient with def2-SVP,
and about twice as much with def2-TZVP. Numba keeps the compiled kernels on disk; later runs need 1.3 s to load them.

## References

1. L. E. McMurchie and E. R. Davidson, J. Comput. Phys. 26, 218 (1978).
2. G. R. Ahmadi and J. Almlöf, Chem. Phys. Lett. 246, 364 (1995).
3. C. A. White and M. Head-Gordon, J. Chem. Phys. 104, 2620 (1996).
4. M. Häser and R. Ahlrichs, J. Comput. Chem. 10, 104 (1989).
5. M. Dupuis, J. Rys, and H. F. King, J. Chem. Phys. 65, 111 (1976).
