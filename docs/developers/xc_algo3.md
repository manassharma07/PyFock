# XC_algo=3: the exchange-correlation term on the CPU (and XC_algo=4, the same on the GPU)

`XC_algo=3` is the default CPU algorithm for the exchange-correlation (XC) energy, potential
matrix and nuclear gradient. Its GPU counterpart, `XC_algo=4`, works on the same grid plan and is the
GPU default; it is described in [section 5](#5-xc_algo4-the-same-plan-on-the-gpu). Code of the CPU
algorithm: `pyfock/Integrals/eval_xc_3.py` (driver and
grid plan), `pyfock/Integrals/eval_xc_3_helpers.py` (Numba kernels), `pyfock/Integrals/eval_xc_grad_3.py`
(gradient) and `pyfock/XC/pointwise.py` (point-wise meta-GGA and PW91 functionals). It needs
nothing beyond NumPy, SciPy (whose BLAS the kernels call) and Numba, like the rest of PyFock.

```python
dft_obj.XC_algo = 3            # the default on the CPU; 2 and 1 are the previous algorithms
dft_obj.save_ao_values = True  # optional: keep the basis functions on the grid between iterations
```

## 1. Why algorithm 2 was slow and did not scale

Algorithm 2 (`eval_xc_2`) cuts the grid into batches of 5000 consecutive points and gives each
batch, in a joblib thread, the list of basis functions whose radial cutoff reaches at least one of
its points. Three things limit it:

1. **Batch size.** A batch of 5000 points of the box-sorted grid spans a region that is reached by
   about three times as many functions as a single point (307 on average against 111 for the
   47-water cluster in def2-SVP). The two dense matrix products per batch, `ao @ D` for the density
   and `aow^T @ ao` for the potential, scale with the square of that number, so they are about an
   order of magnitude larger than they need to be.
2. **Basis function values.** Every function was evaluated separately, with a `pow` and an `exp`
   per primitive and point; the six Cartesian components of a d shell recomputed the same
   exponentials six times. On one core this was 30 of the 44 seconds of a PBE evaluation.
3. **Threads.** The joblib workers run NumPy, `numexpr` (with its own thread pool) and `opt_einsum`
   on transposed views; the GIL, the nested thread pools and the memory traffic of the per-batch
   temporaries roughly triple the per-thread work at 24 threads. The speed-up from 1 to 24 cores
   was 6.9x (28% efficiency) without the AO cache and 2.5x (10%) with it.

## 2. What algorithm 3 does

**Leaves.** The grid is ordered by recursive median bisection (a k-d tree, longest extent first)
into *leaves* of at most 256 points (`leaf_size`), spatially compact in every region of the grid.
Each leaf gets the list of shells whose cutoff sphere reaches one of its points: a bounding sphere
of the leaf settles most shells, the few that straddle the cutoff are checked point by point, so
the criterion is exactly the one of algorithm 2 at the finer granularity. For the 47-water cluster
a leaf holds 156 points and 135 basis functions on average (the per-point count is 111); algorithm 2
had 307 per batch.

**Macro blocks.** Sixteen consecutive leaves (a sub-tree) form a macro block; the block gathers its
sub-matrix of the density matrix once and accumulates its part of the potential matrix once, so the
leaves work on L2/L3-resident copies with relative indices.

**One parallel region.** The macro blocks are assigned to the threads in advance (longest processing
time first, with a cost model of 4 k n² flops per leaf for the matrix products plus a linear term), and
a single Numba `prange` over the threads does everything: basis function values and gradients (shell
by shell, the exponentials shared by the Cartesian components, primitives dropped point by point
once `alpha r² > 46`), the density, the functional, and the two matrix products per leaf, which call
BLAS through `np.dot` with one BLAS thread each. No Python runs inside the region; the per-thread
workspaces are allocated once per grid and reused.

**Density from the orbitals.** `DFT.scf` passes the occupied orbitals along with the density matrix
(`density_factor`). On the leaves where they are fewer than the basis functions, a meta-GGA takes the density, its
gradient and the kinetic energy density from the values and gradients of the orbitals: 4 products with `nocc` columns
instead of 4 with `n`. LDA and GGA need only one product with the density matrix, so they switch at `n > nocc` and
`n > 4 nocc`. The results agree to the last digits. XC term of decane (41 occupied orbitals, 356 956 points, Apple M4):

| Functional | Basis | Functions per leaf | Threads | Density matrix (s) | Orbitals (s) |
|---|---|---|---|---|---|
| LDA | def2-SVP | 104 | 1 | 0.61 | 0.50 |
| Meta-GGA (SCAN) | def2-SVP | 104 | 1 | 1.73 | 1.31 |
| LDA | def2-TZVP | 193 | 4 | 0.45 | 0.33 |
| GGA (PBE) | def2-TZVP | 193 | 4 | 0.52 | 0.48 |
| Meta-GGA (SCAN) | def2-TZVP | 193 | 4 | 1.65 | 1.07 |

**Deterministic assembly.** Every macro block writes its unsymmetrized potential-matrix contribution
`M` (with `V = M + M^T`) into its own slot of a flat store; the full matrix is assembled afterwards
by row bands, each band written by one thread in a fixed order. The result is bit-for-bit
independent of the number of threads, and no thread writes to another thread's rows. The gradient
kernel does the same with per-block slots of the per-function gradient and of the grid-translation
term.

**Functionals.** All natively implemented functionals are evaluated inside the kernel in a single
pass over the grid: LDA and GGA functionals through their Numba implementations (VWN, VWN-RPA, PW,
B88 and LYP were Numba-compiled for this), the meta-GGAs (TPSS, M06-L, r2SCAN, TASK) and PW91
correlation point by point through `pyfock/XC/pointwise.py`, scalar transcriptions of the array
implementations with the same derivatives: analytic for the meta-GGAs (section 4.1), complex-step for PW91
(the array versions remain for CuPy; `tests/test_eval_xc_3.py` checks that the two agree). Global hybrids
use their semilocal components. LibXC functionals (`use_libxc=True`) are evaluated on the whole grid between
two passes of the kernel (density, then potential), the functional itself chunked over the threads.

**AO cache.** With `save_ao_values=True` the values (LDA) or values and gradients (GGA, meta-GGA)
of the basis functions are kept leaf by leaf in exactly the layout the kernel reads, so the cache
holds only the per-leaf lists (135 functions per point here against 307 in the per-batch cache of
algorithm 2) and is used without any copying. Since the recomputation is cheap, the cache pays off
only where memory bandwidth per core is ample (few cores); on a workstation whose 24 threads share
the memory bus it can be slower than recomputing (see the benchmarks).

**Gradient.** `eval_xc_grad_3` uses the same plan with the basis functions' first and second
derivatives (`grid_response=True` and the same Pulay, translation and Becke-weight terms as
`eval_xc_grad_2`). `DFT_Grad` reuses the plan the SCF built.

**Accuracy.** Compared with an evaluation without any screening, the energies agree to ~5e-9 Ha for
the 47-water cluster (-433 Ha of XC energy); the difference comes from the tails of the functions
beyond their 1e-9 cutoff radius, which algorithm 2 includes for the functions of a batch and
algorithm 3 drops point by point. Algorithms 2 and 3 agree to 1e-8 Ha in the XC energy, 1e-8 in the
potential matrix elements and 1e-9 Ha/Bohr in the forces (SCF energies to 1e-10 Ha).

## 3. Benchmarks

All numbers from `frey` (AMD Threadripper PRO 5975WX, 32 cores, 24 threads used unless stated;
single DDR4 channel populated, ~17 GB/s memory bandwidth, which matters for the cache mode),
Python 3.12, NumPy 2.5, SciPy 1.18 (OpenBLAS), Numba 0.68. System: `water_cluster_47.xyz`
(141 atoms) in def2-SVP (1175 Cartesian functions), density-fitted with def2-universal-jfit,
the default grid (1.28 million points after pruning), SCF to 1e-7 Ha. Scripts:
`benchmarks_tests/benchmark_xc_term.py` and the SCF input of the README quick start.

### 3.1 Complete SCF runs (24 threads)

| functional | algorithm | AO cache | XC term, all iterations | complete SCF | peak RSS |
|---|---|---|---|---|---|
| PBE | 2 | off | 74.3 s | 95.5 s | 6.5 GB |
| PBE | **3** | off | **5.0 s** (15.0x) | 26.8 s | 3.9 GB |
| PBE | 2 | on | 51.2 s | 75.6 s | 17.8 GB |
| PBE | **3** | on | **7.5 s** (6.8x) | 31.7 s | 9.2 GB |
| LDA (SVWN) | 2 | off | 42.9 s | 64.3 s | 5.7 GB |
| LDA (SVWN) | **3** | off | **4.2 s** (10.3x) | 25.1 s | 3.9 GB |
| LDA (SVWN) | 2 | on | 30.1 s | 51.9 s | 8.4 GB |
| LDA (SVWN) | **3** | on | **4.0 s** (7.5x) | 25.2 s | 5.2 GB |
| r2SCAN | 2 | off | 149.4 s | 167.4 s | 7.6 GB |
| r2SCAN | **3** | off | **7.9 s** (18.8x) | 25.2 s | 3.9 GB |
| r2SCAN | 2 | on | 132.2 s | 152.6 s | 18.6 GB |
| r2SCAN | **3** | on | **9.5 s** (14.0x) | 28.6 s | 9.2 GB |

(15 SCF iterations for LDA and PBE, 10 for r2SCAN; the energies of the two algorithms agree to
5e-9 Ha (LDA, PBE) and 2e-8 Ha (r2SCAN).) The whole SCF is 2.6x (LDA), 3.6x (PBE) and 6.6x
(r2SCAN) faster; the rest is the density-fitted Coulomb term, which algorithm 3 does not touch.

### 3.2 The XC term alone on the converged density

Best of three evaluations of energy and potential matrix (the `Exchange-Correlation Term` of one
SCF iteration), PBE:

| threads | algo 2 | algo 2, cache | algo 3 | algo 3, cache |
|---|---|---|---|---|
| 1 | 43.80 s | 12.77 s | 4.89 s | 2.70 s |
| 2 | 22.83 s | 6.87 s | 2.45 s | 1.38 s |
| 4 | 12.16 s | 4.20 s | 1.24 s | 0.76 s |
| 8 | 7.43 s | 3.28 s | 0.70 s | 0.64 s |
| 12 | | | 0.49 s | 0.53 s |
| 16 | 5.25 s | 3.18 s | 0.40 s | 0.61 s |
| 24 | 6.37 s | 5.15 s | 0.30 s | 0.58 s |

Speed-up of algorithm 3 over algorithm 2 without the cache: 9.0x on one thread, 21x on 24. The
parallel efficiency of algorithm 3 from 1 to 24 threads is 68% measured naively
(T1 / (24 T24)), 87% at 8 threads. Twenty-four *independent* single-thread copies of the kernel
run 1.19x slower each than one copy alone on this machine (clock speed and shared caches), which
caps the naive efficiency of any code at 84%; relative to that, algorithm 3 reaches 81%. The
remaining loss is the global lock of OpenBLAS around concurrent single-threaded `dgemm` calls
(see section 4) and the assembly of the matrix (5%). Algorithm 2 scales to 6.9x on 24 threads
(29% efficiency; 2.5x with the cache).

The cache mode of algorithm 3 streams 5.5 GB of basis function values per evaluation (algorithm
2: 15 GB): on this machine's 17 GB/s it is bandwidth-bound beyond 8 threads and slower than
recomputing, while on one thread it saves the 2.2 s of basis function evaluation. The cache of
algorithm 3 takes 2.7x less memory than that of algorithm 2 (5.5 GB against 15 GB for PBE; 1.4 GB
against 3.7 GB for an LDA).

| functional | threads | algo 2 | algo 3 | speed-up | algo 2, cache | algo 3, cache |
|---|---|---|---|---|---|---|
| LDA | 1 | 19.02 s | 4.39 s | 4.3x | 9.81 s | 2.25 s |
| LDA | 24 | 3.27 s | 0.31 s | 10.5x | 1.98 s | 0.20 s |
| PBE | 1 | 43.80 s | 4.89 s | 9.0x | 12.77 s | 2.70 s |
| PBE | 24 | 6.37 s | 0.30 s | 21x | 5.15 s | 0.58 s |
| r2SCAN | 1 | 78.02 s | 11.79 s | 6.6x | 53.96 s | 9.64 s |
| r2SCAN | 24 | 15.08 s | 0.72 s | 21x | 11.87 s | 1.06 s |

### 3.3 On a laptop (Apple M4, macOS, Python 3.9, NumPy 1.26, Numba 0.60)

`water_cluster_20.xyz` (60 atoms, 500 functions, 555k points), XC term alone, best of three:

| functional | threads | algo 2 | algo 3 | speed-up |
|---|---|---|---|---|
| PBE | 1 | 7.18 s | 1.52 s | 4.7x |
| PBE | 4 | 2.58 s | 0.38 s | 6.8x |
| PBE | 8 | 1.97 s | 0.27 s | 7.4x |
| PBE, cache | 8 | 1.16 s | 0.21 s | 5.6x |
| LDA | 8 | 1.10 s | 0.27 s | 4.1x |
| r2SCAN | 8 | 4.65 s | 0.98 s | 4.7x |

The 4-thread run of algorithm 3 scales perfectly (1.52 s / 4 = 0.38 s); the M4 has four performance
and six efficiency cores, and the static schedule gives every thread the same work, so beyond four
threads the slow cores set the pace (the cache mode helps here, where memory bandwidth is ample).
The smaller system also has shorter per-batch lists in algorithm 2 (its disadvantage grows with
the system size).

### 3.4 Nuclear gradient (XC contribution, fixed grid, 24 threads)

| functional | algo 2 | algo 3 | speed-up |
|---|---|---|---|
| LDA | 4.9 s | 0.32 s | 15x |
| PBE | 19.3 s | 0.70 s | 28x |
| r2SCAN | 27.9 s | 1.46 s | 19x |
| PBE, 1 thread | 94.2 s | 7.34 s | 12.8x |

With `grid_response=True` the XC gradient of PBE takes 8.4 s instead of 191 s; of these, 7.1 s are
the Becke weight derivatives (`Grids.becke_weight_gradient`), which both algorithms share. The
per-function gradients of the two algorithms agree to 1e-9, the per-atom XC forces to 2e-9 Ha/Bohr,
and the translation-invariance defect of the grid-response gradient is identical (2e-13 Ha/Bohr).


## 4. Notes

* **BLAS lock.** `np.dot` inside the Numba kernel calls SciPy's OpenBLAS with one thread. OpenBLAS
  serializes concurrent calls from different threads behind a global lock: 24 threads calling the
  leaf-sized `dgemm` back to back each see a 20x longer call. Inside the kernel the matrix products
  are a quarter of the work, so the effect is a few per cent at 24 threads, but it is what keeps the
  measured efficiency below the hardware cap. A lock-free Numba matrix kernel would remove it (at a
  lower per-core rate).

* `blocksize`, `list_nonzero_indices`, `count_nonzero_indices` are accepted by `eval_xc_3` for
  compatibility with `eval_xc_2` and ignored; the plan (`Integrals.eval_xc_3.build_xc_plan`) is built
  once per grid, in the SCF preprocessing, and memoized for direct calls on the same grid arrays.
* `xc_bf_screen=False` evaluates every shell on every leaf (for checking the screening only).
* Spin-polarized densities have their own drivers on the same plan, `eval_xc_3_spin` on the CPU and `eval_xc_4_spin_cupy`
  on the GPU (see `docs/developers/spin_polarized.md`); the other algorithms do not support them.
* The benchmark harness is `benchmarks_tests/benchmark_xc_term.py`.
* The meta-GGA timings of section 3 were measured with the earlier finite-difference potentials (section 4.1).

### 4.1 Functional derivatives of the meta-GGAs

The native meta-GGAs have analytic first derivatives, by the chain rule through their dimensionless
variables: TPSS (Tao, Perdew, Staroverov and Scuseria, Phys. Rev. Lett. 91, 146401 (2003)), M06-L (Zhao and
Truhlar, J. Chem. Phys. 125, 194101 (2006)), r2SCAN (Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020))
and TASK exchange (Aschebrock and Kuemmel, Phys. Rev. Research 1, 033082 (2019)). The array versions are in
`pyfock/XC/mgga_*.py`, the point-by-point ones in `pyfock/XC/pointwise.py`. They agree with LibXC to 3e-10
relative to the energy per particle.

They replace central differences of the energy expression, whose steps had fixed lower limits (1e-8 in
`rho`, 1e-13 or 1e-11 in `sigma`). At densities of 1e-7 to 1e-5 such a step is a sizeable fraction of the
variable itself, and the potential there was wrong; with purely relative steps the errors below shrink by
two to six orders of magnitude. With a wrong potential the SCF does not converge to the minimum of the
energy, which the analytical nuclear gradient assumes. For water with def2-SVP, before and now:

| | TPSS | M06-L | r2SCAN | TASK |
|---|---|---|---|---|
| potential matrix, largest error of an element, before | 8e-6 | 4e-5 | 4e-4 | 2e-5 |
| the same, now | < 1e-11 | < 1e-11 | < 1e-11 | < 1e-11 |
| gradient, analytical - finite difference (Ha/Bohr), before | 1.5e-7 | 1.8e-6 | 2.0e-5 | 1.8e-6 |
| the same, now | 2.5e-7 | 2.9e-7 | 9.7e-7 | 2.2e-7 |
| time per grid point, before | 446 ns | 331 ns | 612 ns | 171 ns |
| the same, now (PBE: 65 ns) | 135 ns | 87 ns | 145 ns | 56 ns |

The errors of the potential are those of the exchange or the correlation functional, whichever is larger. The
finite differences of the total energy use a fixed grid, a step of 1e-3 Bohr and `conv_crit` 1e-11. For
M06-L and r2SCAN the remaining difference is their truncation error: it grows with the square of the step,
and extrapolated to a step of zero the gradients agree to 8e-8 Ha/Bohr. For TPSS it is the floor of the
comparison, which is the same for PBE (2.5e-7) and for TPSS from LibXC, whose gradient is identical.

The times per point are those of exchange and correlation together (TASK: exchange) on one thread of an
Apple M4. In a Kohn-Sham calculation the functional is a small part of the XC term, in subsystem DFT with
meta-GGA subsystems it is the largest one (def2-SVP, Apple M4, second run of a process):

| (H2O)20 | PBE | TPSS | M06-L | r2SCAN |
|---|---|---|---|---|
| XC term, 1 thread, before | 1.34 s | 3.58 s | 3.51 s | 3.71 s |
| XC term, 1 thread, now | 1.38 s | 3.39 s | 3.39 s | 3.41 s |
| XC term, 2 threads, now | 0.68 s | 1.81 s | 1.85 s | 1.88 s |
| XC term, 4 threads, now | 0.40 s | 1.07 s | 1.05 s | 1.10 s |
| speedup (efficiency) on 4 threads, now | 3.5 (87 %) | 3.2 (79 %) | 3.2 (81 %) | 3.1 (78 %) |
| complete sDFT calculation, 4 threads, before | 2.4 s | 9.2 s | 8.9 s | 11.3 s |
| complete sDFT calculation, 4 threads, now | 2.7 s | 5.9 s | 5.7 s | 6.1 s |


## 5. XC_algo=4: the same plan on the GPU

`XC_algo=4` is the GPU default (`DFT(..., use_gpu=True)`); `XC_algo=3` on the GPU still selects the
previous GPU algorithm (`Integrals.eval_xc_3_cupy`). Code: `pyfock/Integrals/eval_xc_4_cupy.py` (driver,
device copy of the plan, chunks, cuBLAS calls), `pyfock/Integrals/eval_xc_4_cuda_kernels.py` (Numba CUDA
kernels) and `pyfock/Integrals/eval_xc_grad_4_cupy.py` (gradient).

```python
dft = DFT(mol, basis, auxbasis, xc='PBE', use_gpu=True)   # XC_algo=4 and dynamic precision by default
Exc, V = Integrals.eval_xc_4_cupy(basis, dmat, weights, coords, funcid, plan=plan, precision=cupy.float32)
```

### 5.1 Why the previous GPU algorithm was slow

`eval_xc_3_cupy` cuts the grid into fixed batches of 20480 consecutive points and screens each batch as a
whole (`nonzero_ao_indices_cupy`), so a batch carries every function that reaches any of its points: for
the 47-water cluster 428 on average, against 135 per leaf of the CPU algorithm 3 (626 against ~140 for
139 waters), and the cost of the two matrix products per point grows with the square of that number. Every batch then goes through a dozen
separate CuPy operations and Numba launches (AO values, `ao @ D`, the reductions, the functional on the
batch, the weighted products, `z @ ao`, the scatter into V with fancy indexing), and the functional is
called once per batch. On an A100 this path is bound by the launch latency rather than by arithmetic:
single precision is only 10% faster than double.

### 5.2 What algorithm 4 does

**The plan of algorithm 3.** The grid is partitioned by the CPU plan (`build_xc_plan`: k-d tree leaves of at
most 256 points with their shell lists; built on the host in the SCF preprocessing and reused by
`DFT_Grad`); its arrays, the per-leaf function lists and the shell data go to the device once
(`gpu_plan_data`, memoized on the plan).

**Chunks and strided-batched GEMMs.** Each leaf is padded to `kpad x npad` (points x functions, multiples
of 8, zero in the padding). The leaves are sorted by their padded shape and cut into *chunks* that fit a
memory budget (30% of the free device memory, at most 4 GB of work arrays). A chunk is one flat buffer per
quantity, leaf after leaf; every kernel covers a whole chunk in one launch (its blocks are the tiles of all
the chunk's leaves, mapped to their leaf by a tile table), and the leaves of equal shape are one
`cublas{D,S}gemmStridedBatched` call. A 47-water evaluation is a handful of kernel launches and a few dozen
GEMM calls instead of hundreds of launches.

**Per chunk: pass 1, the functional, pass 2.** Pass 1 evaluates the basis functions of a chunk (values, and
gradients for a GGA or meta-GGA) with the *shell-warp* kernel: one block per tile of 32 points x 32
functions of a leaf. The functions of a tile form runs of whole or partial shells (a leaf lists the
functions of a shell together); every warp takes runs and its lanes the 32 points, so the radial part (the
contraction and its derivative) is evaluated once per shell and point and scaled per function (the
contraction coefficients of a shell's functions differ only by a factor), and the lanes of a warp share the
shell's data, its number of primitives and mostly its cutoff test. The tile goes out through shared memory,
so every write covers consecutive functions. Pass 1 then gathers the leaves' blocks of the density matrix,
forms `F = chi D` (and `H_c = d_c chi D` for tau) with batched GEMMs and reduces the density, its gradient
and tau with one warp per point into arrays of the chunk's own points. The functional is pointwise, so it is
evaluated on those (the CuPy implementations of the native functionals, hybrids through their semilocal
components; pylibxc on the host with `use_libxc=True`), and pass 2 contracts the basis functions of pass 1,
still in memory, with its derivatives (`Bm = f0 chi + f . grad chi`, plus `gt d_c chi` for a meta-GGA),
forms `M = chi^T Bm` with a batched GEMM and adds the upper triangle of `M + M^T` to the potential matrix
with atomic additions. The basis functions are evaluated once per evaluation, and the device memory stays
within one chunk's work arrays whatever the size of the system; the price is one functional call per chunk
(a few for a large grid). Section 5.5 describes how this replaced the first version (one functional call on
the whole grid, the basis functions evaluated again in pass 2).

**The arithmetic of the CPU.** The basis functions are evaluated exactly as by `_eval_ao_block`: a shell
beyond its radial cutoff is zero at a point, a primitive with `alpha r^2 > 46` is dropped, so the energies
agree with the CPU algorithm 3 to the last digits (not only to the ~1e-8 of the previous GPU algorithm,
which evaluates the tails of every function of a batch).

**Precision.** With `precision=cupy.float32` (the dynamic precision of the SCF: single precision until the
relative energy change between iterations drops below 5e-7) the basis functions, the density-matrix blocks
and the GEMMs are single precision; the point-to-shell offsets come from single-precision coordinates
relative to the centre of each leaf (a few Bohr, so ~1e-6 Bohr of error), which leaves no double-precision
operation in the kernels (GeForce cards run those at 1/64 of the single-precision rate). The sums across
the functions of a point, the functional, the energy and the accumulated potential matrix stay double.
Single precision moves the XC energy of the 47-water cluster by ~2e-5 Ha (the previous GPU algorithm in
single precision: 1e-4 Ha).

**Gradient.** `eval_xc_grad_4_cupy` uses the same plan and chunks: the density and the functional on the
whole grid, then per chunk the basis functions with their first and second derivatives (and
`W = cr chi + cg . grad chi` in the same kernel), `F`, `W D` and `H` as batched GEMMs, the Pulay term with
one thread per function of a leaf and the translation term of the grid response with one warp per point.
The Becke weight derivatives of the grid response stay on the host (`Grids.becke_weight_gradient`), as for
every algorithm. `DFT_Grad` uses it after a GPU SCF with `XC_algo=4` (the GPU default) and reuses the plan of
the SCF; on the CPU it uses algorithm 3. A gradient on the GPU also takes algorithm 4 when the DFT object
records no algorithm (a density matrix set by hand) and after a CPU SCF with algorithm 3; an algorithm chosen
explicitly otherwise (`XC_algo` 1-3 for a GPU SCF, 1 or 2 for a CPU SCF) keeps the older GPU gradient.

**Determinism.** The potential matrix and the per-function gradient are accumulated with atomic additions,
so their last bits (1e-16 relative) can differ between runs; the CPU algorithm 3 is bitwise reproducible.

**AO cache (`save_ao_values`).** With `DFT.save_ao_values = True` (`eval_xc_4_cupy(..., ao_cache=True)`)
the basis functions of every chunk (values, and gradients for a GGA or meta-GGA, padded as in the chunk
buffers) stay on the device between evaluations: the first evaluation stores them, the next ones skip their
evaluation in pass 1 (pass 2 reuses the chunk's basis functions in any case). The cache holds one precision; with dynamic precision the double-precision cache replaces the
single-precision one at the switch. It is built only when it fits beside the work arrays of the largest chunk
(otherwise the basis functions are recomputed, with one note) and released at the end of the SCF; not with
Skala. The energies are unchanged (pass 1 reads the very values it would compute) and the potential matrices
agree to the last bits. On the RTX 5070 one evaluation is 1.14-1.24x faster with it (PBE, 10-47 waters,
double and single precision; 1.35-1.5x before pass 2 reused the basis functions of pass 1;
`benchmarks_tests/xc_algo4_gpu_water/ao_cache_gpu`), but the cache grows with the
grid: 0.75 / 2.0 / 5.8 / 10.4 / 20.0 GB in double precision for 10 / 20 / 47 / 76 / 139 waters (half of
that in single precision). It is meant for small systems: the double-precision cache of 47 waters already
does not fit beside the work arrays on the 12 GB card. The benchmarks below do not use it.

### 5.3 Validation

`tests/test_eval_xc_4_cupy.py` (GPU) checks algorithm 4 against the CPU algorithm 3 on the same plan, against
the previous GPU algorithm, with many small chunks, and through complete SCF runs and forces, and the AO
cache against the evaluation without it (both precisions, the switch of precision, the fallback, an SCF); the GPU
regression case `tests/gpu/h2o_pbe_cao_svp_xc4_df_algo_11` checks a complete SCF against the CPU reference.
On an A100 (ara) the optimized code of section 5.5 passes them and `tests/test_grids_cupy.py`; in that run (with
`tests/test_eval_xc_3.py`: 82 passed, 2 skipped) the only failures are two r2SCAN checks of the CPU algorithm 3
on another number of threads (potential matrix 2.3e-10 against a limit of 1e-10, as on HEAD; gradient 6.4e-9
against 4.5e-9). Differences measured on an RTX 5070 (two water molecules, def2-SVP, a random density matrix, unless stated):

| quantity | LDA, PBE | B3LYP | TPSS | r2SCAN |
|---|---|---|---|---|
| XC energy, double precision | 1e-14 Ha | 2e-12 Ha | < 1e-14 Ha | < 1e-14 Ha |
| potential matrix, double precision | 1e-15 | 9e-14 | 3e-12 | 3e-10 |
| XC energy, single precision | 5e-6 Ha | 4e-6 Ha | 6e-6 Ha | 6e-6 Ha |
| per-function gradient (`dexc_dbf`) | 1e-14 | 2e-13 | 2e-11 | 5e-9 |
| grid-response atom term | 2e-13 | 1e-12 | 5e-11 | 9e-9 |

The meta-GGA columns are the differences between the CuPy functionals and their Numba transcriptions
(both still differentiated their energy expressions by finite differences then), not of the quadrature. On the converged
density of the 47-water cluster the XC energy of algorithm 4 equals that of the CPU algorithm 3 to 6e-14 Ha
and its potential matrix to 4e-15 in double precision (2e-5 Ha and 6e-7 in single precision; the previous
GPU algorithm in single precision: 1e-4 Ha and 3e-5); the previous GPU algorithm in double precision differs
from both by 5.5e-9 Ha, the contribution of the basis-function tails it evaluates beyond their cutoff
radius. Complete SCF runs with dynamic precision converge in the same number of iterations as the CPU and
to the same energy: 10 waters PBE/def2-SVP 3e-12 Ha from the CPU algorithm 3 (forces 2e-9 Ha/Bohr; the
previous GPU algorithm: 3e-11 Ha); two waters in CAO and SAO with PBE, LDA, B3LYP and TPSS below 1e-8 Ha and
1e-6 Ha/Bohr (the test's thresholds).

### 5.4 Benchmarks

Water clusters, PBE/def2-SVP (Cartesian), def2-universal-jfit, DF_algo 12, grid level 3 pruned by the
starting density, SCF to 1e-7 Ha; GPU runs with dynamic precision (the GPU default); 4 CPU threads in every
run. "XC term" is one evaluation of the energy and potential matrix on the converged density, best of three
after two warm-ups; the SCF times are single runs after a warm-up SCF. The runs, their logs and the scripts
are in `benchmarks_tests/xc_algo4_gpu_water` (`collect.py` builds `results/tables.md`).

**RTX 5070 against 4 threads of a Core i9-12900K.**

| waters | functions | points | CPU algo 3 | GPU algo 3 fp64 / fp32 | GPU algo 4 fp64 / fp32 | algo 4 vs CPU (fp64 / fp32) |
|---|---|---|---|---|---|---|
| 10 | 250 | 286,913 | 0.140 s | 0.230 / 0.086 s | 0.054 / 0.010 s | 2.6x / 14x |
| 20 | 500 | 555,128 | 0.411 s | 0.849 / 0.214 s | 0.158 / 0.024 s | 2.6x / 17x |
| 32 | 800 | 876,840 | 0.813 s | 1.788 / 0.376 s | 0.299 / 0.040 s | 2.7x / 20x |
| 47 | 1175 | 1,276,726 | 1.297 s | 3.427 / 0.632 s | 0.471 / 0.065 s | 2.8x / 20x |
| 76 | 1900 | 2,048,975 | 2.392 s | 9.327 / 1.217 s | 0.848 / 0.105 s | 2.8x / 23x |

| waters | complete SCF: CPU / GPU algo 3 / GPU algo 4 | XC term of the SCF: CPU / GPU algo 3 / GPU algo 4 | E(GPU algo 4) - E(CPU) |
|---|---|---|---|
| 10 | 3.6 / 2.6 / 1.2 s | 1.83 / 1.75 / 0.37 s | 1e-13 Ha |
| 20 | 10.9 / 7.7 / 3.4 s | 5.35 / 5.40 / 1.01 s | 2e-12 Ha |
| 32 | 25.2 / 20.0 / 8.1 s | 12.1 / 14.3 / 2.35 s | 2e-11 Ha |
| 47 | 46.7 / 39.7 / 16.1 s | 19.8 / 26.4 / 3.58 s | 6e-12 Ha |
| 76 | 110 / 122 / 46.0 s | 41.5 / 79.8 / 8.10 s | 2e-10 Ha |

The SCFs take the same number of iterations on both devices. Over the previous GPU algorithm, the XC term is
4.5-11x faster in double and 9-12x in single precision; the gain grows with the system, because the
functions per batch of the previous algorithm grow with the system while those per leaf do not. A GeForce
card runs double precision at 1/64 of its single-precision rate: in double precision the batched GEMMs run
at ~75% of that rate (0.30 of the 0.47 s for 47 waters), so the double-precision iterations of the SCF cost
seven times the single-precision ones, and the rest of the SCF (density fitting, DIIS, diagonalization, the
density pruning of the grid; all double precision) now takes four fifths of the GPU run.

The XC contribution to the gradient (PBE, fixed grid, double precision; `xc_gradient/run.py`, best of two after
two warm-ups) on the same machine:

| waters | CPU algo 3, 4 threads | previous GPU gradient (`eval_xc_grad_2_cupy`) | GPU algo 4 | max. force difference to the CPU: previous / algo 4 |
|---|---|---|---|---|
| 10 | 0.154 s | 0.264 s | 0.075 s | 2e-9 / 2e-14 Ha/Bohr |
| 20 | 0.454 s | 0.947 s | 0.297 s | 2e-9 / 3e-14 Ha/Bohr |
| 47 | 1.441 s | 3.748 s | 0.736 s | 2e-9 / 3e-14 Ha/Bohr |
| 76 | 2.690 s | 11.03 s | 1.276 s | 2e-9 / 6e-14 Ha/Bohr |

With the grid response the Becke weight derivatives, evaluated on the host for every algorithm, dominate
(20 waters: 2.97 s on the CPU, 2.66 s with algorithm 4).

On the A100 the same gradient takes 0.013 / 0.028 / 0.077 / 0.132 / 0.269 s for 10 / 20 / 47 / 76 / 139 waters:
12x / 16x / 19x / 20x faster than the i9 on 4 threads (10-76 waters), 15-18x faster than the previous GPU
gradient on the same card (0.18 / 0.43 / 1.25 / 2.34 / 4.78 s) and 56-99x faster than the 4 Xeon cores of
the GPU node.

**Fused density pass.** `eval_xc_4_cupy.FUSED_DENSITY = True` makes the density pass of a GGA store only the
basis function values (the GEMM operand) and evaluate their gradients inside the density reduction instead
of storing and reading them back (a quarter of the AO memory traffic). It gives the same numbers (energies to
the last digit, gradients to 4e-15) but no gain: on the RTX 5070 the recomputation costs more than the traffic
it saves in double precision (0.50 instead of 0.46 s for 47 waters) and the same in single precision, on the
A100 the two are equal at 47 waters (0.051 s) and the fused pass is 1-3% slower at 139 waters (0.171 / 0.151
instead of 0.169 / 0.147 s in double / single precision). It is off by default, and since the optimization of section 5.5 it only
concerns the density pass of the gradient: the energy evaluation keeps the gradients, which pass 2 reuses.

**A100 80GB PCIe (ara, 4 host cores) against 4 threads of the i9-12900K (the reference CPU; the 4-core
Xeon E5-2650 v4 of an ara node is 2.2-2.3x slower than it, so the speed-ups over that CPU are larger).**

| waters | XC term: i9 CPU / A100 algo 4 fp64 / fp32 | speed-up fp64 / fp32 | A100 algo 3 fp64 / fp32 (before) | complete SCF: i9 CPU / A100 algo 3 / A100 algo 4 | XC term of the SCF: i9 CPU / A100 algo 3 / A100 algo 4 |
|---|---|---|---|---|---|
| 10 | 0.140 / 0.0090 / 0.0090 s | 16x / 16x | 0.118 / 0.118 s | 3.6 / 2.9 / 1.1 s | 1.83 / 2.01 / 0.15 s |
| 20 | 0.411 / 0.0189 / 0.0184 s | 22x / 22x | 0.231 / 0.225 s | 10.9 / 5.4 / 2.4 s | 5.35 / 3.46 / 0.30 s |
| 32 | 0.813 / 0.0315 / 0.0294 s | 26x / 28x | 0.393 / 0.379 s | 25.2 / 10.4 / 4.7 s | 12.1 / 6.39 / 0.50 s |
| 47 | 1.297 / 0.0514 / 0.0474 s | 25x / 27x | 0.594 / 0.561 s | 46.7 / 16.0 / 7.8 s | 19.8 / 9.09 / 0.79 s |
| 76 | 2.392 / 0.0850 / 0.0754 s | 28x / 32x | 1.040 / 0.957 s | 110 / 32.4 / 16.0 s | 41.5 / 17.2 / 1.41 s |
| 100 | 3.413 / 0.1197 / 0.1087 s | 29x / 31x | 1.362 / 1.246 s | 165 / 46.8 / 24.9 s | 51.6 / 19.6 / 1.74 s |
| 139 | 4.959 / 0.1686 / 0.1473 s | 29x / 34x | 2.022 / 1.839 s | 295 / 75.2 / 43.6 s | 77.7 / 29.0 / 2.38 s |

From 32 waters on, the XC term of algorithm 4 on the A100 is 25-29x faster than the 4-thread CPU in double
precision and 27-34x in single precision, and 11-13x faster than the previous GPU algorithm on the same card
(whose single-precision evaluation is still 11x slower than the double-precision one of algorithm 4: it is
bound by its many small launches, not by arithmetic); the small clusters do not fill the card
(9 ms for 287,000 points). Over a complete SCF with dynamic precision the XC term is 24-33x faster than on
the CPU. The SCF energies equal the CPU's to 4e-10 Ha (139 waters) and below, in the same number of
iterations. The complete SCF is 1.7-2.7x faster than before on the A100 and 3-7x faster than on the CPU: of
the 43.6 s of the 139-water SCF (75.2 s before), the XC term is 2.4 s and the grid build 0.8 s; the
density-fitted Coulomb integrals take 20.5 s, the fits 5.5 s, the diagonalization 5.0 s and the plan of the
XC term 1.2 s (built on the host, here four Broadwell cores).

**Against the CPU with `save_ao_values`.** The tables above compare with the CPU algorithm 3 recomputing the
basis functions in every iteration. Keeping them (`save_ao_values`, 0.7 / 1.9 / 3.6 / 5.5 / 9.9 GB of host
memory for 10 / 20 / 32 / 47 / 76 waters) makes its XC term 1.6-1.9x faster on the i9 (4 threads) and the
complete SCF 1.11-1.18x, with the same energies and iterations. The GPU runs stay without their AO cache.
At 100 and 139 waters the cache (13 and 19 GB) does not fit into the 32 GB of the PC beside the SCF. On the 4
Xeon cores of an ara node (all clusters, `runs/ara_cpu4_xc3_cache_*`) the cache makes one XC evaluation
1.8-1.9x faster (1.6-2.0x over the SCF) and the complete SCF 1.08-1.40x, and the cached i9 is 2.0-2.3x faster
than the cached Xeon on the XC term. (At 32 waters the separate evaluation of the cached Xeon run, 1.58 s, was
slower than the cached iterations of its own SCF, 1.0 s: an outlier of that node; it is left out of the ranges.)

| waters | XC term: i9 without / with the AO cache | A100 algo 4 fp64 / fp32 against the cached i9 | XC term of the SCF: cached i9 / A100 | complete SCF: cached i9 / A100 | time per SCF iteration: cached i9 / A100 |
|---|---|---|---|---|---|
| 10 | 0.140 / 0.075 s | 8.4x / 8.3x | 1.0 / 0.15 s (6.5x) | 3.2 / 1.1 s (2.9x) | 0.123 / 0.046 s (2.7x) |
| 20 | 0.411 / 0.222 s | 11.8x / 12.1x | 2.9 / 0.30 s (9.7x) | 9.8 / 2.4 s (4.1x) | 0.352 / 0.070 s (5.0x) |
| 32 | 0.813 / 0.458 s | 14.5x / 15.6x | 7.1 / 0.50 s (14x) | 21.9 / 4.7 s (4.7x) | 0.770 / 0.110 s (7.0x) |
| 47 | 1.297 / 0.756 s | 14.7x / 15.9x | 11.6 / 0.79 s (15x) | 40.7 / 7.8 s (5.2x) | 1.361 / 0.170 s (8.0x) |
| 76 | 2.392 / 1.468 s | 17.3x / 19.5x | 26.1 / 1.41 s (19x) | 93.2 / 16.0 s (5.8x) | 3.249 / 0.328 s (9.9x) |

Against this reference the XC term of algorithm 4 on the A100 is 15-17x faster in double and 16-20x in single
precision from 32 waters on (14-19x over an SCF with dynamic precision), short of the 25x it reaches against
the CPU without the cache. An SCF iteration takes 3-10x less time than on the cached CPU (12x less than on the
uncached one at 100 and 139 waters): with the XC term on the GPU the iterations are dominated by the density
fit of the Coulomb term and the diagonalization. The time per iteration is the mean of the iteration times
PyFock prints for the timed SCF. `results/scf_wall_time_bars.png` (`plot_bars.py`) shows the time per iteration
and the complete SCF on all four devices.

### 5.5 Optimization of the first version

Against the CPU with `save_ao_values` (section 5.4) the first version of algorithm 4 fell short of 25x, so it
was profiled. On the A100, 76 waters in double precision, the two AO kernels took 48 of 92 ms (pass 1: 27.7,
pass 2: 20.7 ms), the GEMMs 22, the density 9, the functional 6 ms, and single precision was barely faster: the
AO kernels were bound by latency, not by arithmetic. Five changes followed, each checked against the CPU
algorithm 3 with `tests/test_eval_xc_4_cupy.py` and timed with `benchmarks_tests/xc_algo4_gpu_water/xc4_opt`:

1. **Per-chunk passes.** The first version evaluated the functional once on the whole grid between the two
   passes and therefore had to evaluate the basis functions again in pass 2. The functional is pointwise, so
   it now runs on each chunk's points, and pass 2 forms `Bm` from the basis functions of pass 1, still in
   memory (`bm_from_ao_kernel`, a memory-bound kernel). This needs no memory beyond the chunk's work arrays.
2. **Shell-warp AO kernel** (`ao_shell_kernel`, section 5.2): the radial part once per shell and point
   instead of once per function (def2-SVP water: 12 shells, 25 functions) and no divergence between the
   shells of a warp. The double-precision variant runs 8 warps per block, because its 34 KB tile buffer
   limits the blocks per multiprocessor; the single-precision variant runs 4.
3. **Compile-time variants.** The AO kernel (number of components, gradient weight), the density kernel and
   the `Bm` kernel are compiled per number of components or functional family, so each holds only the
   registers of its own path (AO kernel: 76 -> 52 registers in double, 60 -> 40 in single precision).
4. **Functionals without synchronization.** The CuPy functionals (`pyfock/XC/*.py`) zeroed NaNs with
   `x[cp.isnan(x)] = 0`, a boolean-mask assignment with several kernels and a device synchronization (six per
   PBE call). `cp.copyto(x, 0.0, where=cp.isnan(x))` does the same in one kernel. PBE on 340,000 points:
   2.46 -> 1.96 ms on the RTX 5070. This applies to every GPU XC algorithm.
5. **Chunk budget per precision.** A single-precision chunk now holds twice the leaves of a double-precision
   one, and the cap of the work arrays is 8 GB (was 4; the 30%-of-free-memory limit decides on smaller
   cards). Fewer chunks mean fewer functional calls, which matters for functionals made of many small
   kernels: r2SCAN, 47 waters, single precision, 198 -> 169 ms with 2 chunks instead of 4.

RTX 5070, PBE (one evaluation: best of three; SCF: the `local_gpu_xc4_opt` runs against `local_gpu_xc4`):

| waters | XC term fp64: before / after | fp32: before / after | XC term over the SCF | time per SCF iteration | complete SCF |
|---|---|---|---|---|---|
| 10 | 53.5 / 38.8 ms | 9.7 / 7.7 ms | 0.37 / 0.29 s | 0.062 / 0.052 s | 1.2 / 1.2 s |
| 20 | 158.0 / 123.6 ms | 23.5 / 19.3 ms | 1.01 / 0.84 s | 0.151 / 0.135 s | 3.4 / 3.2 s |
| 32 | 299.1 / 235.9 ms | 40.1 / 32.9 ms | 2.35 / 1.98 s | 0.330 / 0.304 s | 8.1 / 7.6 s |
| 47 | 471.1 / 375.2 ms | 65.2 / 53.6 ms | 3.58 / 2.98 s | 0.678 / 0.633 s | 16.1 / 15.2 s |
| 76 | 848.4 / 710.8 ms | 105.0 / 89.1 ms | 8.10 / 6.75 s | 1.961 / 1.853 s | 46.0 / 43.8 s |

The XC term is 16-27% faster in double and 18-21% in single precision; the SCFs take the same iterations and
end within 1e-10 Ha of the CPU, as before. Against the i9 with `save_ao_values` one single-precision evaluation
is now 10-16.5x faster. On this card the double-precision GEMMs dominate the double-precision iterations, so
the XC term over an SCF is 3.3-3.9x faster than on the cached CPU.

A100 80GB PCIe, before / after (`runs/ara_gpu_xc4_opt_*` against `runs/ara_gpu_xc4_*`), and the speed-up of
the optimized version over the i9 on 4 threads with `save_ao_values` (100 and 139 waters: the i9 without the
cache, which does not fit into its memory):

| waters | XC term fp64 | XC term fp32 | XC term over the SCF | speed-up over the i9: fp64 / fp32 / over the SCF |
|---|---|---|---|---|
| 10 | 9.0 / 5.7 ms | 9.0 / 5.4 ms | 0.15 / 0.15 s | 13.1x / 13.9x / 6.5x |
| 20 | 18.9 / 14.6 ms | 18.4 / 13.1 ms | 0.30 / 0.21 s | 15.2x / 17.0x / 13.9x |
| 32 | 31.5 / 25.2 ms | 29.4 / 21.0 ms | 0.50 / 0.40 s | 18.1x / 21.8x / 17.8x |
| 47 | 51.4 / 42.1 ms | 47.4 / 35.3 ms | 0.79 / 0.64 s | 18.0x / 21.4x / 18.1x |
| 76 | 85.0 / 69.0 ms | 75.4 / 55.5 ms | 1.41 / 1.14 s | 21.3x / 26.5x / 22.9x |
| 100 | 119.7 / 101.6 ms | 108.7 / 84.2 ms | 1.74 / 1.47 s | (no cache: 33.6x / 40.6x / 35.1x) |
| 139 | 168.6 / 141.1 ms | 147.3 / 110.6 ms | 2.38 / 1.92 s | (no cache: 35.1x / 44.8x / 40.5x) |

On the A100 the XC term is 16-36% faster in double and 25-40% in single precision, with the same iterations and
energies (within 3e-10 Ha of the CPU). Against the CPU with `save_ao_values` the 25x target is reached by the
single-precision evaluation at 76 waters (26.5x); double precision and the XC term over an SCF with dynamic
precision reach 21-23x there and 18-22x at 32-47 waters. At 76 waters in double precision the evaluation
(74 ms with the stream synchronized after every phase) is now the AO kernel 22.5 ms (14.9 in single
precision), the GEMMs 22 ms (about half of the card's double-precision peak), `Bm` 10 ms and the density 9 ms
(both close to the memory bandwidth), the functional 5 ms and the scatter 4 ms. The remaining lever is the
double-precision AO kernel, which runs at about a third of the occupancy of the single-precision one.

Against the 4 Xeon cores of an ara node with `save_ao_values` (the CPU of the A100's own cluster, from 2016)
the optimized A100 is 30-44x faster in double and 32-56x in single precision on one evaluation, and from 20
waters on 36-54x on the XC term over the SCF, 12-20x per SCF iteration and 9-12x on the complete SCF (10
waters: 16.5x, 5.8x and 5.9x).
