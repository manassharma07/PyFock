---
title: Speed and memory
summary: The defaults are fast. These are the settings for when they are not enough.
runs: CPU, [GPU](gpu.md)
examples: ex12 ex26 ex42
notes: df-algo12-multipoles, xc-algo3, df-algo11-benchmarks
keywords: performance slow fast memory out of memory ram cores threads parallel speed up timing benchmark numba compile cache blas omp hpc cluster slurm
---

## Is it only the first run?

The first calculation after an installation or an update compiles the integrals. Numba keeps the result on disk, so run the script a second time before you measure anything.

On a cluster where the home directory is slow or read-only, choose another folder for the compiled code:

```bash
export NUMBA_CACHE_DIR=/scratch/$USER/numba_cache
```

## Cores

```python
dft = DFT(mol, basis, xc='PBE', ncores=8)
```

The default is **one** core. Use the number of physical cores, not of hyperthreads. PyFock limits the threads of the linear algebra library itself. An exception is Apple's Accelerate library, which NumPy 2 uses on macOS and which reads its limit only when Python starts:

```bash
export VECLIB_MAXIMUM_THREADS=4
```

In a batch job, ask for as many cores as you pass to `ncores`.

## Where does the time go?

The end of the output has a table:

```output
-------------------------------------------------------------
Profiling (Wall times in seconds)
-------------------------------------------------------------
Preprocessing                           0.05
Density Fitting                         0.07
DIIS                                    0.01
KS matrix diagonalization               0.01
One electron Integrals (S, T, Vnuc)     0.16
Coulomb Integrals (2c2e + 3c2e)         0.12
Grids construction                      0.01
Exchange-Correlation Term               0.09
Misc.                                   0.09
Complete SCF                            0.62
```

| Large entry | What helps |
|---|---|
| Exchange-Correlation Term | `save_ao_values = True` keeps the basis functions on the grid in memory; a smaller `gridsLevel` for tests |
| Coulomb Integrals | enough memory for all integrals, see below |
| KS matrix diagonalization | a [GPU](gpu.md); [subsystem DFT](subsystem-dft.md) for clusters of molecules |
| Many iterations | [SCF convergence](scf-convergence.md) |

These settings do not change the energy. For decane with PBE/def2-SVP on four cores of a laptop:

| Setting | Time |
|---|---:|
| Defaults | 3.0 s |
| `save_ao_values = True` | 2.2 s |
| `max_memory_ints3c2e = 0` | 5.4 s |

## Too little memory

The three-center integrals of density fitting take most of it. Limit them:

```python
dft.max_memory_ints3c2e = 4        # GB; 0 stores nothing
```

What does not fit is calculated again in every iteration. The most expensive integrals stay in memory, so even a small limit costs less time than one might expect. The setting works on the CPU and on the GPU, and also with hybrid functionals.

For hybrids and Hartree-Fock of large molecules, a [direct SCF with four-center integrals](without-density-fitting.md) needs the least memory of all.

## Many small calculations

Stay in one Python process: the start of Python and the loading of the compiled code take longer than a small molecule. In the ASE calculator this is `run_in_process=True`.

## Reporting timings

`Utils.print_sys_info()` prints the processor, the memory and the versions of the libraries. The developer documentation has [benchmarks](../developers/overview.md) with the settings they were made with.
