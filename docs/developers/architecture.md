---
title: Architecture
summary: The path of a calculation through the code, and which module does what.
keywords: architecture source code structure modules organization internals where is
---

## Principles

- **Everything is Python.** The integrals and the grid loops are functions that [Numba](https://numba.pydata.org) compiles for the processor or, through CUDA, for the GPU. There is no extension module to build.
- **The classes hold settings and results.** `DFT`, `FDE` and `sDFT` have their settings as attributes, each with a string that documents it. The [API reference](../../api/index.html) is made from these strings.
- **The kernels take arrays.** Functions in `pyfock/Integrals` get NumPy or CuPy arrays, which `Basis` provides, and return arrays. They can be used without `DFT`.
- **One algorithm is the default, the previous ones remain.** `DF_algo` and `XC_algo` select them. The older ones serve as references in tests and benchmarks.

## A calculation, step by step

What `DFT.scf()` does, in this order:

| Step | Where |
|---|---|
| Resolve the functional: name or LibXC numbers → parts, share of exact exchange, nonlocal correlation | [`XC/xcfunc_handler.py`](../../pyfock/XC/xcfunc_handler.py) |
| One-electron integrals: overlap, kinetic energy, nuclear attraction, ECP | `Integrals/overlap_mat_symm.py`, `kin_mat_symm.py`, `nuc_mat_symm.py`, `ecp_mat_symm.py` |
| Starting density from atomic natural orbitals | [`Guess.py`](../../pyfock/Guess.py) |
| Integration grid; points with a negligible density are removed | [`Grids.py`](../../pyfock/Grids.py), `Grids_cupy.py` |
| Three-center integrals and the Coulomb metric | [`Integrals/df_algo12_helpers.py`](../../pyfock/Integrals/df_algo12_helpers.py), which uses `df_algo11_helpers.py` for the near field |
| In every iteration: Coulomb matrix | the same modules |
| ... exact exchange, for hybrids | [`Integrals/df_algo11_exchange.py`](../../pyfock/Integrals/df_algo11_exchange.py) |
| ... or both from four-center integrals | [`Integrals/jk_4c2e.py`](../../pyfock/Integrals/jk_4c2e.py) |
| ... exchange-correlation energy and matrix | [`Integrals/eval_xc_3.py`](../../pyfock/Integrals/eval_xc_3.py), on the GPU `eval_xc_4_cupy.py` |
| ... DIIS, diagonalization, new density | `DFT.py` |
| D3 correction | [`Dispersion.py`](../../pyfock/Dispersion.py) |

A spin-polarized calculation branches off to [`SCF_spin.py`](../../pyfock/SCF_spin.py) after the setup and uses the same kernels.

## The modules

| Module | Content |
|---|---|
| `Mol.py`, `Data.py` | molecule, charge, spin state; element data |
| `Basis.py`, `BasisSets/` | reads basis sets in the TURBOMOLE format, normalizes them and arranges them in arrays; Cartesian ↔ spherical |
| `DFT.py`, `SCF_spin.py` | the SCF for closed and for open shells |
| `DFT_Grad.py`, `DFT_NumGrad.py` | analytical and numerical gradients |
| `ase_calculator.py`, `guess_projection.py` | the ASE calculator, and starting densities along a path |
| `FDE.py`, `sDFT.py`, `Embedding_Helper.py`, `Harris_Helper.py` | embedding, subsystem DFT, their shared parts, the Harris step |
| `Integrals/` | integrals, density fitting, exchange-correlation matrices and their gradients |
| `XC/` | functionals: `pointwise.py` for one grid point inside a kernel, array versions for the older algorithms and the GPU, `kinetic.py` for the kinetic-energy functionals |
| `Charges.py`, `Localization.py` | charges of the atoms and localized orbitals, with their kernels in `Charges_Helper.py` and `Localization_Helper.py` |
| `Utils/` | cube files, system information |
| `PBC_ring.py`, `PBC_torus.py` | periodic systems bent into rings |

A file that ends in `_cupy.py` is the GPU version of the file with the same name. `_cuda_kernels.py` and `_cuda_core.py` hold the CUDA functions that it calls. `_helpers.py` holds the compiled kernels of a module.

## Conventions

- **Units:** Hartree and Bohr inside; Angstrom only in `Mol` for input and output, eV and Angstrom in the ASE calculator.
- **Matrices** are over Cartesian basis functions, in the order of the shells in `Basis`. With `sao = True`, the SCF projects onto the spherical functions; the density matrix that `scf()` returns is in the Cartesian functions in both cases.
- **Density matrix:** `dmat[i, j]` is the sum over the occupied orbitals of occupation × `C[i] C[j]`. For a closed shell the occupation is 2.
- **Threads:** a kernel uses the number of Numba threads that `DFT` sets from `ncores`. While Numba works, BLAS is limited to one thread, and the other way round.

## Pitfalls

- **Stale Numba caches.** Numba notices a change in the file of a function, but not in a function that it calls from another file. After such an edit, delete the `__pycache__` folder of the caller, or set `NUMBA_CACHE_DIR` to a new folder.
- **Matrix products inside compiled functions.** Numba calls the BLAS of SciPy. Keep it at one thread inside a parallel loop.
- **CuPy frees memory late.** Release large arrays and call `cp.get_default_memory_pool().free_all_blocks()` before a step that needs the whole card.
- **The printed output is an interface.** The tests read numbers from it. Add lines, but do not change existing ones.

## Adding a functional

1. Write the energy and its derivatives for one grid point as an `@njit` function, see [`XC/pointwise.py`](../../pyfock/XC/pointwise.py), and [`XC/pointwise_spin.py`](../../pyfock/XC/pointwise_spin.py) for open shells.
2. Register the name, the LibXC number, the family and the reference in [`XC/xcfunc_handler.py`](../../pyfock/XC/xcfunc_handler.py). The table in the [user guide](../guide/functionals.md) follows from there.
3. Add the GPU version in [`XC/pointwise_cupy.py`](../../pyfock/XC/pointwise_cupy.py).
4. Add a test in `tests/short` with an independent reference value.

## Adding a setting

Set the attribute in `__init__` and write a string below it. State the default, the unit and when to change it. The string appears in the [API reference](../../api/index.html) after the next `python3 docs/build.py`. To put it into a certain group there, add its name to [`docs/settings_groups.txt`](../settings_groups.txt).
