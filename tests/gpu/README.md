# GPU tests

Same layout as `tests/short`: `input.py`, `test` and `output.ref.txt` next to the geometry.
Each input is a CPU case with `use_gpu=True`. Every `test` lists `"requires": ["cupy"]`, so
the case is reported as SKIPPED where CuPy or a CUDA device is missing (PyFock would otherwise
quietly run on the CPU).

The reference output of a GPU case is the CPU run of the same input, with `use_gpu=False`. A GPU
case therefore checks that the GPU code reproduces the CPU:

- total energy within 1e-7 Ha;
- energy terms within 1e-5 Ha;
- gradients within 1e-6 Ha/Bohr.

Grid point counts are not compared, because the GPU generates and prunes the grid itself. Where
the CPU case has PySCF values, the GPU case checks the same numbers.

Every natively implemented functional has a case, because each has its own CuPy kernel.

The Harris step has two cases for its two solvers: `h2o_trimer_sdft_*_harris` diagonalizes the
Kohn-Sham matrix, and `h2o_47_sdft_*_harris` is large enough for the eigenvalue sum without a
diagonalization. `h2o_dimer_fde_*_harris` covers the step of FDE, which evaluates every integral anew.

`h2o_pbe_sao_svp_cube` covers the density and the orbitals on the regular grid of a cube file, which have kernels of
their own (`pyfock/Integrals/eval_regular_grid_cupy.py`).

The range-separated hybrids (`*camb3lyp*`, `*lcblyp*`, `*wb97*`) add the long-range exchange, with density fitting and
from four-center integrals (`*_no_df*`, which evaluate the Coulomb and exchange matrices and their gradient with the
kernels of `pyfock/Integrals/jk_4c2e_cupy.py`), and `*mv*`, `*mrv*`, `*vv10*` the double sum of the nonlocal correlation.

The open-shell cases (`ch3_radical_*`, `o2_*`, `no_radical_*`, `*_cation_*`, the atoms, `*_free_spin_moment`,
`*_broken_symmetry`, `*_spin_polarized`) are the spin-polarized cases of `tests/short`. They cover the SCF of two spin
densities on the device (`pyfock/SCF_spin.py`), its exchange-correlation term for every native functional
(`pyfock/Integrals/eval_xc_4_spin_cupy.py`, `pyfock/XC/pointwise_spin_cupy.py`), the exchange of each spin with and
without density fitting, the gradients of all of these (`*_gradient*`, one with the grid response), the free spin
moment, level shift and damping (also for a closed shell, `h2o_pbe_sao_svp_level_shift_damping`), the cube file of the
spin density and the ASE calculator (`*_ase_*`).

Most cases use the GPU defaults: `XC_algo` 4, and `DF_algo` 12 (11 with exact exchange). The
older paths are kept by:

- `*_xc3_*` and `h2o_lda_*`: `XC_algo` 3 (fixed batches);
- `*_df_algo_10` and `*_df_algo_11*`: `DF_algo` 10 and 11, with and without stored
  three-center integrals.

Run:

```text
python3 tests/test gpu --ncores 4
python3 tests/test gpu --case '*gradient*'
```

On Windows machines where CuPy cannot compile its CUB kernels (no `cl.exe` on `PATH`), set
`CUPY_ACCELERATORS=` (empty) first; see `docs/developers/df_algo11_gpu.md`. Integral-level GPU checks are in
`tests/test_*_cupy.py` and `tests/test_*_gpu.py` (pytest).

To make a reference output on a machine without a GPU, run the input with `use_gpu=False` and save
its output as `output.ref.txt`.
