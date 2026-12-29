# Cube files of the density and of orbitals

`Utils.write_density_cube` and `Utils.write_orbital_cube` evaluate the electron density or a molecular orbital on
a regular grid around the molecule and write it as a Gaussian cube file, for viewers such as VMD, Avogadro or VESTA.

```python
from pyfock import Utils

energy, dmat = dft.scf()
Utils.write_density_cube(mol, basis, dmat, 'density.cube', nx=100, ny=100, nz=100, ncores=4)

homo = mol.nelectrons // 2 - 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo], 'homo.cube', nx=100, ny=100, nz=100, ncores=4)
```

After a spin-polarized calculation ([spin_polarized.md](spin_polarized.md)) the spin density and the orbitals of each spin
are written in the same way:

```python
energy, dmat_alpha, dmat_beta = dft.scf()
Utils.write_density_cube(mol, basis, dmat_alpha + dmat_beta, 'density.cube', ncores=4)
Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, 'spin_density.cube', ncores=4, quantity='spin density')
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients_alpha[:, dft.nalpha - 1], 'homo_alpha.cube', ncores=4)
```

- `use_gpu=True` evaluates the values on the GPU, whether the SCF ran there or not. Without CuPy or a CUDA device the
  CPU is used and a message is printed.
- `write_orbital_cube` takes a column of `dft.mo_coefficients` from calculations in the Cartesian and in the spherical
  (`dft.sao = True`) basis.
- Both print the sum of the values over the grid: the integral of the density, or the norm of the orbital. The norm
  shows whether the box holds the orbital. The integral of the density is a coarser measure, because a uniform grid
  does not resolve the cores: for water it is 10.09 with 60 points per axis and 9.998 with 100.

The values themselves, as arrays, come from `Integrals.density_on_regular_grid` and
`Integrals.orbital_on_regular_grid` (and the same names with `_cupy`), which take any three axes.

Examples: [ex14_Properties_cube_files.py](../../examples/ex14_Properties_cube_files.py),
[its GPU version](../../examples/gpu/ex14_Properties_cube_files_gpu.py) and
[ex47_Properties_spin_density_cube.py](../../examples/ex47_Properties_spin_density_cube.py).

## The box

The box spans the atoms with 5 Bohr of space on every side. Earlier versions centred a box of this size on the centre
of charge, so an uneven distribution of the charge moved it off the molecule: in ubiquitin one atom was 0.1 Bohr
from a face, and the density there was cut off.

## Method on the CPU

The code is in `pyfock/Integrals/eval_regular_grid.py`. It follows the exchange-correlation algorithm 3
([xc_algo3.md](xc_algo3.md)): compact batches of points, a list of the shells that reach each batch, one Numba
parallel region over a schedule made in advance, and matrix products with one BLAS thread each. A regular grid allows
more:

1. **Boxes.** The batches are boxes of about 4 to 10 points per edge, 1.6 Bohr long where possible. They need no bisection and no list of
   coordinates.
2. **Screening.** The squared distance between a shell and the nearest point of a box is the sum of three
   one-dimensional minima, tabulated per axis. A shell is listed where this distance is within its radial cutoff (the
   cutoff of the exchange-correlation term), and is then evaluated at all points of the box.
3. **Basis functions.** A Gaussian is a product of three one-dimensional factors, so a primitive needs `nx + ny + nz`
   exponentials per box instead of `nx ny nz`. The functions of a shell share the contracted radial part.
4. **Density.** In each box `rho = sum_i chi_i (D chi)_i`. The density matrix is taken in blocks of 32 rows, only from the
   diagonal block to the right, with the off-diagonal part doubled, which halves the matrix products.
5. **Orbitals.** No matrix product is needed. At fixed `(x, y)` the angular parts of a shell add up to one polynomial in
   `z`.

The basis functions are never stored for the whole grid, so the memory beyond the result is a few megabytes per thread.

## Method on the GPU

The code is in `pyfock/Integrals/eval_regular_grid_cupy.py`. The boxes have 8 x 8 x 8 points. The density uses the parts
of the exchange-correlation algorithm 4 ([xc_algo3.md](xc_algo3.md), section 5) that do not depend on the kind of grid: the
grouping of batches into chunks within a memory budget, the gathering of the density-matrix blocks, and the
batched matrix products. The kernels over the points find each point from its box and the three axes, so no list of points
is made on the host or copied. All of it is in double precision.

## The file

The values are written as `13.5E` fields, six per line. The digits are produced by a parallel Numba kernel. They
are the same as those of Python's own formatting: the rare values too close to a tie of the rounding, and those with
three-digit exponents, are passed on to Python.

## Accuracy

Largest absolute error at 6000 random points of the grid, against the sum over all basis functions without any cutoff
(PBE; CPU, atomic units):

| system | density, before | density, now | orbital, before | orbital, now |
|---|---|---|---|---|
| water, def2-SVP | 1.3e-9 | 1.5e-11 | 2.8e-9 | 3.5e-10 |
| decane, def2-SVP | 1.0e-9 | 1.1e-10 | 1.6e-9 | 1.1e-9 |
| decane, def2-TZVP | 9.2e-10 | 1.3e-10 | 1.1e-9 | 6.7e-10 |
| 20 waters, def2-SVP | 1.1e-9 | 5.7e-11 | 2.6e-9 | 1.0e-9 |

"Before" is the previous implementation: every basis function at every point, stored as one matrix, and a double loop
over the functions. The GPU agrees with the CPU to 7e-10 for the densities and 3e-9 for the orbitals of these systems.

PySCF on the same points, from its own SCF (water, PBE/def2-SVP, spherical, 60 x 54 x 48 points): the integral of the
density is 10.33070492 (PyFock 10.33070493), and the norms of the HOMO and the LUMO, 1.00004076 and 1.00067338, are the same in
all digits. The case `tests/short/h2o_pbe_sao_svp_cube` checks these numbers.

## Timings

Whole calls, with the file, after a first call that compiles the kernels.

Apple M4, 80 x 80 x 80 points, times in seconds:

| system | functions | threads | density, before | density, now | orbital, before | orbital, now |
|---|---|---|---|---|---|---|
| decane, def2-SVP | 260 | 1 | 3.21 | 0.140 | 0.75 | 0.052 |
| | | 2 | 1.79 | 0.076 | 0.50 | 0.038 |
| | | 4 | 1.21 | 0.051 | 0.43 | 0.023 |
| decane, def2-TZVP | 492 | 1 | 9.78 | 0.326 | 1.22 | 0.062 |
| | | 2 | 5.53 | 0.168 | 0.73 | 0.033 |
| | | 4 | 3.52 | 0.100 | 0.56 | 0.021 |
| 20 waters, def2-SVP | 500 | 1 | 3.67 | 0.116 | 0.84 | 0.053 |
| | | 2 | 2.10 | 0.061 | 0.56 | 0.030 |
| | | 4 | 1.60 | 0.037 | 0.46 | 0.021 |

The peak memory of the process was 1.2 to 2.3 GB before and is 0.19 GB now, of which 0.15 GB are in use before the call. On
four threads the density calls run 2.7 to 3.3 times faster than on one (parallel efficiency 69 to 81 %), the orbital
calls 2.3 to 3.0 times.

Two Intel Xeon E5-2650 v4 (2.2 GHz, 24 cores together; a whole node, one thread per core) and a Tesla P100,
100 x 100 x 100 points, times in seconds:

| system | functions | threads | density, before | density, now | orbital, before | orbital, now |
|---|---|---|---|---|---|---|
| decane, def2-TZVP | 492 | 1 | 34.8 | 1.48 | 8.30 | 0.447 |
| | | 4 | 12.4 | 0.481 | 3.59 | 0.127 |
| | | 16 | 4.44 | 0.167 | 1.98 | 0.051 |
| | | 24 | 3.54 | 0.121 | 1.82 | 0.060 |
| | | GPU | | 0.122 | | 0.075 |
| 20 waters, def2-SVP | 500 | 1 | 14.7 | 0.623 | 5.92 | 0.345 |
| | | 4 | 6.49 | 0.200 | 2.78 | 0.106 |
| | | 16 | 2.77 | 0.083 | 1.71 | 0.048 |
| | | 24 | 2.28 | 0.057 | 1.78 | 0.037 |
| | | GPU | | 0.099 | | 0.072 |
| 47 waters, def2-SVP | 1175 | 1 | 33.5 | 0.927 | 10.3 | 0.479 |
| | | 4 | 13.4 | 0.291 | 3.97 | 0.157 |
| | | 16 | 5.11 | 0.106 | 2.25 | 0.078 |
| | | 24 | 3.89 | 0.093 | 1.95 | 0.054 |
| | | GPU | | 0.110 | | 0.079 |
| 100 waters, def2-SVP | 2500 | 1 | | 1.51 | | 0.748 |
| | | 4 | | 0.529 | | 0.252 |
| | | 16 | | 0.187 | | 0.110 |
| | | 24 | | 0.154 | | 0.091 |
| | | GPU | | 0.134 | | 0.086 |

The peak memory of the process was 4.3 GB before for 500 functions and 9.7 GB for 1175, and is 0.23 to 0.35 GB now on
the CPU.

The density calls run 2.9 to 3.2 times faster on 4 threads than on one (parallel efficiency 71 to 80 %), 7.5 to 8.9 times on
16 (47 to 56 %) and 9.8 to 12.3 times on 24 (41 to 51 %); the orbital calls 6.1 to 8.8 times on 16. The evaluation itself
scales further: the density of 20 waters takes 489 ms on one thread, 47 ms on 16 (65 %) and 33 ms on 24 (62 %). The rest is
mostly the serial writing of the file (13 MB), about 35 ms with any number of threads. The sum for the printed line, 3 ms,
is not included in this table.

For whole calls the P100 is worth about 8 to 24 of these cores, more for larger systems. The GPU rows format and write the file with 8 CPU threads, which
is most of their time: the evaluation of the density of 20 waters takes 31 ms and that of the orbital 10 ms. A larger
grid does not change this much. 47 waters on 200 x 200 x 200 points:

| | 1 thread | 8 threads | 16 threads | 24 threads | GPU |
|---|---|---|---|---|---|
| density | 5.43 | 1.11 | 0.743 | 0.611 | 0.642 |
| orbital | 2.58 | 0.631 | 0.483 | 0.401 | 0.519 |
