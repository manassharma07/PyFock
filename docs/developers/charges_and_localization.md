# Charges and localized orbitals

`pyfock.Charges` divides the electrons between the atoms (Mulliken, Löwdin, Bader) and `pyfock.Localization` rotates the occupied
orbitals into bonds, lone pairs and cores (Boys, Pipek-Mezey, Edmiston-Ruedenberg). How to use them is in the user guide:
[charges](../guide/charges-and-dipoles.md#atomic-charges), [localized orbitals](../guide/localized-orbitals.md).

| File | Content |
|---|---|
| `Charges.py` | `mulliken`, `lowdin`, `bader`, the tables they print |
| `Charges_Helper.py` | Numba kernels of the Bader basins |
| `Localization.py` | `boys`, `pipek_mezey`, `edmiston_ruedenberg`, the integrals of Edmiston-Ruedenberg |
| `Localization_Helper.py` | Numba kernels: moment integrals, rotations of pairs, integral transformation |

Both run on the CPU, for closed and open shells, with Cartesian and spherical functions, and accept CuPy arrays.

## Löwdin charges and Cartesian functions

`S^1/2` depends on the orientation of the molecule if the functions of a shell are not orthonormal among themselves, as the
Cartesian d functions (Bruhn, Davidson, Mayer and Clark, Int. J. Quantum Chem. 106, 2065 (2006)). The functions of every shell are
therefore orthonormalized first. For spherical functions this changes nothing. The Löwdin charges of water with def2-TZVP and Cartesian
functions are the same to 1e-6 after a random rotation of the molecule.

A density matrix of a `sao = True` calculation comes in Cartesian functions as well. `lowdin` recognizes that it contains
spherical functions only and analyzes it in these, so the charges are those of a spherical code.

## Bader charges

The basin of an atom is the region from which the paths of steepest ascent of the density lead to its nucleus (Bader, *Atoms in
Molecules*, Oxford 1990). As proposed by Rodríguez et al. (J. Comput. Chem. 30, 1082 (2009)), the integration grid of the DFT code is
used: every grid point is assigned to the atom where its path ends, and its weight times the density is added there. No surfaces
are constructed.

1. **Density and gradient at all points**, in leaves of up to 128 neighbouring points: the shells that reach the leaf, their
   values, and one matrix product with their block of the density matrix.
2. **Maxima at the nuclei.** With Gaussian functions the maximum at a hydrogen atom in a polar bond is about 0.1 Bohr away
   from the nucleus (water, def2-SVP). Newton steps from the nucleus lead to it. An atom without a maximum within 0.4 Bohr has no
   basin.
3. **Capture regions.** Around every maximum a region is constructed that no path can leave. All points inside are done, and so is
   every path that enters it. Let `t` be the angle between the gradient and the direction to the maximum. While the path advances by
   `ds`, `ln r` falls by `cos t ds / r`, and the direction changes by at most `sin t ds / r`. So a path stays inside
   `r < R(direction)` if `t` is below `t_max` in the region and `ln R` changes by less than `cot t_max` per radian. The
   largest such region is `R = min_b r_b exp(cot t_max * angle(b))` over the grid points `b` with a larger angle than `t_max`. `R` is
   stored for 864 directions. `t_max` is 60 degrees, and `R` is reduced by 10 %, because the grid only samples the density.
4. **Paths.** `dr/ds = grad rho / |grad rho|` is integrated for the other points with the embedded Runge-Kutta pair 3(2) of Bogacki
   and Shampine, with a step of its own for every path and an estimated error of 1e-3 Bohr per step. The paths of a leaf advance
   together, so that every stage is one evaluation as in step 1. A path that has stopped at a stationary point is moved aside
   once, which takes it off a saddle point. If it comes back, it has found a maximum away from the nuclei.

An atom with an effective core potential has no maximum at the nucleus: its valence density is largest on a shell. Everything within
1 Bohr, or 0.3 times the distance to the nearest atom, belongs to it.

The capture regions change nothing in the result (1e-9 electrons for 20 waters against spheres of 0.3 Bohr) and halve the
time compared with paths that end at such small spheres. With looser settings (`t_max` of 73 degrees, or a reduction by 5 %) charges of 20 waters
changed by 0.001 on a grid of level 2.

**Tried and dropped.** Following only the outermost points of cells of 32 to 512 points, and assigning the whole cell if they agree,
saved 40 % of the paths but no time, because the remaining points are scattered and make poor batches. The charges changed by up
to 0.004.

**Pitfalls.** The capture regions must be centred on the maximum, not on the nucleus. Around the nucleus, the points of the finer grids
that lie between the two shrink the region of hydrogen to nothing: 20 waters then took 28 s instead of 7 s at level 4. The
kernels work in buffers that are allocated once per thread. With new arrays in every evaluation the speedup of decane on four
threads was 1.95 instead of 2.7 (level 4).

### Accuracy

The error comes from the grid: the density jumps to zero at the surface of a basin, and the grid samples this surface with
few points. Largest error of a charge (PBE/def2-SVP, spherical functions) against an independent integration along 590 rays
around every nucleus, with the ends of the basin located by bisection
(`tests/pyscf_references/atomic_charges.py`, itself accurate to about 0.0007):

| Level | 2 | 3 | 4 | 5 (default) | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H2O | 0.0008 | 0.0007 | 0.0014 | 0.0003 | 0.0004 | 0.0008 | 0.0006 | 0.0004 |
| CH3 | 0.0057 | 0.0078 | 0.0052 | 0.0018 | 0.0022 | 0.0035 | 0.0014 | 0.0011 |
| HI (ECP) | 0.0045 | 0.0011 | 0.0075 | 0.0019 | 0.0042 | 0.0022 | 0.0024 | 0.0016 |

The Mulliken and Löwdin charges and spin populations of these molecules agree with PySCF to 4e-6.

## Localized orbitals

All three schemes maximize `L = sum_i |v_ii|^2`, where `v_ij` is a vector that belongs to a pair of orbitals:

| Scheme | `v_ij` | Reference |
|---|---|---|
| Boys | the dipole integrals `<i|r|j>`; equivalent to the smallest sum of spreads | Boys, Rev. Mod. Phys. 32, 296 (1960); Foster and Boys, ibid. 300 |
| Pipek-Mezey | the charges of the product on the atoms, Mulliken or Löwdin | Pipek and Mezey, J. Chem. Phys. 90, 4916 (1989) |
| Edmiston-Ruedenberg | the density-fitted `L^-1 (P|ij)`, so that `v_ij . v_kl = (ij|kl)` | Edmiston and Ruedenberg, Rev. Mod. Phys. 35, 457 (1963) |

A rotation of two orbitals by the angle `g` changes `L` by `A (1 - cos 4g) + B sin 4g` with `A = |v_ij|^2 - |v_ii - v_jj|^2 / 4` and
`B = (v_ii - v_jj) . v_ij`, so its best angle is known in closed form. A sweep rotates every pair once.

- **Threads.** The pairs of a sweep are ordered like the rounds of a tournament. The pairs of a round share no orbital, so they are
  rotated at the same time. The result is the same for any number of threads.
- **Start.** Orbitals from the pivoted Cholesky decomposition of the density matrix (Aquilante, Pedersen, Sánchez de Merás and Koch,
  J. Chem. Phys. 125, 174101 (2006)). Edmiston-Ruedenberg starts from Boys orbitals.
- **Convergence** is measured by what a sweep adds to `L` per orbital (`conv_crit`, 1e-10 atomic units). The largest angle
  is no measure: where all angles are equally good, as for the two π orbitals of N2, it is arbitrary in every sweep. Rotations that
  cannot matter for this threshold are left out.
- **Boys and Pipek-Mezey** never form the matrices `v_ij`. They rotate the columns of `C` and `S C` (or of `C` and `r C` in the basis of the
  orbitals), at `n^2 N` operations per sweep.
- **Edmiston-Ruedenberg** evaluates the three-center integrals shell pair by shell pair with the kernel of `DF_algo = 11`, and transforms them
  at once, so integrals over basis functions are never stored. The vectors `v_ij` are kept for the pairs with a Schwarz bound above 1e-5. If
  a pair that was left out overlaps at the end, the vectors are evaluated again. A tighter bound (1e-8), together with tighter
  thresholds for the integrals, changes the energy of decane and of 20 waters by less than 1e-8 Ha.

### Pipek-Mezey and orbitals on one atom

The squared charges are the same for any rotation among orbitals that lie on one atom only. Their mixture is then decided by small tails
on other atoms. The oxygen cores of CO2 (def2-SVP) have a spread of 0.218 Bohr² with spherical functions and Mulliken charges, 0.062 with
Löwdin charges, 0.064 with Cartesian functions, and 0.057 in Boys orbitals. For a single atom the functional is constant, and the
result is the randomly rotated start. The guide recommends to localize the valence orbitals only.

### Saddle points

Rotations of pairs stop where every single pair is at its best. This can be a saddle point, from which only a combined rotation of
three orbitals leads on. Symmetric starting orbitals lead there: the valence orbitals of benzene ended at a sum of spreads
of 48.73 Bohr² with σ and π orbitals, instead of 47.47 with bent bonds. The orbitals are therefore rotated a little at the
start, by random angles that are the same in every run (`SHAKE`, `SHAKE_ER`).

The functional can also have several maxima. For ethylene, benzene, CO2, N2 (Boys, Pipek-Mezey) and CO2, N2O, C2H2, allene, formic
acid, ozone, butadiene and benzene (Edmiston-Ruedenberg), the result was the best one found from 12 random starting points. There
is no guarantee of this for a large molecule. CO2 is the hard case for Edmiston-Ruedenberg, with around a hundred sweeps.

### Accuracy

PBE/def2-SVP, against PySCF integrals and a general optimizer (BFGS on all rotation angles from six random starts,
`tests/pyscf_references/localized_orbitals.py`):

| | Water, spherical | Difference | Benzene, valence, Cartesian | Difference |
|---|---:|---:|---:|---:|
| Boys, sum of spreads (Bohr²) | 6.83877214 | -2e-6 | 47.46626324 | 1e-6 |
| Pipek-Mezey, squared Mulliken charges | 4.03968982 | -7e-8 | 7.42040341 | -7e-6 |
| Pipek-Mezey, squared Löwdin charges | 3.81005329 | 4e-8 | 6.50192913 | -2e-7 |
| Edmiston-Ruedenberg, self-repulsion (Ha) | 8.25204555 | 5e-7 | 9.77975975 | -3e-8 |

The largest difference comes from the orbitals of the SCF: with `strict_schwarz = False` it is 5e-7.

## Timings

Apple M4 (4 performance cores, no fan), PBE/def2-SVP with spherical functions, best of three runs (one for runs of more than 10 s),
without compilation. Measured with `benchmarks_tests/benchmark_charges_localization.py`. For comparison: the SCF takes about 3 s for
decane (250 functions, 41 orbitals) and 12 s for 20 waters (480 functions, 100 orbitals) on four threads.

| | | 1 thread (s) | 2 threads (s) | 4 threads (s) | Speedup | Efficiency on 4 | Memory (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| decane | Mulliken | 0.001 | 0.001 | 0.002 | – | – | 1 |
| decane | Löwdin | 0.018 | 0.016 | 0.019 | – | – | 5 |
| decane | Bader | 15.0 | 8.23 | 5.02 | 1.8, 3.0 | 75 % | 272 |
| decane | Boys | 0.011 | 0.013 | 0.021 | – | – | 3 |
| decane | Pipek-Mezey | 0.012 | 0.015 | 0.022 | – | – | 3 |
| decane | Edmiston-Ruedenberg | 1.45 | 1.07 | 0.82 | 1.4, 1.8 | 44 % | 174 |
| 20 waters | Mulliken | 0.004 | 0.005 | 0.006 | – | – | 2 |
| 20 waters | Löwdin | 0.072 | 0.059 | 0.074 | – | – | 35 |
| 20 waters | Bader | 31.6 | 17.6 | 11.0 | 1.8, 2.9 | 72 % | 336 |
| 20 waters | Boys | 0.044 | 0.051 | 0.076 | – | – | 11 |
| 20 waters | Pipek-Mezey | 0.040 | 0.037 | 0.061 | – | – | 2 |
| 20 waters | Edmiston-Ruedenberg | 9.29 | 7.06 | 5.37 | 1.3, 1.7 | 43 % | 620 |

For independent work without memory traffic, this machine reaches speedups of 1.9 and 3.0 on two and four threads. The memory is what the
function needs on top of the SCF. Edmiston-Ruedenberg keeps 8 bytes times the number of overlapping pairs times the number of auxiliary
functions; for 20 waters all 5050 pairs overlap. The rotations of its vectors are limited by the memory bandwidth. Boys and
Pipek-Mezey of molecules of this size run on one thread, because starting threads takes longer than the work of a round.

## Not done

- No GPU version. Bader charges of a large molecule would gain from it.
- Intrinsic atomic orbitals, and a method made for the empty orbitals.
- Delocalization indices and critical points of the density.
