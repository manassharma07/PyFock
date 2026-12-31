# MP2 and coupled cluster

`pyfock.MP2` and `pyfock.CCSD` calculate correlation energies from the orbitals of a Hartree-Fock calculation. How to use them is in
the [user guide](../guide/mp2-and-coupled-cluster.md).

| File | Content |
|---|---|
| `Correlation_Helper.py` | what the methods share: orbitals, frozen core, auxiliary basis set, fitted integrals over the orbitals |
| `MP2.py`, `MP2_Helper.py` | MP2 for closed and open shells; the MP2 density for the natural orbitals |
| `CCSD.py` | the class `CCSD`, the equations of an iteration, DIIS |
| `CCSD_Helper.py` | kernels: matrix products, ladder, rings, reordering of four-index arrays, the triples |

CPU only. CCSD and CCSD(T) for closed shells only. No forces.

## Fitted integrals

All integrals are products of vectors, `(pq|rs) = B_pq . B_rs` with `B_pq = L^-1 (Q|pq)` and the Cholesky factor `L` of the metric of
the auxiliary functions (Vahtras, Almlöf and Feyereisen, Chem. Phys. Lett. 213, 514 (1993)). The auxiliary functions are spherical.
The default set follows the angular momentum of the orbital basis: def2-SVP-rifit up to d functions, def2-TZVPP-rifit up to f,
def2-QZVPP-rifit beyond.

`three_center_rows` evaluates the three-center integrals with the kernels of DF_algo 11, every pair of shells once, for as many shells as
fit into a buffer of 0.5 GB (`ROW_BUFFER`). `half_transform` then transforms the first index, one shell `mu` per thread, so that
no two threads write to the same place. CCSD transforms all orbitals in the same pass and gets the integrals with one and with two
virtual indices from it.

For a Hartree-Fock calculation without density fitting the orbitals are exact, and only the correlation energy is fitted.

## MP2

`(ia|jb)` for one orbital `i` and a few orbitals `j` is one matrix product, after which the energies of these pairs are added up and the
integrals are forgotten (Weigend and Häser, Theor. Chem. Acc. 97, 331 (1997)). The memory is that of the fitted integrals. With
`precision = 'mixed'` the product is in single precision and the sum in double precision.

SCS-MP2: Grimme, J. Chem. Phys. 118, 9095 (2003). SOS-MP2: Jung, Lochan, Dutoi and Head-Gordon, J. Chem. Phys. 121, 9793 (2004).

## CCSD

Indices i, j, k, l are occupied and a, b, c, d virtual orbitals. The singles are absorbed into the integrals
(Koch et al., Chem. Phys. Lett. 228, 233 (1994)), which with density fitting costs only operations on the vectors:

```text
D_ki = B_ki + sum_c t_i^c B_kc
D_ac = B_ac - sum_k t_k^a B_kc
D_ai = B_ai + sum_c t_i^c B_ac - sum_k t_k^a D_ki
```

The Fock matrix `F` is dressed in the same way. The doubles enter in three matrices with the compound indices (ia) and (jb):
`T = t_ij^ab`, `S = t_ij^ba` and `U = 2T - S`; `X = (ib|ja)` and `J_(ia)(kc) = D_ki . D_ac` are integrals of the same shape.

```text
Z_ia  = sum_jb U_(ia)(jb) B_jb
G_bc  = F_bc - sum_k Z_kb . B_kc
G_kj  = F_kj + sum_c B_kc . Z_jc

R_i^a = F_ai + sum_c D_ac . Z_ic - sum_k Z_ka . D_ki + sum_kc U_(ia)(kc) F_kc

R_ij^ab = (D_ai + Z_ia) . (D_bj + Z_jb)                                     driver and Coulomb-type rings
        + sum_cd (ac|bd) t_ij^cd, dressed                                   ladder
        + Y_ij^ab + Y_ji^ba
Y_ij^ab = 1/2 sum_kl W_ij^kl t_kl^ab + sum_c t_ij^ac G_bc - sum_k t_ik^ab G_kj
        + [T (X (S - T) - J)^T]_(ia)(jb) - [S (J - S X / 2)^T]_(ib)(ja)     exchange-type rings
```

New amplitudes are `R` divided by the differences of the orbital energies. The driver is evaluated as the bare integrals in double
precision plus the change due to `D - B + Z` in the working precision, so the rounding error of single precision is relative to the
smaller number.

**Rings.** Four matrix products of dimension OV. In the Coulomb-type rings density fitting reduces one of them to `Z . Z`.

**Ladder.** `(ac|bd) +- (ad|bc)` for a >= b, c >= d and i >= j, which needs 1/4 of the operations of the plain sum (the symmetric and
antisymmetric combinations of Pulay, Saebø and Meyer, J. Chem. Phys. 81, 1901 (1984)). The bare integrals are evaluated once and
kept, as many as fit into `max_memory`; the others are evaluated in every iteration. The rows `(a k)` with one occupied index are in
the same matrices, and give the contributions of the singles to the ladder: no integrals change from one iteration to the next.

**Matrix products.** `product` divides the result into blocks and every thread calls a sequential BLAS for its block, so that BLAS and
Numba threads never compete.

**DIIS** (Pulay, Chem. Phys. Lett. 73, 393 (1980)) with the change of the amplitudes as the error vector; the pairs i >= j are stored,
the errors in the working precision.

## Triples

The energy is that of Raghavachari, Trucks, Pople and Head-Gordon (Chem. Phys. Lett. 157, 479 (1989)). The connected amplitudes are the sum of
six permutations of

```text
w = sum_d (ia|bd) t_kj^cd - sum_l t_il^ab (kc|jl)
```

There are two algorithms.

**`'ijk'`** takes one triple of occupied orbitals i >= j >= k per thread and forms the amplitudes of all virtual orbitals: O^3 V^3 (V + O)
multiply-add operations and V^3 numbers per thread. The first four products share their matrices in pairs.

**`'tiles'`** (default) needs half the operations: 1/2 O^3 V^3 (V + 2 O). For a fixed orbital i and virtual orbital x, `A_yd = (ix|yd)` is a
symmetric matrix. Take the symmetric and the antisymmetric combinations of j and k, `T_yd = t_jk^yd +- t_kj^yd`. The two terms in which
i and x belong to the same integral are `A T + T A`, and

```text
sum_d (A_yd + A_zd) (T_yd +- T_zd) = (A T + T A)_yz + U_y +- U_z,     U_y = sum_d A_yd T_yd
```

One matrix product gives both, and `U` depends on one virtual orbital less, so that it is calculated only once. This is the fast
multiplication of symmetric matrices of Solomonik and Demmel (Comput. Methods Appl. Math. 21, 211 (2021)), here with the pairs
(i, x) and (j, k) as the indices of the products. The hole terms are put into the same product as 2 O additional columns.

The sum runs over a >= b >= c in tiles of virtual orbitals. A thread holds the amplitudes of one triple of tiles, whose size
`triples_tile` keeps in the cache, and the energy kernel does eight orbitals k at a time. `U` and `M` have O^3 V^2 and O V^2 (V + O)
elements. If they do not fit into the memory, `'ijk'` is used.

### Pitfalls

- **Signed indices.** Numba checks an index for negative values, unless the loop starts at zero. This check prevents the vectorization of loops
  such as `for d in range(nv, n)`. The kernels of the triples use flat arrays with `np.uint64` indices, which made the steps around
  the matrix product about 1/3 faster.
- **Underflow in single precision.** In a symmetric molecule most amplitudes are zero except for noise. The squares of numbers below 1e-19 are
  not normal numbers in single precision, and Intel processors take a hundred times longer for them: the triples of benzene needed
  20 % more time than those of random numbers. The kernels add `FLOOR` = 1e-17 to the amplitudes, which does not change the energy.
  Apple processors do not have this problem, and random test data does not show it: measure with real molecules, on both.
- **Convergence of the Hartree-Fock calculation.** The correlation energy depends to first order on the errors of the orbitals. With
  the default `conv_crit` = 1e-7 of the SCF, the CCSD energy of benzene is 5e-7 Hartree off; the tests use 1e-10.
- **Degenerate orbitals** can be rotated among themselves. Compare energies, not single amplitudes.

## Frozen natural orbitals

With `fno_threshold`, the virtual block of the MP2 density is diagonalized, the orbitals with an occupation above the threshold are kept
and chosen such that the Fock matrix is diagonal among them. The difference of the MP2 energies in the full and in the
reduced space is added to the result (Taube and Bartlett, J. Chem. Phys. 128, 164101 (2008)).

Errors with def2-TZVP, against all virtual orbitals:

| Threshold | Water dimer: V | Total energy (Ha) | Binding energy (kcal/mol) | Ethane: V | Total energy (Ha) | C2H4 + H2 -> C2H6 (kcal/mol) |
|---:|---:|---:|---:|---:|---:|---:|
| none | 86 | | -5.4162 | 99 | | -38.6717 |
| 1e-6 | 84 | -2.7e-6 | -0.0004 | 97 | -4.6e-6 | +0.0006 |
| 1e-5 | 78 | +6.7e-6 | +0.0023 | 92 | -2.0e-5 | +0.0042 |
| 3e-5 | 73 | -6.3e-5 | +0.0129 | 83 | -9.4e-5 | +0.0433 |
| 1e-4 | 59 | -1.2e-5 | +0.0236 | 67 | -7.1e-4 | +0.0028 |

The total energies are not variational, and their errors at 1e-4 partly cancel. 1e-5 is a safe choice. It pays off with triple-zeta and larger
basis sets; with def2-SVP nearly all orbitals are above it.

## Accuracy

**Against PySCF with the same auxiliary functions** (`tests/pyscf_references/mp2_ccsd_ccsd_t.py`, Hartree). The first two lines are in
double precision, the others in mixed precision:

| Case | MP2 | CCSD | (T) |
|---|---:|---:|---:|
| H2O+, def2-SVP, all electrons, UHF | 1.1e-8 | | |
| H2O, def2-SVP, all electrons, exact Hartree-Fock | | 2.5e-9 | 5e-10 |
| H2O, def2-SVP | 7e-9 | 5.6e-9 | 3e-10 |
| H2O, def2-TZVP, natural orbitals | 1.8e-8 | 2.0e-9 | 8e-10 |
| HI, def2-SVP, ECP | 2.7e-8 | 4.0e-8 | 5e-9 |
| Benzene, def2-SVP | 1.2e-8 | 1.6e-8 | 2e-9 |

**Mixed against double precision:** 1.7e-8 Hartree for CCSD of caffeine with def2-SVP, at half the time (34 s instead of 68 s) and 13 GB
instead of 21 GB.

**Fitting error**, against conventional CCSD(T) with def2-TZVP and exact Hartree-Fock orbitals in both programs. The total energies
are 1.5e-4 Hartree (water, ethylene, ethane) to 3.1e-4 Hartree (water dimer) too low, which mostly cancels in differences:

| | Fitted | Exact |
|---|---:|---:|
| Binding energy of the water dimer (kcal/mol) | -5.4323 | -5.4334 |
| C2H4 + H2 -> C2H6 (kcal/mol) | -38.478 | -38.532 |

## Benchmarks

Two Intel Xeon Gold 6140 (36 cores, 2.3 GHz), measured after a small calculation in the same process, so without compilation. Frozen core, spherical
functions. PySCF 2.7.0 in two installations: with Intel MKL, and as `pip` installs it, with OpenBLAS. PySCF uses exact integrals here;
its density-fitted CCSD is slower (97 s instead of 69 s for benzene with 16 threads). Times in seconds, without Hartree-Fock. O and V are the
numbers of correlated occupied and virtual orbitals.

| CCSD(T) | O, V | Threads | PySCF, MKL: CCSD + (T) | PyFock: CCSD + (T) | Faster |
|---|---|---:|---:|---:|---:|
| Benzene, def2-SVP | 15, 93 | 16 | 10.4 + 1.7 = 12.1 | 0.8 + 0.8 = 1.6 | 7.6x |
| Benzene, def2-TZVP | 15, 201 | 4 | 102.8 + 86.2 = 189.0 | 17.5 + 31.1 = 48.6 | 3.9x |
| Benzene, def2-TZVP | 15, 201 | 16 | 69.1 + 28.5 = 97.6 | 7.3 + 10.3 = 17.6 | 5.5x |
| Benzene, def2-TZVP | 15, 201 | 36 | 69.5 + 14.3 = 83.8 | 4.0 + 5.1 = 9.1 | 9.2x |
| Caffeine, def2-SVP | 37, 195 | 36 | 374.0 + 255.6 = 629.6 | 34.9 + 81.7 = 116.6 | 5.4x |

| CCSD(T) | O, V | Threads | PySCF, pip: CCSD + (T) | PyFock: CCSD + (T) | Faster |
|---|---|---:|---:|---:|---:|
| Benzene, def2-SVP | 15, 93 | 16 | 11.5 + 4.6 = 16.1 | 0.8 + 0.8 = 1.6 | 10x |
| Benzene, def2-TZVP | 15, 201 | 16 | 81.1 + 87.6 = 168.7 | 7.3 + 10.3 = 17.6 | 9.6x |

CCSD alone is 6 times as fast with 4 threads and 9 to 17 times with 16 and 36, where PySCF's iterations do not get faster any more. The
triples are 2.1 to 3.1 times as fast with MKL and 6 to 9 times with OpenBLAS. PySCF works in double precision; with
`precision = 'double'`, PyFock's CCSD needs twice as long.

With frozen natural orbitals, benzene, def2-TZVP, 36 threads:

| Threshold | V | CCSD + (T) (s) | Peak memory (GB) | Error (Ha) |
|---:|---:|---:|---:|---:|
| none | 201 | 4.0 + 5.1 = 9.1 | 6.5 | |
| 1e-5 | 190 | 3.4 + 4.1 = 7.5 | 5.6 | -6.5e-5 |
| 1e-4 | 145 | 1.9 + 1.6 = 3.5 | 3.1 | -1.4e-3 |

The largest calculation: caffeine, def2-TZVP, threshold 1e-5 (O = 37, V = 426), 36 threads: CCSD 356 s, (T) 1420 s, 114 GB.

Scaling, benzene, def2-TZVP:

| Threads | MP2 (s) | CCSD (s) | (T) (s) | CCSD(T) (s) | Speedup | Efficiency | Peak memory (GB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.07 | 54.2 | 101.6 | 155.8 | 1.0 | | 5.5 |
| 2 | 1.20 | 29.9 | 53.7 | 83.5 | 1.9 | 93 % | 5.6 |
| 4 | 0.68 | 17.5 | 31.1 | 48.6 | 3.2 | 80 % | 5.7 |
| 8 | 0.39 | 11.1 | 18.0 | 29.1 | 5.4 | 67 % | 5.8 |
| 16 | 0.26 | 7.3 | 10.3 | 17.6 | 8.8 | 55 % | 6.0 |
| 36 | 0.25 | 4.0 | 5.1 | 9.1 | 17.1 | 48 % | 6.5 |

Part of the loss is the clock rate: these processors run faster with one busy core than with all of them.

MP2 with def2-TZVP, PySCF with density fitting and MKL. The memory is the peak of the whole process:

| MP2 | O, V | Threads | PySCF (s) | PyFock (s) | Faster | Memory (GB) |
|---|---|---:|---:|---:|---:|---:|
| Decane | 31, 401 | 1 | | 12.57 | | 1.1 |
| Decane | 31, 401 | 4 | 6.65 | 3.69 | 1.8x | 2.0 |
| Decane | 31, 401 | 16 | 5.40 | 1.32 | 4.1x | 1.6 |
| Decane | 31, 401 | 36 | 5.25 | 0.79 | 6.6x | 1.9 |
| 10 water molecules | 40, 380 | 4 | 7.97 | 3.03 | 2.6x | 1.3 |
| 10 water molecules | 40, 380 | 36 | 6.28 | 0.75 | 8.4x | 1.8 |

About 3/4 of the time of MP2 are three-center integrals.

### What limits the triples

Nanoseconds per amplitude and thread, benzene, def2-TZVP, 16 threads, before the change for the underflow: 34.3 in all, of which the
matrix products take 19.0, collecting their factors 4.9, the correction with `U` 4.9 and the energy 5.5. The matrix products run at
73 GFlop/s per core, close to what the processor reaches with all cores busy. A considerably faster (T) therefore needs fewer
operations, that is natural orbitals, or another processor.

The order of the loops over the tiles and the size of the blocks of pairs (j, k), `pair_block`, change the time by less than 5 %. The blocks are
kept because they keep the work arrays small.
