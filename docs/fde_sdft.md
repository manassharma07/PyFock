# Frozen-density embedding (FDE) and subsystem DFT (sDFT)

Two modules treat a system as a sum of subsystem densities, `rho = sum_I rho_I`, each built from
its own Kohn-Sham orbitals:

* `pyfock.FDE` — **frozen-density embedding**: an *active* subsystem in the frozen density of an
  *environment*, optionally relaxed against each other in freeze-and-thaw cycles. The embedding
  potential of the active subsystem is stored at the end for wave-function-in-DFT calculations.
* `pyfock.sDFT` — **subsystem DFT**: any number of subsystems (by default the molecules of the
  system), all embedded in each other and relaxed together; a fast surrogate for Kohn-Sham DFT of
  molecular clusters.

```python
from pyfock import Basis, FDE, Mol, sDFT

mol = Mol(coordfile='solute_in_water.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

fde = FDE(mol, basis, active_atoms=range(24), xc='PBE', kedf='LC94', ncores=8)
fde.fat_cycles = 3                    # 0 (default): the environment keeps its isolated density
energy, dmat_active = fde.scf()       # writes the embedding potential to embdpot.npz / embdpot

sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=8)     # one subsystem per molecule
energy, dmats = sdft.scf()
```

Code: `pyfock/FDE.py`, `pyfock/sDFT.py`, `pyfock/Embedding_Helper.py` (shared machinery),
`pyfock/Integrals/eval_xc_emb.py` and `eval_xc_emb_helpers.py` (grid kernels),
`pyfock/XC/kinetic.py` (kinetic-energy functionals), `pyfock/Integrals/mmd_2c2e_symm.py`
(Coulomb metric). Examples: `examples/ex49` to `ex53`. Tests: `tests/test_kedf.py`,
`tests/test_embedding_kernels.py`, `tests/test_fde_sdft.py`.

Both modules are for closed-shell subsystems on the CPU, with the natively implemented
functionals: LDA, GGA, meta-GGA or a global hybrid (B3LYP, B3LYP5, PBE0) for the subsystems, an
LDA or GGA for the non-additive term.

## 1. Method

The energy is

    E[{rho_I}] = sum_I T_s[rho_I] + V_ne[rho] + E_nn + J[rho]
                 + sum_I E_xc[rho_I] + E_xc^nadd[{rho_I}] + T_s^nadd[{rho_I}],

    F^nadd[{rho_I}] = F[sum_I rho_I] - sum_I F[rho_I],

where `T_s[rho_I]` is the kinetic energy of the orbitals of subsystem `I`, the non-additive
exchange-correlation term uses an LDA or GGA functional (`xc_nadd`, by default the functional of
the subsystems, `xc`), and the non-additive kinetic term an approximate kinetic-energy functional
(`kedf`). Making the energy stationary with respect to the orbitals of subsystem `I` at fixed
densities of the others gives Kohn-Sham equations with the matrix

    F^I = h^I + J^I[rho] + v_xc[rho_I] + (v_xcn[rho] - v_xcn[rho_I]) + (v_T[rho] - v_T[rho_I]),

`h^I` containing the nuclei of the whole system. Everything beyond the Kohn-Sham matrix of the
isolated subsystem is its *embedding potential*

    v_emb^I = v_nuc(other nuclei) + v_J[rho - rho_I] + (v_xcn[rho] - v_xcn[rho_I]) + (v_T[rho] - v_T[rho_I]).

**FDE** (two subsystems): the environment `B` is first computed alone (or its density matrix is
given, `env_dmat`), then the active subsystem `A` is converged in `v_emb^A[rho_A, rho_B]`. With
`fat_cycles = n`, up to `n` times: `B` is converged in the frozen density of `A`, then `A` in the
new density of `B`, until the total energy changes by less than `fat_conv_crit`.

**sDFT** (any number of subsystems): there is no active subsystem. One cycle builds the
Kohn-Sham matrices of all subsystems from the current densities in one parallel pass,
diagonalizes each, and extrapolates all of them together with DIIS; it is a freeze-and-thaw step
in which every subsystem is thawed at the same time. The stationary point is the same as that of
sequential freeze-and-thaw cycles: with two subsystems, `FDE` with converged freeze-and-thaw
cycles and `sDFT` give the same energy to 1e-10 Ha (section 5).

**Meta-GGA and hybrid functionals for the subsystems.** `E_xc[rho_I]` of a subsystem may
depend on its orbitals: a meta-GGA through the kinetic-energy density of subsystem `I`, a global
hybrid through the exact exchange of its own density matrix,

    E_xc[rho_I] = E_xc^sl[rho_I] - a/4 sum_ijkl D^I_ij D^I_kl (ik|jl),     F^I  <-  F^I - a/2 K[D^I],

with the semilocal part `E_xc^sl` of the hybrid on the grid. There is no exact exchange between the
subsystems: the non-additive term has to be an explicit functional of the densities, so `xc_nadd`
stays an LDA or GGA (by default PBE for a meta-GGA and the GGA a hybrid is built on, BLYP for B3LYP
and PBE for PBE0). In `FDE`, `xc_env` gives the environment a functional of its own, e.g.
`xc='PBE0', xc_env='PBE'` for a hybrid description of the active subsystem in a GGA environment;
`xc_nadd` is common to both. In `sDFT` all subsystems have the functional `xc`.

**Basis expansion** (`basis_expansion`): `'monomolecular'` (default) gives every subsystem the
basis functions of its own atoms; `'supermolecular'` gives every subsystem the basis functions of
all atoms (those of the other subsystems as ghost functions). The second is mainly for testing:
it removes the basis-set restriction and costs more than Kohn-Sham DFT of the whole system.

**Kinetic-energy functionals** (`pyfock/XC/kinetic.py`, LibXC IDs and names; every one agrees
with LibXC 7.0 to better than 1e-9 relative in the energy density and its derivatives):
`TF` (50), `VW` (500), `TFVW` (52), `GE2`/`TF9W` (501), `GOLDEN` (502), `YT65` (503), `BALTIN`
(504), `LIEB` (505), `LC94`/`PW91K` (521, the default), `LLP` (522), `FR_B88` (514), `THAKKAR`
(523), `OL1` (512), `OL2` (513), `APBEK` (185), `REVAPBEK` (55), `TW1`-`TW4` (187-190; `TW02` is
`TW3`), `PBE2` (616), `PBE3` (595), `PBE4` (596), `FR_PW86`/`PW86K` (515), `PERDEW`/`P92` (517),
`ERNZERHOF`/`E00` (520), `PEARSON` (511), `LKT` (613), `PG1` (219). A list sums functionals
(`kedf=['TF', 'VW']`), and `kedf=None` leaves the non-additive kinetic term out.

## 2. How the terms are computed

### 2.1 One grid, the kernels of XC_algo=3

All grid terms — the exchange-correlation energies of the subsystems and both non-additive terms —
are integrated on one grid of the whole system (the `Grids` of `DFT`), so the energy and all
potentials come from the same quadrature and the potentials are exact derivatives of the energy
(checked by finite differences in the tests). The grid is partitioned by the k-d tree of
`eval_xc_3` (leaves of at most 256 points with their own shell lists), and the functionals are
evaluated inside the Numba parallel region.

When the subsystems use the functional of the non-additive term, the three exchange-correlation
terms of `F^I` collapse to `v_xc[rho]`: one functional evaluation at the total density per point,
plus the kinetic functional at the total and at the subsystem density.

**FDE** (`eval_xc_emb.eval_embedded`): the density of the frozen subsystem and its gradient are
stored on the grid once per freeze (one density-only pass of the algorithm-3 kernel). Every SCF
iteration of the active subsystem is then a single pass over the leaves its own basis functions
reach: basis functions, `rho_A`, `rho_A + rho_B`, the functionals, the potential matrix. Leaves
without active functions cost nothing and do not contribute to the non-additive energies
(`rho = rho_B` there, so the integrands vanish). The frozen subsystem therefore costs nothing
during the SCF of the active one, however large it is.

**sDFT, monomolecular** (`eval_xc_emb.eval_subsystems`): the density matrix of the whole system
is block-diagonal. On every leaf the shells are grouped by subsystem; each group gets its density
from its own block, the densities are summed, the functionals of the total density are evaluated
once, and each group's potential is contracted with its own functions only. The two matrix
products per leaf cost `sum_I n_I^2` instead of `(sum_I n_I)^2`. The basis functions are evaluated
shell by shell over all points of a leaf with a tabulated exponential (exact to rounding), which
vectorizes; this evaluation is 55-60 % of a cycle. The products with the density and potential
blocks are explicit loops, not BLAS calls (small matrix products called from many threads at once
stop scaling beyond a few threads). The leaves are cut into 2048 chunks of consecutive leaves of
equal estimated cost, which the threads take from a shared counter, the most expensive first; every
chunk keeps its own part of the potential blocks, and the parts are summed chunk by chunk in a
fixed order, so the result does not depend on the number of threads.

With a meta-GGA for the subsystems the same pass also builds the kinetic-energy density of every
subsystem on the leaf, `tau_I = 1/2 sum_ij D^I_ij grad phi_i . grad phi_j` (three more products
with the density block), and adds `1/2 v_tau grad phi_i . grad phi_j` to its potential block.

Whenever the functional of the subsystems differs from the non-additive one (meta-GGAs, the
semilocal part of a hybrid, a given `xc_nadd`), both have to be evaluated at `rho_I` for every
subsystem whose density reaches a point, not once per point as in a Kohn-Sham calculation: 6.8
subsystems per point for a water cluster at the default cutoff. For PBE0 this doubles the time of
the grid pass; for a meta-GGA, whose native implementation costs ten times PBE per point (685 ns
for TPSS and 990 ns for r2SCAN against 68 ns), it is the largest part of a cycle. The kernel
therefore gathers, for every subsystem on a leaf, the points where `rho_I` exceeds
`sDFT.rho_cutoff_xc` and evaluates the two functionals only there (`rho_cutoff` keeps deciding
where the cheap kinetic functional of `rho_I` is evaluated). What a larger value neglects is the
difference of the two functionals at low density, so the admissible value depends on the pair.
(H2O)20, def2-SVP, non-additive functional PBE; change of the total energy in Ha and time of the
grid pass for 10 cycles on four threads (2.3 s for PBE, where no such evaluation is needed):

| `rho_cutoff_xc` | subsystems per point | TPSS | PBE0 | r2SCAN |
|---|---|---|---|---|
| 1e-10 (default: `rho_cutoff`) | 6.8 | 10.8 s | 3.9 s | 16.7 s |
| 1e-8 | 4.6 | 3e-11, 8.9 s | -2.0e-8, 3.4 s | -6.9e-8, 14.6 s |
| 1e-7 | 3.6 | 6e-12, 8.1 s | -3.9e-7, 3.1 s | -1.2e-6, 12.9 s |
| 1e-6 | 2.6 | 2e-11, 6.5 s | -8.1e-6, 2.9 s | -2.2e-5, 10.5 s |
| 1e-5 | 1.8 | -3.5e-9, 5.4 s | -1.2e-4, 2.7 s | -2.9e-4, 8.3 s |

TPSS differs from PBE so little at low density that 1e-6 is safe; PBE0 (a quarter of the PBE
exchange is missing from its semilocal part) and r2SCAN need the tighter values, and a functional
with Becke's exchange against PBE (BLYP, B3LYP) even more so, which is why the default changes
nothing.

Screening is the same as in `DFT`: a shell is included on a leaf when one of its points lies within
the radial cutoff of the shell (function values of 1e-9), and it is zero beyond that radius. For
the monomolecular expansion `sDFT.ao_cutoff` loosens this value; because functions of different
subsystems are never multiplied there, `1e-7` changes the energy of a 20-water cluster by 1.6e-7 Ha
and saves about a tenth of the grid work, `1e-6` changes it by 5.6e-6 Ha. The default keeps the
cutoffs of `DFT`.

### 2.2 Coulomb term: density fitting of the total density

The total density is fitted in the auxiliary basis of the whole system with the Coulomb metric,
exactly as in `DFT`:

    gamma_P = sum_I sum_{ij in I} D^I_ij (ij|P),    c = (P|Q)^-1 gamma,    E_J = 1/2 gamma . c,
    J^I_ij = sum_P (ij|P) c_P.

This is the variational (robust) density-fitting functional of the total density, including the
interaction between the subsystems, and every `J^I` is its derivative. It is also the same
functional that a Kohn-Sham calculation of the whole system uses, so the density-fitting error
(about 2e-5 Ha per atom with def2-universal-jfit) is of the same kind in both.

Fitting each subsystem in its own auxiliary functions and letting the fitted densities interact
would be cheaper, but it is not accurate enough: Coulomb-metric fits do not conserve the charge
(1.5e-3 electrons for a water molecule), and the charge error of one molecule interacts with the
unscreened electrons of its neighbour. For the Coulomb interaction of the densities of the two
molecules of a water dimer (exact: 18.2425814 Ha):

| inter-subsystem Coulomb energy | error (Ha) |
|---|---|
| `(rho_A | fitted rho_B)` | -2.2e-3 |
| `(fitted rho_A | rho_B)` | +2.6e-3 |
| average of the two | +2.3e-4 |
| `(fitted rho_A | fitted rho_B)` | +4.7e-4 |
| robust: sum of the first two minus the last | -3.4e-6 |

Three-center integrals: `DF_algo=12` (shell-blocked near-field blocks, multipole expansions for the
far field), with the orbital pairs restricted to what a block-diagonal density needs:

* `FDE`: one plan per subsystem, (its orbital pairs | all auxiliary functions). While `A` is
  relaxed, `gamma^B` is a constant vector; an iteration costs the `gamma` and `J` passes of `A`'s
  pairs and one solve.
* `sDFT`: one plan with the shell pairs within subsystems only (`shell_groups` of
  `df_algo12_helpers.build_plan`): 7 800 instead of 720 000 shell pairs for 100 water molecules.

The fitting coefficients of every iteration come from two triangular substitutions with the
Cholesky factor of the metric. They read the whole factor (0.56 GB for each of the two for 139
water molecules) and are limited by the memory bandwidth. With several threads the metric is
factorized as the upper factor of its column-major view (OpenBLAS is faster for that triangle on
many threads, and the lower factor is then stored by rows in the memory of the metric), and the
substitutions run blocked and in parallel (`Integrals.cholesky_helpers`): the rows of the factor a
block at a time, the dot products in pieces of fixed length that are summed in a fixed order, so
the coefficients are the same for every number of threads (one thread uses LAPACK's lower factor
and substitutions, which differ from them in the last digits only).

The Coulomb metric `(P|Q)` comes from `Integrals.mmd_2c2e_symm`, a shell-pair McMurchie-Davidson
routine written for these modules (one table of Hermite Coulomb integrals per pair of shells
instead of one Rys quadrature per pair of functions): 0.12 s instead of 2.3 s for the 3 995
auxiliary functions of 47 water molecules on four cores, the values agree with
`Integrals.rys_2c2e_symm` to 2e-12.

With `isDF = False` the Coulomb matrices come from four-center integrals evaluated in every
iteration for the change of the density (`Integrals.jk_4c2e` with the shell pairs restricted to
pairs within a subsystem, and, in `FDE`, with the quartets restricted to those within the active
subsystem while the other is frozen).

### 2.3 Exact exchange of a hybrid subsystem

The exchange matrix `K[D^I]` involves the orbital pairs of subsystem `I` only, so it is fitted as a
calculation of that subsystem alone would fit it: with the def2-universal-jkfit functions on the
atoms of `I` (`auxbasis_exchange`; in the supermolecular expansion on all atoms). The three-center
integrals are the shell-pair blocks of DF_algo=11, orthonormalized in the fit metric once
(`Integrals.df_algo11_exchange`, the RI-K code of `DFT`), and every SCF iteration is a half
transformation with the occupied orbitals of `I`. The rows of all significant function pairs of the
subsystem are kept in memory (0.5 GB for caffeine with def2-SVP), which is what makes a hybrid for a
large environment expensive; the Coulomb term is unchanged (total density, `auxbasis`).

In `sDFT` every subsystem has its own fit: for 47 water molecules 6251 auxiliary functions in 47
blocks, 0.03 GB of rows, 0.5 s of setup and 0.03 s per cycle for all exchange matrices. In the
supermolecular expansion all subsystems share the basis and therefore one fit.

With `isDF = False` the exchange matrix comes from the same shell-quartet pass as the Coulomb matrix
of the subsystem's own density: the shell pairs are restricted to pairs within a subsystem, so the
exchange contraction contains no exchange between the subsystems.

### 2.4 Everything else

* One-electron integrals of every subsystem with the nuclei of the whole system; effective core
  potentials of all atoms act on all subsystems (monomolecular expansion). In `sDFT` the blocks of
  all subsystems are computed in one parallel pass (`Integrals.block_one_electron`: every element
  of every block is a work item, taken by the threads in chunks from a shared counter), together
  with the Schwarz factors of the pairs within the subsystems.
* Starting density: superposition of free-atom densities, one small calculation per element
  (`Embedding_Helper.atomic_guess`).
* `sDFT`: the subsystem blocks are diagonalized in batches of equal size (one stacked LAPACK call
  for all molecules of a water cluster; with several threads the members of a batch in parallel);
  DIIS acts on all blocks together.
* Convergence: the energy changes by less than `conv_crit` *and* the norm of the commutator
  `FDS - SDF` is below `sqrt(10 conv_crit)`.
* Spherical functions (`sao = True`) are handled as in `DFT`: matrices are built in the Cartesian
  functions and diagonalized in the spherical ones.

## 3. The embedding potential and its use in other programs

`FDE.scf()` ends with the embedding potential of the active subsystem as a matrix over its basis
functions, `fde.embedding_potential` (PyFock's Cartesian functions), the sum of
`fde.embedding_potential_parts['nuclear' | 'coulomb' | 'nonadditive']`, evaluated at the final
densities. Added to the one-electron Hamiltonian of a calculation on the active subsystem alone
it embeds that calculation in the environment. `fde.embedding_potential_matrix(convention, spherical)`
converts it; `fde.write_embedding_potential(name)` (called at the end of `scf()` unless
`save_embedding_potential = False`) writes

* `name.npz`: `cao` (PyFock Cartesian), `sao` (spherical, PyFock = PySCF order), `pyscf_cart`,
  `turbomole`, the three parts (`cao_nuclear`, ...), and the atoms of the active subsystem
  (`atomic_numbers`, `coords_bohr`, `ghost`);
* `name`: plain text, the full square matrix in TURBOMOLE's spherical functions, row by row.

In the supermolecular expansion the matrix refers to the basis of all atoms, with the atoms of the
environment as ghost atoms of the active subsystem.

### 3.1 Basis-function conventions

An operator matrix transforms as `A' = U A U^T` with the matrix `U` of
`Embedding_Helper.ao_transformation(basis, convention, spherical)`. Atoms and, within an atom,
shells keep their order (that of the basis-set definition), which is what both programs use for
the same basis set.

| target | functions | what changes relative to PyFock's Cartesian functions |
|---|---|---|
| PyFock / PySCF, spherical | real solid harmonics, `m = -l..l` (p: x, y, z) | PyFock's own Cartesian-to-spherical transformation; identical order and phases up to g functions |
| PySCF, Cartesian (`cart=True`) | xx, xy, xz, yy, yz, zz, ... | same order; d and higher functions carry the normalization of the radial part instead of unit norm: `<x^a y^b z^c|x^a y^b z^c> = 4 pi (2a-1)!!(2b-1)!!(2c-1)!! / (2l+1)!!` (xx: 4 pi/5, xy: 4 pi/15) |
| TURBOMOLE | spherical only, order `m = 0, +1, -1, -2, +2, +3, -3, -4, +4` | reordering within every d, f and g shell, and the opposite sign for f3b (`m = -3`), g2b (`m = +2`) and g3b (`m = -3`) |

TURBOMOLE's functions as it lists them (d0, d1a, d1b, d2a, d2b; f0, f1a, f1b, f2a, f2b, f3a,
f3b; g0 ... g4b) map onto the functions `m` of PyFock's spherical basis as

    d:  0, +1, -1, -2, +2
    f:  0, +1, -1, -2, +2, +3, -(-3)
    g:  0, +1, -1, -2, -(+2), +3, -(-3), -4, +4

(`tests/test_embedding_kernels.py` checks this table against the definitions of TURBOMOLE's
functions as polynomials, e.g. `f3b = (yyy - 3xxy)/sqrt(24)`, `g2b = (xxxx - yyyy - 6xxzz + 6yyzz)/sqrt(336)`,
and the PySCF conventions against PySCF's own overlap, kinetic and nuclear-attraction matrices.)

In TURBOMOLE the matrix is read by `dscf`/`ricc2` through `$riperembdpot file=embdpot`. The layout
of that file is not documented publicly; the text file written here contains the matrix in the
right functions, and `Embedding_Helper.write_turbomole_matrix` is the single place to adapt if the
layout has to differ.

### 3.2 Wave-function-in-DFT energy

With the embedding potential kept fixed, the energy of the embedded system with a wave-function
method for the active subsystem is

    E = E_FDE - E_DFT[A in v_emb] + E_WFT[A in v_emb],

where both energies of `A` contain the expectation value of `v_emb` (PySCF's convention when the
potential is added to `get_hcore`; TURBOMOLE reports them without it). `E_DFT[A in v_emb]` is
`fde.energies['active_in_embedding_potential']`, and the expectation value alone is
`fde.energies['embedding_potential_expectation']`. `examples/ex51` does this for CCSD in PySCF.
A Kohn-Sham calculation of the active subsystem in PySCF with the exported potential (PySCF's own
grid and exact Coulomb term) reproduces `active_in_embedding_potential` to 2e-7 Ha.

## 4. Options

Shared by both classes: `xc`, `xc_nadd`, `kedf`, `basis_expansion`, `conv_crit`, `ncores`, `isDF`,
`rys`, `threshold_4c2e`, `threshold_schwarz`, `strict_schwarz`, `multipole_options`,
`max_memory_ints3c2e`, `sao`, `grids`, `gridsLevel`, `grids_scheme`, `grids_options`,
`prune_grids`, `harris_step`, `verbose`. With `harris_step = True` both classes also return
`Harris_energy` (in `energies['harris']` as well) and `harris`, a dictionary with the pieces of that
energy and the timings of the step (section 6.1).

`FDE`: `active_atoms`, `charge_active`, `xc_env`, `auxbasis_exchange`, `fat_cycles`,
`fat_conv_crit`, `max_itr`, `env_dmat`, `active_dmat`, `save_ao_values`,
`save_embedding_potential`, `embedding_potential_file`. Results: `Total_energy`, `energies`,
`fat_energies`, `dmat_active`, `dmat_env`, `mol_active`, `basis_active`, `embedding_potential`,
`embedding_potential_parts`. In `energies`, `xc_active` and `xc_env` are the semilocal parts and
`exact_exchange_active` and `exact_exchange_env` the exact exchange of a hybrid (0 otherwise).

With `env_dmat` the given matrix is used as the density matrix of the environment as it is, and
the calculation of the isolated environment is skipped. It may be a sum of fragment densities, in
particular `sDFT.total_density_matrix()` of an `sDFT` calculation of the environment alone
(`examples/ex52`), which is the cheap way to a frozen density of a large environment of small
molecules (section 7.2). The reported total energy then treats that density like the density of one
determinant and lacks the non-additive kinetic energy between the fragments, a constant while the
environment is frozen: adding `energies['kinetic_nonadditive']` of the `sDFT` calculation gives
the energy of the subsystem functional of all fragments (when `xc_nadd` is the functional of the
subsystems). The embedding potential and energy differences of the active subsystem are unaffected.

`sDFT`: `subsystems`, `charges`, `max_cycles`, `diis_space`, `auxbasis_exchange`, `ao_cutoff`,
`rho_cutoff`, `rho_cutoff_xc`, `dmats_guess`. Results: `Total_energy`, `energies`, `dmats`,
`mo_energies`, `mo_coefficients`, `bfs_of_subsystem`, `total_density_matrix()`. With a hybrid
functional `energies['exact_exchange']` is the sum of `energies['exact_exchange_of_subsystems']`,
and `xc` is the semilocal part plus the non-additive term.

The number of electrons of the whole system is `mol.nelectrons`; `charge_active` and `charges`
follow the usual convention (a positive charge removes electrons).

## 5. Validation

**Independent implementation.** PySCF integrals with the exact (four-center) Coulomb term, LibXC
functionals through pylibxc, dense NumPy quadrature on the same grid points, own SCF and
freeze-and-thaw loops; PyFock with `isDF = False`. Water dimer, PBE with LC94, total energies in Ha:

| basis | expansion | freeze-and-thaw | PyFock | reference | difference |
|---|---|---|---|---|---|
| def2-SVP, Cartesian | monomolecular | no | -152.5208610283 | -152.5208610265 | -1.9e-9 |
| def2-SVP, Cartesian | monomolecular | converged | -152.5212058184 | -152.5212058184 | 4e-11 |
| def2-SVP, Cartesian | supermolecular | no | -152.5263303611 | -152.5263303827 | 2.2e-8 |
| def2-SVP, Cartesian | supermolecular | converged | -152.5271001797 | -152.5271002004 | 2.1e-8 |
| def2-SVP, spherical | monomolecular | no | -152.5177485312 | -152.5177485312 | 7e-12 |
| def2-SVP, spherical | monomolecular | converged | -152.5180925741 | -152.5180925741 | -5e-11 |
| def2-TZVP, spherical | monomolecular | no | -152.7312749966 | -152.7312749997 | 3.1e-9 |
| def2-TZVP, spherical | monomolecular | converged | -152.7318569116 | -152.7318569121 | 5e-10 |

The embedding potential matrices agree to 1e-8 (monomolecular; 4e-6 on elements of up to 1.8 Ha in
the supermolecular expansion). Three water molecules with `sDFT` against sequential freeze-and-thaw
sweeps of the same reference: -228.8308118572 against -228.8308118573.

**The two modules against each other.** `FDE` with converged freeze-and-thaw cycles and `sDFT` with
two subsystems share neither the grid kernel nor the Coulomb plans nor the iteration scheme. Their
energies agree to 4e-11 Ha for all of: monomolecular and supermolecular expansion, with and without
density fitting, Cartesian and spherical functions, PBE/LC94, BP86 with PBE as the non-additive
functional and TW02, LDA with Thomas-Fermi, and with an effective core potential (HI and water).

**Density fitting.** The energy with density fitting is 1.5e-4 Ha below the four-center one for the
water dimer (1.9e-4 Ha for three molecules), the usual error of the auxiliary basis.

**One subsystem.** `sDFT` with a single subsystem is Kohn-Sham DFT: the energy agrees with `DFT` to
the difference of the two grid prunings (below 2e-6 Ha).

**Hybrid subsystems (FDE).** The independent implementation above with the exact exchange of each
hybrid subsystem from PySCF's four-center integrals and LibXC's hybrids, PyFock with
`isDF = False`, water dimer, def2-SVP:

| functionals (active / environment / non-additive) | freeze-and-thaw | PyFock | reference | difference |
|---|---|---|---|---|
| PBE0 / PBE0 / PBE, Cartesian | no | -152.5512004310 | -152.5512004299 | -1.2e-9 |
| PBE0 / PBE0 / PBE, spherical | 2 cycles | -152.5482887056 | -152.5482887060 | 5e-10 |
| PBE0 / PBE / PBE, Cartesian | 2 cycles | -152.5473091291 | -152.5473091296 | 5e-10 |
| B3LYP / BLYP / BLYP, Cartesian | no | -152.6929203082 | -152.6929203092 | 1.0e-9 |

The embedding potential matrices agree to 1e-8. With density fitting the exact-exchange energy of a
water molecule differs from the four-center one by 9e-6 Ha (def2-universal-jkfit; 1.1e-4 Ha with
def2-universal-jfit instead), the total energy by the usual 1.4e-4 Ha of the Coulomb fit. A given
`env_dmat` of a hybrid environment reproduces the energy of the run it came from to 2e-11 Ha, and a
PBE0 or B3LYP Kohn-Sham calculation of the active subsystem in PySCF with the exported potential
reproduces `active_in_embedding_potential` to 2e-7 Ha.

**Meta-GGA subsystems.** Without a frozen density the kernel of `FDE` reproduces the term of
XC_algo=3 (energy to 1e-13, matrix to 1e-12 for TPSS and 3e-10 for r2SCAN), the potential with a
frozen density is the derivative of the energy (TPSS with PBE as the non-additive functional and
APBEK), and the isolated environment of a TPSS calculation agrees with `DFT` to 1e-6 Ha (two grids).
The block kernel of `sDFT` gives the same for one subsystem and, for two, the potential blocks of
the `FDE` kernel to 1e-15.

**Meta-GGAs and hybrids in sDFT.** `sDFT` and `FDE` with converged freeze-and-thaw cycles agree to
5e-10 Ha for TPSS, r2SCAN, PBE0 and B3LYP in each of: monomolecular with and without density
fitting, monomolecular with spherical functions, supermolecular with density fitting, and
supermolecular with four-center integrals and spherical functions (water dimer, 20 combinations).

## 6. How far subsystem DFT is from Kohn-Sham DFT

Total energies of water clusters with def2-SVP (PBE, LC94, monomolecular expansion, density
fitting, level-3 grids; the runs of section 7):

| system | sDFT (Ha) | KS-DFT (Ha) | sDFT - KS (mHa) | per molecule (mHa) |
|---|---|---|---|---|
| H2O | -76.2717541957 | -76.2717541957 | 0.0 | |
| (H2O)5 | -381.3940866353 | -381.4272327132 | +33.1 | 6.6 |
| (H2O)20 | -1525.6180573267 | -1525.7895715544 | +171.5 | 8.6 |
| (H2O)47 | -3585.2755688231 | -3585.7346518968 | +459.1 | 9.8 |
| (H2O)100 | -7628.3468457950 | -7629.4048817152 | +1058.0 | 10.6 |

The other functionals behave like PBE; (H2O)20 with def2-SVP:

| functional (non-additive) | sDFT (Ha) | KS-DFT (Ha) | sDFT - KS (mHa) | per molecule (mHa) |
|---|---|---|---|---|
| PBE (PBE) | -1525.6180573267 | -1525.7895715544 | +171.5 | 8.6 |
| TPSS (PBE) | -1527.3671897313 | -1527.4942713256 | +127.1 | 6.4 |
| r2SCAN (PBE) | -1526.5089225393 | -1526.6289131437 | +120.0 | 6.0 |
| PBE0 (PBE) | -1525.6895726291 | -1525.8035475356 | +114.0 | 5.7 |
| B3LYP (BLYP) | -1527.2948287736 | -1527.4472046798 | +152.4 | 7.6 |

(For the hybrids `DFT` fits the Coulomb term with def2-universal-jkfit and `sDFT` with
def2-universal-jfit, which lowers the sDFT energies by 1.2 mHa here.)

Most of this difference is not the method but the basis set. `sDFT - KS` in mHa for other basis
sets and for the supermolecular expansion, with binding energies relative to the isolated
molecules in their own basis functions (no counterpoise correction):

| system | basis | KS binding | sDFT - KS | sDFT binding |
|---|---|---|---|---|
| (H2O)2 | def2-SVP | -13.77 | +5.10 | -8.67 |
| (H2O)2 | def2-SVP, supermolecular | -13.77 | -0.80 | -14.57 |
| (H2O)2 | def2-TZVP | -9.58 | +0.22 | -9.36 |
| (H2O)2 | def2-QZVP | -8.36 | -0.13 | -8.49 |
| (H2O)5 | def2-SVP | -68.64 | +33.15 | -35.49 |
| (H2O)5 | def2-TZVP | -47.72 | +6.59 | -41.13 |
| (H2O)20 | def2-SVP | -355.07 | +171.51 | -183.55 |
| (H2O)20 | def2-SVP, supermolecular | -355.07 | -37.70 | -392.77 |
| (H2O)20 | def2-TZVP | -210.32 | +13.22 | -197.10 |

* With def2-SVP the Kohn-Sham binding energies carry a large basis-set superposition error (the
  def2-SVP value for (H2O)20 is 69 % above the def2-TZVP one), which the monomolecular expansion
  does not have: the sDFT binding energies change by 7 % between the two basis sets, and the
  def2-SVP sDFT value is closer to the def2-TZVP Kohn-Sham value than the def2-SVP Kohn-Sham
  value is.
* With def2-TZVP, sDFT is 0.7 mHa per molecule above Kohn-Sham DFT for (H2O)20 (94 % of the binding
  energy) and 1.3 mHa per molecule for the pentamer; for the dimer the two agree to 0.2 mHa with
  def2-TZVP and def2-QZVP.
* With the basis functions of the whole system for every subsystem, the difference is the error of
  the kinetic-energy functional alone; sDFT then ends up below Kohn-Sham DFT (1.9 mHa per molecule
  for (H2O)20).
* Of the functionals tried for the dimer and the pentamer (LC94, TW02, APBEK, TF), LC94 is the
  closest to Kohn-Sham DFT; Thomas-Fermi loses two thirds of the binding energy.

### 6.1 The Harris step: the Kohn-Sham functional on the converged subsystem densities

With `harris_step = True` the Kohn-Sham energy functional of the whole system is evaluated once on
the sum of the converged subsystem densities, without self-consistency (J. Harris, Phys. Rev. B 31,
1770 (1985); W. M. C. Foulkes and R. Haydock, Phys. Rev. B 39, 12520 (1989)). With `D` the density
matrix of the sum density in the basis of the whole system (block-diagonal in the monomolecular
expansion) and `F[D] = T + V_nuc + J[D] + V_xc[D]` the Kohn-Sham matrix built from it,

    E_Harris = E_KS[D] + sum_i^occ 2 eps_i - tr(D F[D]),

where `eps_i` are the lowest eigenvalues of `F[D]` and `E_KS[D]` is the Kohn-Sham energy expression
at `D`; without exact exchange this is the sum of the occupied eigenvalues minus the Coulomb energy
and `tr(D V_xc)`, plus `E_xc` and the nuclear repulsion. The kinetic energy is that of orthonormal
orbitals of the whole system, so the approximate kinetic-energy functional acts on this energy only
through the density, and the error is of second order in the difference between the subsystem
density and the Kohn-Sham density. The subsystem calculation itself is not touched: `Total_energy`,
the densities, the orbitals and the embedding potential stay as they are, and the result is
`Harris_energy` (`pyfock.Embedding_Helper.harris_energy` does the work; `examples/ex54`).

Water clusters with def2-TZVP (PBE, LC94, monomolecular expansion, density fitting, level-3 grids),
differences to Kohn-Sham DFT of the whole cluster in mHa:

| system | sDFT - KS | Harris - KS |
|---|---|---|
| (H2O)5 | +6.59 | -0.09 |
| (H2O)10 | +12.21 | -0.11 |
| (H2O)20 | +13.22 | -0.25 |
| (H2O)32 | +24.59 | -0.22 |
| (H2O)47 | +34.76 | -0.25 |
| (H2O)76 | +64.71 | -0.59 |
| (H2O)100 | +95.34 | -1.27 |

For 100 configurations of (H2O)20 from molecular dynamics at 300 K the energies relative to their mean
deviate from Kohn-Sham DFT by 176-289 meV (rms, three sets of 25-50 configurations) with the
subsystem energy and by 2.3-3.9 meV with the Harris energy; the Harris energy itself lies 0.1-0.2 mHa
above the Kohn-Sham energy of a cluster. The water dimer of the tests (def2-SVP, level-1 grid),
again in mHa:

| calculation | subsystem energy - KS | Harris - KS |
|---|---|---|
| sDFT, PBE | +2.71 | -0.019 |
| sDFT, PBE, supermolecular expansion | -1.50 | -0.004 |
| sDFT, LDA | +3.00 | -0.020 |
| sDFT, TPSS | +1.75 | -0.002 |
| sDFT, PBE0 (four-center integrals) | +1.64 | +0.40 |
| sDFT, B3LYP (four-center integrals) | +2.44 | +0.36 |
| FDE, PBE, environment kept at its isolated density | +2.79 | -0.068 |
| FDE, PBE, freeze-and-thaw | +2.71 | -0.019 |

* The densities have to be converged. For (H2O)20 the Harris energy of the densities after four or
  five cycles of `sDFT` is still 10 mHa off, after six cycles it has its final quality; the density of
  the starting guess is useless. In `FDE` the freeze-and-thaw cycles pay off in the same way.
* Global hybrids are less accurate than semilocal functionals: the exact exchange is a functional
  of the density matrix, and the sum of the subsystem density matrices is not the density matrix of
  one determinant. The exact exchange of that matrix in the basis of the whole system is needed
  once, with the memory of a Kohn-Sham calculation of the whole system.
* `harris['gap']` is the gap between the highest occupied and the lowest unoccupied eigenvalue of
  `F[D]`. A small gap (0.02 Ha for a hydroxide ion next to a water molecule with def2-SVP, against
  0.14-0.22 Ha for the water clusters above) means that the subsystem density is far from a
  Kohn-Sham density and the second-order argument is weak.
* In `FDE` the step needs one functional for the whole system (`xc_env` equal to `xc`).
* Cost: one Kohn-Sham matrix of the whole system, i.e. the three-center integrals between the
  subsystems, the Coulomb and exchange-correlation matrices for all pairs of basis functions, and
  the lowest eigenvalues of one matrix of the size of the whole basis. In the monomolecular
  expansion this is about as much as the subsystem calculation itself. Wall times in seconds
  (def2-TZVP, 2 x Xeon Gold 6140, 8 threads; `max_memory_ints3c2e` applies to the stored integrals
  of the step as it does in `DFT`):

  | system | basis functions | sDFT | Harris step | Kohn-Sham DFT |
  |---|---|---|---|---|
  | (H2O)20 | 960 | 5.8 | 5.6 | 22.5 (10 cycles) |
  | (H2O)47 | 2256 | 19.6 | 24.2 | 115.0 (16 cycles) |
  | (H2O)76 | 3648 | 38.1 | 57.0 | 284.6 (17 cycles) |
  | (H2O)100 | 4800 | 54.7 | 89.6 | 422.4 (14 cycles) |

* There are no forces for the Harris energy.

## 7. Timings

PBE with LC94, def2-SVP (Cartesian functions) with def2-universal-jfit, level-3 grids,
`conv_crit = 1e-7`. Wall time of `scf()` in a fresh process with the compiled kernels in the Numba
cache; building `Mol` and `Basis` (the same for all methods) is not included. Kohn-Sham DFT is `DFT`
with its defaults (DF_algo=12, XC_algo=3). Memory is the peak resident set size of the process.
One calculation at a time; `benchmarks_tests/benchmark_FDE_sDFT.py` runs one such calculation
(the water clusters are in `benchmarks_tests/FINAL_Benchmarks_for_paper/Structures`, the solvated
caffeine in `benchmarks_tests/Caffeine_in_*_H2O.xyz`).

### 7.1 sDFT of water clusters

The laptop and 32-core workstation numbers below were measured before the setup steps of `sDFT`
were parallelized (one-electron integrals, grid construction and partition, Coulomb setup, basis
files read once); the thread scaling after that work is at the end of this section.

Laptop (Apple M4, four performance cores, 16 GB), 4 threads:

| molecules | basis functions | sDFT | KS-DFT | KS-DFT / sDFT |
|---|---|---|---|---|
| 1 | 25 | 0.06 s, 0.2 GB | 0.14 s, 0.2 GB | |
| 20 | 500 | 2.7 s, 0.5 GB | 8.5 s, 1.3 GB | 3.2 |
| 47 | 1175 | 7.9 s, 1.1 GB | 38.7 s, 3.5 GB | 4.9 |
| 100 | 2500 | 21.8 s, 2.3 GB | not run (10.8 GB on the workstation) | |
| 139 | 3475 | 47.4 s, 2.8 GB (see below) | not run | |

Every cluster converges in 10 cycles (Kohn-Sham DFT: 13 to 15 iterations). The 100-molecule
cluster costs as much as 156 Kohn-Sham calculations of a single molecule. The 139-molecule run was
measured later, with the laptop about 1.3 times slower than for the other rows (100 molecules took
29.1 s alongside it).

| threads | 1 | 2 | 4 |
|---|---|---|---|
| (H2O)47 | 23.6 s | 12.9 s | 7.9 s |
| (H2O)100 | 67.8 s | 36.6 s | 21.8 s |

Steps of the 100-molecule calculation (4 threads):

| step | time (s) |
|---|---|
| exchange-correlation and non-additive terms, 10 cycles | 11.4 |
| grid construction (2.68 million points) | 3.7 |
| Coulomb setup: metric 0.3, its Cholesky factorization 1.3, three-center plan 1.0 | 2.6 |
| Coulomb matrices, 10 cycles: `gamma` 0.7, solve 0.2, `J` 0.7 | 1.6 |
| k-d tree and grid pruning | 1.5 |
| one-electron integrals | 0.9 |
| starting densities, diagonalization, DIIS | 0.1 |

**Scaling with the number of molecules.** The total grows as N^1.3 between 20 and 100 molecules
(KS-DFT: N^1.8 between 20 and 47) and as N^1.5 between 100 and 139, because the steps that are not
linear gain weight. Exponents measured between 47 and 100 molecules (and between 100 and 139):

| step | exponent | share at 139 molecules |
|---|---|---|
| exchange-correlation and non-additive terms | 1.1 (1.0) | 46 % |
| k-d tree and grid pruning, three-center plan | 1.0 to 1.1 | 9 % |
| one-electron integrals (every molecule with all nuclei) | 1.4 | 4 % |
| `gamma` and `J` passes | 1.7 (1.7) | 7 % |
| Coulomb metric | 1.8 | 2 % |
| grid construction | 2.0 (2.0) | 21 % |
| Cholesky factorization of the metric | 2.8 (2.8) | 10 % |

The grid kernel and everything restricted to pairs within a molecule are linear. Not linear are the
construction of the grid by `Grids` (quadratic in this range), the metric of all auxiliary
functions and its Cholesky factorization (quadratic and cubic, and quadratic in memory: 0.6 GB for
100 molecules), and the far-field coupling of DF_algo=12 between all multipole centres and all
atoms (quadratic; four fifths of the `gamma` and `J` passes here, because the near field is
restricted to pairs within a molecule).

Workstation (AMD Threadripper PRO 5975WX, 32 cores). The machine was shared while these were
measured (25 to 30 of its cores busy with other jobs), so the times are the best of up to four runs,
repeated runs differ by 10 to 25 %, and an idle machine will be faster, in particular at 16 and 32
threads.

| threads | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| sDFT, (H2O)100 | 143 s | 99 s | 52 s | 32.5 s | 20.2 s | 14.4 s |

| 8 threads | sDFT | KS-DFT | KS-DFT / sDFT |
|---|---|---|---|
| H2O | 0.13 s, 0.3 GB | 0.23 s, 0.3 GB | |
| (H2O)47 | 9.4 s, 1.0 GB | 58.6 s, 3.7 GB | 6.2 |
| (H2O)100 | 32.5 s, 2.2 GB | 174 s, 10.8 GB | 5.4 |
| (H2O)139 | 33 to 51 s (three runs), 3.3 GB | not run | |

Of the 14.4 s on 32 threads the grid kernel takes 4.3 s (82 s on one thread). The steps that stop
speeding up beyond 8 threads are the k-d tree with the grid pruning (2.7 s), the `gamma` and `J`
passes (2.2 s for the 10 cycles, limited by the memory bandwidth) and the one-electron integrals
(1.7 s, one small parallel call per molecule). These steps were reworked afterwards (below).

**Thread scaling on 64 cores.** AMD Threadripper 3990X (64 cores), threads pinned to cores
(`OMP_PLACES=cores OMP_PROC_BIND=spread`), (H2O)139 with def2-SVP: 3475 basis functions, 11 815
auxiliary functions, 3.7 million grid points before pruning, 10 cycles. Median of three runs at 1,
16 and 32 threads, one run otherwise. Efficiency is `T(1) / (n T(n))`; "end to end" includes
building `Mol` and `Basis`. The energy is the same at all thread counts to 2e-10 Ha
(-10603.4289363 Ha).

| threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| `scf()` | 185.3 s | 93.8 s | 48.7 s | 25.6 s | 14.44 s | 8.99 s | 7.09 s |
| efficiency | 100.0 % | 98.8 % | 95.0 % | 90.6 % | 80.2 % | 64.4 % | 40.8 % |
| end to end | 185.4 s | 93.9 s | 48.8 s | 25.6 s | 14.50 s | 9.05 s | 7.15 s |
| efficiency | 100.0 % | 98.7 % | 94.9 % | 90.4 % | 79.9 % | 64.0 % | 40.5 % |
| memory | 3.2 GB | 3.3 GB | 3.3 GB | 3.3 GB | 3.4 GB | 3.4 GB | 3.6 GB |

On 16 threads the efficiency is at 80 % (repeated runs differ by about 0.1 s, i.e. one percentage
point); on 32 threads it is 64 %, for the reasons below.

Before this work the same calculation took 196.3, 105.7, 60.7, 39.8, 26.7 and 19.6 s at 1, 2, 4, 8,
16 and 32 threads (18.1 s at 64), plus 5.2 s for `Mol` and `Basis` (the basis files were parsed
once per atom). Steps in s ("before": the code before this work, measured again alongside the
final runs, one run each):

| step | 1 thr | 16 thr | 32 thr | speed-up 16 | speed-up 32 | before: 1 thr | before: 32 thr |
|---|---|---|---|---|---|---|---|
| exchange-correlation and non-additive terms, 10 cycles | 96.02 | 6.37 | 3.48 | 15.1 | 27.6 | 98.03 | 4.30 |
| grid construction | 32.51 | 2.15 | 1.14 | 15.1 | 28.4 | 32.47 | 1.27 |
| k-d tree, grid pruning, subsystem layout | 7.33 | 0.76 | 0.62 | 9.6 | 11.7 | 7.18 | 3.04 |
| one-electron integrals | 16.33 | 1.25 | 0.70 | 13.1 | 23.2 | 17.18 | 1.76 |
| Coulomb metric | 4.49 | 0.36 | 0.23 | 12.4 | 19.4 | 5.21 | 0.27 |
| Cholesky factorization of the metric | 9.55 | 1.11 | 0.91 | 8.6 | 10.5 | 9.47 | 1.02 |
| three-center plan | 8.29 | 0.82 | 0.50 | 10.1 | 16.7 | 8.63 | 1.21 |
| `gamma`, 10 cycles | 4.40 | 0.50 | 0.41 | 8.8 | 10.6 | 4.55 | 0.58 |
| fitting solves, 10 cycles | 0.41 | 0.28 | 0.30 | 1.4 | 1.3 | 0.52 | 0.53 |
| `J`, 10 cycles | 5.47 | 0.53 | 0.38 | 10.4 | 14.3 | 5.88 | 0.45 |
| diagonalization and DIIS | 0.10 | 0.09 | 0.09 | 1.2 | 1.1 | 0.09 | 0.12 |
| rest (starting density, other setup) | 0.18 | 0.20 | 0.20 | 0.9 | 0.9 | 5.11 | 5.18 |
| total `scf()` | 185.30 | 14.44 | 8.99 | 12.8 | 20.6 | 194.32 | 19.72 |

What changed: the one-electron integrals of all subsystems are one parallel pass instead of four
small parallel calls per molecule; the grid kernel takes chunks of leaves from a shared counter and
contracts with explicit loops instead of BLAS calls (small matrix products called from many threads
at once stop scaling with OpenBLAS); the k-d tree, the atomic grids and the grid pruning are built
in parallel and the Becke partition takes blocks dynamically; the far-field coupling of the `gamma`
and `J` passes is balanced over the threads and the near-field blocks of the three-center plan are
taken one at a time, the most expensive first; the fitting solves run in parallel, and the metric
is allocated so that it gets huge pages (an array allocated inside a Numba kernel does not, which
made the Cholesky factorization and the solves slower); basis files are parsed once per process;
the subsystem blocks are diagonalized in parallel. All sums over threads are done in a fixed order.

What limits 32 threads on this machine (measured):

* Clock speed: one busy core runs at 4.3 GHz, 32 busy cores at 3.8 GHz, and a compute-bound kernel
  that stays in the cache gains only 83 % of linear scaling on 32 threads (92 % on 16). The grid
  kernel reaches 86 %, the grid construction 89 %.
* Memory bandwidth: every cycle the two substitutions read the Cholesky factor twice (1.1 GB) and
  the `gamma` and `J` passes stream the stored near-field integrals (0.68 GB each). One thread draws
  25 GB/s, the whole machine about 45 GB/s, so these steps gain at most about a factor of two: the
  solves take 30 ms per cycle on 32 threads and 41 ms on one.
* The Cholesky factorization of the metric (OpenBLAS) is 10 times faster on 32 threads; OpenBLAS's
  matrix product itself is only 15.6 times faster on 32 threads than on one (908 against 58 GFLOP/s).
* Loading the compiled kernels from Numba's cache costs 0.47 s per process, serially (0.14 s of it
  at the first parallel kernel of the process, whichever that is).

With every compute-bound step at the clock-limited 83 % and the other steps at these limits, 32
threads would still take 8.2 s (71 %): 80 % of linear scaling is out of reach for this
calculation on this machine at 32 threads.

### 7.2 FDE of a molecule in water

Caffeine (24 atoms, 260 basis functions) as the active subsystem in a droplet of water molecules as
the environment. Laptop, 4 threads:

| | caffeine + 22 H2O (810 basis functions) | caffeine + 51 H2O (1535 basis functions) |
|---|---|---|
| FDE, frozen environment | 10.9 s, 1.6 GB | 32.3 s, 2.9 GB |
| FDE, freeze-and-thaw to convergence (2 cycles) | 17.1 s, 1.7 GB | 49.5 s, 3.1 GB |
| FDE, environment density from `sDFT` (`env_dmat`) | 10.9 s (2.5 + 8.3), 1.5 GB | 23.3 s (8.0 + 15.3), 3.0 GB |
| KS-DFT of the whole system | 24.0 s, 2.5 GB | 58.0 s, 3.8 GB |

Workstation, 8 threads (shared machine as above, single runs, the three calculations of a column
back to back; the last column was measured under the highest load, an earlier series of the same
three calculations took 56, 87 and 123 s):

| | caffeine + 22 H2O | caffeine + 51 H2O | caffeine + 77 H2O (2185 basis functions) |
|---|---|---|---|
| FDE, frozen environment | 14.7 s, 1.6 GB | 47.7 s, 3.4 GB | 98 s, 6.0 GB |
| FDE, freeze-and-thaw to convergence (2 cycles) | 17.0 s, 1.7 GB | 62.0 s, 3.7 GB | 148 s, 6.4 GB |
| KS-DFT of the whole system | 27.0 s, 2.1 GB | 77.7 s, 4.7 GB | 181 s, 7.9 GB |

Where the time of the frozen-environment calculation goes (caffeine + 51 H2O, laptop): the
Kohn-Sham calculation of the isolated environment 18.3 s (14 iterations with 1275 basis functions),
the embedded SCF of the active subsystem 5.6 s (14 iterations of 0.4 s; this part stops growing
once the molecule is surrounded, apart from the solve for the fitting coefficients), setup 8.4 s
(grid, plans, one-electron integrals of both subsystems). Three remarks on these numbers:

* The environment as a single Kohn-Sham subsystem is the largest part, and every freeze-and-thaw
  cycle converges it again. For an environment of many small molecules its density can instead come
  from `sDFT` of the environment alone and be passed as `env_dmat` (`examples/ex52`): 23 s instead
  of 32 s here, and the gap grows with the environment. Adding `kinetic_nonadditive` of that `sDFT`
  calculation to the FDE energy gives the energy of the subsystem functional with all fragments
  (checked against `sDFT` at the same densities to 2e-7 Ha, the difference of the two grids).
* Not all of the difference to `DFT` is due to the method. `DFT` computes the Coulomb metric with
  its older routine (4.1 s of the 58 s for caffeine + 51 H2O; `mmd_2c2e_symm` needs 0.14 s) and
  spends longer preparing the grid; the grid kernels themselves are within 15 % of each other on
  the same job (1.56 s and 1.39 s per evaluation for this system, the same numbers to 1e-14).
* Evaluating the embedding potential and the final energies takes 0.3 s of these times.

### 7.3 Hybrid and meta-GGA functionals

**FDE.** Caffeine in water as in 7.2, laptop, 4 threads, density fitting (`DFT`: def2-universal-jkfit for
Coulomb and exchange; `FDE`: def2-universal-jfit for the Coulomb term and def2-universal-jkfit on
the atoms of a hybrid subsystem for its exact exchange):

| | caffeine + 22 H2O | caffeine + 51 H2O |
|---|---|---|
| FDE, PBE0 for the caffeine, PBE for the water, frozen environment | 12.0 s, 2.2 GB | 33.9 s, 4.0 GB |
| the same with freeze-and-thaw to convergence (2 cycles) | 19.3 s, 2.4 GB | |
| FDE, PBE0 for both subsystems, frozen environment | 24.7 s, 3.8 GB | |
| KS-DFT, PBE0, whole system | 88.9 s, 4.5 GB | not run |

The exact exchange of the caffeine adds 1 s of setup (1470 auxiliary functions, 0.5 GB of
three-center rows) and 0.09 s per SCF iteration to the PBE calculation of 7.2. In the Kohn-Sham
calculation of the whole system the exchange matrix takes 59 of the 89 s (4396 auxiliary functions,
2.4 GB of rows); for caffeine + 51 H2O its rows alone would need about 8 GB, which is why that
calculation was not run on this machine.

**sDFT.** Water clusters, laptop, 4 threads, defaults (the non-additive functional is PBE, BLYP for
B3LYP):

| (H2O)20 | sDFT | KS-DFT |
|---|---|---|
| PBE | 2.8 s, 0.5 GB | 8.5 s, 1.3 GB |
| PBE0 | 4.8 s, 0.5 GB | 22.3 s, 2.9 GB |
| B3LYP | 5.0 s, 0.5 GB | 25.7 s, 2.7 GB |
| TPSS | 12.4 s, 0.5 GB (7.3 s with `rho_cutoff_xc = 1e-6`) | 18.9 s, 1.3 GB |
| r2SCAN | 15.6 s, 0.5 GB | 20.2 s, 1.3 GB |

| (H2O)47, in the order measured | sDFT |
|---|---|
| PBE | 8.0 s |
| PBE0 | 14.0 s (exchange: 0.5 s of setup, 0.3 s in the 10 cycles) |
| B3LYP | 15.3 s |
| TPSS with `rho_cutoff_xc = 1e-6` | 20.0 s |
| TPSS | 39.9 s |
| PBE again | 10.1 s |
| KS-DFT, TPSS | 105.6 s, 3.3 GB |
| PBE again | 12.1 s |

The laptop is passively cooled and slows down under sustained load, as the repeated PBE run shows;
the later rows of the second table are correspondingly too slow (by up to 1.5 for the Kohn-Sham
run). The exact exchange is a small part of a hybrid sDFT calculation. What costs, for hybrids and
much more for meta-GGAs, is the evaluation of the subsystem functional for every subsystem at every
point (section 2.1): the grid pass takes 4.7 s for PBE, 10.0 s for PBE0, 36.6 s for TPSS and 16.7 s
for TPSS with `rho_cutoff_xc = 1e-6` (energy unchanged to 2e-10 Ha). For 20 molecules sDFT
therefore keeps a factor of four to five over Kohn-Sham DFT for hybrids, while for meta-GGAs the
factor is 1.3 to 1.5 (about two for 47 molecules) with the default cutoff.
