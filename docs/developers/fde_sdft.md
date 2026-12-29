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
(Coulomb metric). Examples: `examples/ex22` to `ex29`. Tests: `tests/test_kedf.py`,
`tests/test_embedding_kernels.py`, `tests/test_fde_sdft.py`.

Both modules are for closed-shell subsystems, with the natively implemented functionals: LDA, GGA,
meta-GGA or a global hybrid (B3LYP, B3LYP5, PBE0) for the subsystems, an LDA or GGA for the
non-additive term. They run on the CPU or, with `use_gpu=True`, on a GPU (section 8; code in
`pyfock/Integrals/eval_xc_emb_cupy.py`, `eval_xc_emb_cuda_kernels.py`, `pyfock/XC/kinetic_cuda.py` and
`pyfock/Embedding_Helper_cupy.py`, tests in `tests/test_fde_sdft_gpu.py`).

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
for TPSS and 990 ns for r2SCAN against 68 ns when this was measured), it is the largest part of a
cycle. (Both have had analytic potentials since and cost about twice PBE; the meta-GGA times in this
document are from before, see section 4.1 of `docs/developers/xc_algo3.md` for new ones.) The kernel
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

For large systems the dense metric is replaced by a sparse representation and an iterative solution of
the fitting equations (`fit_solver`, section 9); what follows describes the dense fit, which is used up to
about 120 water molecules.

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
iteration for the change of the density (`Integrals.jk_4c2e`, see
[four_center_integrals.md](four_center_integrals.md), with the shell pairs restricted to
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
  functions and diagonalized in the spherical ones. The density fit uses the spherical auxiliary
  functions, represented in the Cartesian ones: the metric is projected in place onto the spherical
  functions of every shell (`Basis.spherical_projection_inplace`, `P V P^T` with the block-diagonal
  projector `P = sph2cart_basis() @ cart2sph_basis()`, the identity for s and p shells) and its
  diagonal shifted by 1e-12, with no dense transformation matrix and no second copy of the metric.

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
`fde.energies['embedding_potential_expectation']`. `examples/ex29` does this for CCSD in PySCF.
A Kohn-Sham calculation of the active subsystem in PySCF with the exported potential (PySCF's own
grid and exact Coulomb term) reproduces `active_in_embedding_potential` to 2e-7 Ha.

## 4. Options

Shared by both classes: `xc`, `xc_nadd`, `kedf`, `basis_expansion`, `conv_crit`, `ncores`, `isDF`,
`rys`, `threshold_4c2e`, `threshold_schwarz`, `strict_schwarz`, `multipole_options`,
`max_memory_ints3c2e`, `sao`, `grids`, `gridsLevel`, `grids_scheme`, `grids_options`,
`prune_grids`, `harris_step`, `use_gpu` (section 8), `verbose`. With `harris_step = True` both classes also return
`Harris_energy` (in `energies['harris']` as well) and `harris`, a dictionary with the pieces of that
energy and the timings of the step (sections 6.1 and 6.2).

`FDE`: `active_atoms`, `charge_active`, `xc_env`, `auxbasis_exchange`, `fat_cycles`,
`fat_conv_crit`, `max_itr`, `env_dmat`, `active_dmat`, `save_ao_values`,
`save_embedding_potential`, `embedding_potential_file`. Results: `Total_energy`, `energies`,
`fat_energies`, `dmat_active`, `dmat_env`, `mol_active`, `basis_active`, `embedding_potential`,
`embedding_potential_parts`. In `energies`, `xc_active` and `xc_env` are the semilocal parts and
`exact_exchange_active` and `exact_exchange_env` the exact exchange of a hybrid (0 otherwise).

With `env_dmat` the given matrix is used as the density matrix of the environment as it is, and
the calculation of the isolated environment is skipped. It may be a sum of fragment densities, in
particular `sDFT.total_density_matrix()` of an `sDFT` calculation of the environment alone
(`examples/ex27`), which is the cheap way to a frozen density of a large environment of small
molecules (section 7.2). The reported total energy then treats that density like the density of one
determinant and lacks the non-additive kinetic energy between the fragments, a constant while the
environment is frozen: adding `energies['kinetic_nonadditive']` of the `sDFT` calculation gives
the energy of the subsystem functional of all fragments (when `xc_nadd` is the functional of the
subsystems). The embedding potential and energy differences of the active subsystem are unaffected.

`sDFT`: `subsystems`, `charges`, `max_cycles`, `diis_space`, `auxbasis_exchange`, `ao_cutoff`,
`rho_cutoff`, `rho_cutoff_xc`, `dmats_guess`, `harris_direct` (section 6.2), and `fit_solver`, `fit_direct_max`, `fit_options` (the fit of
the total density with the dense metric or without it, section 9). Results: `Total_energy`, `energies`, `dmats`,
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
XC_algo=3 (energy to 1e-13, matrix to 1e-12 for TPSS), the potential with a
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
`Harris_energy` (`examples/ex25`; section 6.2 describes how it is evaluated).

Water clusters with def2-TZVP (PBE, LC94, monomolecular expansion, density fitting, level-3 grids),
differences to Kohn-Sham DFT of the whole cluster in mHa:

| system | sDFT - KS | Harris - KS |
|---|---|---|
| (H2O)5 | +6.59 | -0.09 |
| (H2O)10 | +12.21 | -0.11 |
| (H2O)20 | +13.22 | -0.25 |
| (H2O)32 | +24.59 | -0.22 |
| (H2O)47 | +34.76 | -0.22 |
| (H2O)76 | +64.71 | -0.34 |
| (H2O)100 | +95.34 | -0.67 |
| (H2O)139 | +150.00 | -0.76 |
| (H2O)300 | +188.80 | -2.05 |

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
* There are no forces for the Harris energy.

### 6.2 How the Harris step is evaluated

In the monomolecular expansion with density fitting (`harris_direct = True`, the default) the step uses what
the last cycle of the subsystem calculation already knows (`pyfock/Harris_Helper.py`):

* **Within the subsystems** the one-electron and Coulomb blocks of the last cycle are taken over.
* **Between the subsystems** the fit coefficients of the total density are known, so `V_nuc + J` is the
  matrix of one known potential, that of the fitted density and the nuclei
  (`pyfock/Integrals/intersubsystem_matrix.py`). The potential is expanded in Hermite Gaussians and
  contracted with the products of basis functions in one direct pass (L. E. McMurchie and E. R. Davidson,
  J. Comput. Phys. 26, 218 (1978); C. A. White and M. Head-Gordon, J. Chem. Phys. 104, 2620 (1996)). Distant
  sources enter through local multipole expansions in boxes, as in the continuous fast multipole method
  (C. A. White et al., Chem. Phys. Lett. 230, 8 (1994)). No three-center integral is stored.
* **Exchange-correlation**: one pass over the existing partition of the grid
  (`pyfock/Integrals/eval_xc_whole.py`), the density from the subsystem blocks and the potential for all pairs
  of functions. Products of functions below 1e-10 are left out.
* **Eigenvalue sum**: the occupied orbitals of the subsystems nearly span the occupied space of the whole
  system. That space is relaxed with preconditioned conjugate gradients (M. C. Payne et al., Rev. Mod. Phys.
  64, 1045 (1992)) in four iterations for the water clusters; the lowest unoccupied level for the gap comes
  from Davidson's method (J. Comput. Phys. 17, 87 (1975)). The result agrees with LAPACK to 1e-9 Ha. LAPACK
  is used below 1000 basis functions and whenever the iterations do not converge or an unoccupied level lies
  below the occupied ones.

The GPU version (section 8.7) follows the same steps. With `harris_direct = False`, and always in FDE, in the
supermolecular expansion and with four-center integrals, `pyfock.Embedding_Helper.harris_energy` (or its GPU
version) evaluates everything anew.

**Accuracy.** For (H2O)47, (H2O)76 and (H2O)100 with def2-TZVP, much tighter thresholds of the integrals between
the subsystems change the energy by 1e-8 Ha or less; keeping products of functions down to 1e-14 in the
exchange-correlation pass changes that of (H2O)47 by 2e-8 Ha. The convergence of the densities matters more:
with `conv_crit = 1e-9` instead of 1e-7 the Harris energy changes by 1.6e-6 Ha for (H2O)47 with def2-TZVP, and
by 1.3e-5 and 4.0e-5 Ha for (H2O)47 and (H2O)139 with def2-SVP. The two routes agree to 8.1e-6 Ha up to (H2O)139
with def2-TZVP and to 3.8e-6 Ha up to (H2O)300 with def2-SVP, and to 1.3e-5 Ha for (H2O)300 with def2-TZVP.
Against PySCF the largest error of an element of `T + V_nuc + J` between the molecules of (H2O)5 (def2-TZVP) is
1.4e-8 Ha. The Harris energy of the water trimer agrees with PySCF's integrals and grid to 2.2e-9 Ha
(`tests/short/h2o_trimer_sdft_pbe_lc94_svp_harris`).

The strict Schwarz screening leaves pairs of functions out of the Coulomb matrix. `harris_energy` used to keep
their attraction by the nuclei, so that the far field of a large cluster did not cancel: the error was below
0.004 mHa up to (H2O)32, but 0.04, 0.25, 0.59 and 1.5 mHa for (H2O)47, 76, 100 and 139 with def2-TZVP. Both
routines, on the CPU and on the GPU, now leave out the same pairs in both.

**Timings.** PBE with LC94, `conv_crit = 1e-7`, 32 threads of a node with 2 x 24 cores (Xeon Platinum 8360Y) and 257 GB,
one calculation per node, kernels compiled beforehand. Wall time of `scf()` in s and peak memory in GB:

| basis | molecules | functions | sDFT | sDFT + step, anew | sDFT + step, direct | KS-DFT | step, anew | step, direct |
|---|---|---|---|---|---|---|---|---|
| def2-SVP | 47 | 1175 | 3.2, 1.2 | 6.0, 3.8 | 3.8, 1.3 | 22.6, 4.2 | 2.9 | 0.67 |
| def2-SVP | 76 | 1900 | 5.8, 1.7 | 11.2, 6.7 | 6.9, 1.9 | 49.3, 7.8 | 5.5 | 1.2 |
| def2-SVP | 100 | 2500 | 7.3, 2.2 | 16.4, 9.7 | 9.0, 2.4 | 72.8, 11.3 | 9.0 | 1.7 |
| def2-SVP | 139 | 3475 | 11.7, 2.6 | 27.0, 13.7 | 14.1, 2.6 | 138.9, 18.0 | 15.5 | 2.7 |
| def2-SVP | 300 | 7500 | 31.8, 5.0 | 92.7, 35.9 | 41.1, 5.0 | 758.5, 55.9 | 60.3 | 9.3 |
| def2-SVP | 500 | 12500 | 66.6, 8.1 | 279.8, 72.8 | 89.6, 9.5 | not run | 168.0 | 23.9 |
| def2-TZVP | 47 | 2256 | 4.6, 2.0 | 13.0, 10.1 | 6.1, 2.1 | 59.8, 11.2 | 8.3 | 1.3 |
| def2-TZVP | 76 | 3648 | 8.6, 3.2 | 26.5, 19.4 | 10.9, 3.3 | 150.9, 22.1 | 17.9 | 2.4 |
| def2-TZVP | 100 | 4800 | 10.9, 4.2 | 41.9, 28.8 | 14.1, 4.3 | 202.4, 33.4 | 31.1 | 3.4 |
| def2-TZVP | 139 | 6672 | 17.1, 5.4 | 74.1, 42.8 | 23.3, 5.5 | 527.1, 51.1 | 56.6 | 6.1 |
| def2-TZVP | 300 | 14400 | 44.9, 11.6 | 285.0, 114.8 | 70.6, 11.8 | 4260.7, 174.7 | 240.6 | 25.0 |

(The columns "anew" were measured before the screening of the nuclear attraction was corrected, and the thread
scaling below with the products of the exchange-correlation pass in single precision. Double precision, which
the code now uses, takes 1.15 s instead of 0.92 s in this pass for (H2O)47 with def2-TZVP on 4 threads of an
Apple M4.)

Thread scaling of the step for (H2O)100 with def2-TZVP, wall time in s:

| threads | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| step, anew | 307.4 | | 103.9 | | 41.3 | 31.1 |
| step, direct | 30.6 | 16.8 | 9.2 | 5.7 | 4.0 | 3.6 |
| speedup, efficiency | | 1.8, 91 % | 3.3, 83 % | 5.4, 67 % | 7.7, 48 % | 8.4, 26 % |
| of it integrals and exchange-correlation | 25.2 | 12.6 | 6.5 | 3.4 | 1.9 | 1.2 |
| speedup, efficiency | | 2.0, 100 % | 3.9, 97 % | 7.4, 92 % | 13.3, 83 % | 21.4, 67 % |
| of it eigenvalue sum | 5.4 | 4.1 | 2.7 | 2.3 | 2.1 | 2.5 |

The matrix is no longer the expensive part. The eigenvalue sum gains nothing beyond 8 to 16 threads, because the
triangular solves of the preconditioner do not (0.12 s per iteration on 4 threads and 0.09 s on 16), and it is
two thirds of the step at 100 molecules and four fifths at 300.

## 7. Timings

PBE with LC94, def2-SVP (Cartesian functions) with def2-universal-jfit, level-3 grids,
`conv_crit = 1e-7`. Wall time of `scf()` in a fresh process with the compiled kernels in the Numba
cache; building `Mol` and `Basis` (the same for all methods) is not included. Kohn-Sham DFT is `DFT`
with its defaults (DF_algo=12, XC_algo=3). Memory is the peak resident set size of the process.
One calculation at a time; `benchmarks_tests/benchmark_FDE_sDFT.py` runs one such calculation
(the water clusters are in `benchmarks_tests/structures`, the solvated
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
  from `sDFT` of the environment alone and be passed as `env_dmat` (`examples/ex27`): 23 s instead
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

## 8. GPU (`use_gpu=True`)

```python
sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=4, use_gpu=True)
energy, dmats = sdft.scf()
fde = FDE(mol, basis, active_atoms=range(24), xc='PBE', kedf='LC94', ncores=4, use_gpu=True)
energy, dmat_active = fde.scf()
```

Both classes run on one CUDA GPU (CuPy and Numba CUDA) with the options and results of the CPU (the
densities, orbitals, energies and the embedding potential come back as NumPy arrays, the embedding
potential files are the same). On the device: the grid terms of all subsystems, the density-fitted
Coulomb term (metric, its Cholesky factor, the three-center plan, the `gamma` and `J` passes), the
linear algebra of the subsystem blocks and DIIS, the nuclear attraction of the one-electron blocks,
the density on the grid for its pruning, the grid itself where the card's double precision is fast,
and the Harris step. The density matrices, Kohn-Sham matrices and the DIIS history stay on the device
across the cycles (and across the freeze-and-thaw cycles of FDE); a cycle sends a few scalars to the
host. On the host: the k-d tree partition of the grid (once), the metadata of the DF_algo=12 plan,
the overlap, kinetic-energy and Schwarz factors of the blocks (one percent of the one-electron work),
the starting density, and two optional terms with their CPU code: the exact exchange of hybrid
subsystems (RI-K; the occupied orbitals go to the host and the exchange blocks back in every cycle)
and the four-center Coulomb term (`isDF = False`). Closed shells, as on the CPU.

Code: `pyfock/Integrals/eval_xc_emb_cupy.py` and `eval_xc_emb_cuda_kernels.py` (grid terms),
`pyfock/XC/kinetic_cuda.py` (the kinetic-energy functionals as CUDA device functions; they equal those
of `pyfock.XC.kinetic` to rounding), `pyfock/Embedding_Helper_cupy.py` (density fitting, DIIS, linear
algebra, one-electron blocks, Harris step), `pyfock/Integrals/df_algo12_helpers_cupy.py`
(`build_plan_cupy(shell_groups=...)`). Tests: `tests/test_fde_sdft_gpu.py`.

### 8.1 Grid terms of all subsystems

The CPU kernel (section 2.1) works leaf by leaf; the device kernels keep its leaves (the plan of
XC_algo=3, uploaded as for the GPU algorithm 4) and the decomposition into *segments*: the function
list of a leaf is sorted by subsystem, so the functions of one subsystem are a run of its columns. What
decides the design is how small the segments are. For the 139-molecule cluster (def2-SVP) a leaf
carries 152 functions from 33 subsystems on average; a quarter of the segments are a single function
and another 38 % two (the diffuse s functions of molecules further away). The products with the
density and potential blocks then cost `sum_I n_I^2 = 1722` per point, against `npad^2 = 25 953` for
the dense leaf products of the GPU algorithm 4, so the kernels work segment by segment instead of with
batched GEMMs over whole leaves:

* The basis functions of a chunk of leaves are evaluated in a *function-major* layout (one row of
  points per function; the shell-warp kernel of algorithm 4 with every lane writing its own point).
* Density: one block per leaf and one thread per point; every thread goes through the segments of its
  leaf in order and forms `F_j = sum_i chi_i D^I_ij` and `rho_I = sum_j F_j chi_j` (and the gradient,
  and tau for a meta-GGA), reading the block of the subsystem through the subsystem-local index of
  every column (the same element for all threads of a warp: a broadcast). The densities of the
  subsystems are stored per *pair* (subsystem, point), their sum per point in a fixed order.
* Functionals: those of the total density once per point (the CuPy implementations of the native xc
  functionals, the kinetic functional as a device function); the subsystem's own terms per pair, the
  kinetic functional where `rho_I > rho_cutoff` and, when the subsystem and non-additive xc functionals
  differ, both where `rho_I > rho_cutoff_xc` (those pairs are gathered first).
* Pair kernel: the factors of the potential of every pair applied to the segment's functions,
  `Bm = f0 chi + f . grad chi` (and `ft d_c chi` for a meta-GGA), and the energy terms of every segment
  (warp sums, then one atomic addition per warp).
* Potential: one block per leaf, its threads over the elements `(i, j)` of the blocks of all segments
  of the leaf, `M_ij = sum_k chi_ik Bm_jk` over the leaf's points, added to the subsystem's block with an
  atomic addition; `V_I = M_I + M_I^T` at the end.

On an RTX 5070 one evaluation for 139 molecules (4.7 million points) took 1.72 s with a first mapping
(a warp per point with its lanes over the functions of a segment, a 32 x 32 tile per segment for the
potential) and takes 0.44 s with these kernels (basis functions 0.16 s, density 0.075 s, functionals
0.04 s, pair kernel 0.11 s, potential 0.07 s), against about 1.0 s per cycle for the CPU kernel on 16
threads of a Core i9-12900K. `eval_subsystems_cupy(..., precision=cupy.float32)` evaluates the basis
functions and products in single precision (0.25 s; the xc energy then moves by ~1e-4 Ha for 139
molecules); `sDFT` uses double precision throughout. The pair kernel is half fp64 transcendentals of the
kinetic functional, which a GeForce card runs at 1/64 of its single-precision rate.

The xc functionals of the GPU are the CuPy implementations, those of the CPU kernels the NumPy/Numba ones;
both floor the density at 1e-12. (The CuPy versions of B88 exchange and LYP correlation did not, and a BLYP
embedding potential differed from the CPU's by up to 7e-7, because FDE evaluates the active density down to
1e-13; they now floor it as well, which also affects the GPU algorithm 4 of `DFT`, at points of negligible
density.)

### 8.2 Coulomb term

The fit is that of section 2.2. The metric is computed on the device (`rys_2c2e_symm_cupy`) on cards
with fast double precision (an A100) and on the host otherwise (`mmd_2c2e_symm`, as on the CPU; on a
GeForce card it is faster there); the two agree to 2e-12 and change the energy of 139 molecules by
1.3e-11 Ha. In spherical functions it is projected in place on the device
(`Basis_cupy.spherical_projection_inplace_cupy`, which KS-DFT's fit on the GPU uses as well: the rows,
then the columns, of the d and higher shells gathered in chunks of at most 256 MB and multiplied by the
projector of their angular momentum). The metric is
factorized in its own memory (cuSOLVER `potrf`, no copy: 14.5 GB for the 42 500 auxiliary functions of
500 molecules), and every cycle solves with the factor (two triangular solves). The three-center plan is the GPU plan of DF_algo=12 restricted to the pairs within the
subsystems (`build_plan_cupy(shell_groups=...)`, the argument of the CPU builder); `gamma` and `J` run
on dense device matrices of the whole basis that are only filled within the blocks (1.25 GB each for
500 molecules).

### 8.3 Linear algebra, DIIS, setup

* The orthogonalizers of the blocks are computed on the host exactly as on the CPU and uploaded once;
  the transformations are batched matrix products over the subsystems of the same size, and the
  diagonalization of a batch is one call of `cupy.linalg.eigh` on the stack (cuSOLVER `syevjBatched` for
  blocks of up to 32 functions; 8 ms for 500 blocks of 25 functions on the RTX 5070).
* DIIS keeps its history on the device; the inner products are row-wise reductions, the small linear
  system is solved on the host.
* One-electron blocks: overlap, kinetic energy and Schwarz factors on the host (the first pass of
  `block_one_electron`), the attraction by all nuclei (99 % of the work: 6.6 of 6.7 s for 300 molecules
  on 4 threads) on the device, with the kernel of `nuc_mat_symm_cupy` restricted to the pairs within
  the blocks by its Schwarz screen.
* The grid is built on the device when the card's double precision is at least a quarter of its
  single-precision rate (`grids_options={'use_gpu': ...}` overrides this); on the RTX 5070 the screened
  GPU Becke partition takes 7 s for 139 molecules, the threaded CPU one 2.5 s (16 threads).
* Pruning: after the starting density has been evaluated on the device, the dropped points are removed
  from the plan as it is (`eval_xc_emb_cupy.compact_plan`: the leaves keep their shell lists, the device
  copy is compacted on the device) instead of partitioning the grid a second time.

### 8.4 FDE and the supermolecular expansion

One density on a frozen background (`eval_embedded_cupy`) uses the passes of the GPU algorithm 4 (the
leaves' blocks of the density matrix gathered, batched GEMMs), with the background added to the density
before the functionals and the terms of the active density evaluated as in `eval_xc_emb.eval_embedded`.
`FDE` runs the same methods on the host or on the device (NumPy or CuPy arrays); its embedding potential
is copied to the host at the end, so `embedding_potential_matrix` and `write_embedding_potential` are
unchanged. The supermolecular expansion of `sDFT` evaluates every subsystem in the background of the
others with the same function.

### 8.5 Validation

Against the CPU code, on the RTX 5070 (the same tests pass on an A100 80GB):

| what | GPU - CPU |
|---|---|
| kinetic functionals, all 29 (`kedf_compute_cupy`) | 1e-15 relative (1e-11 to 7e-10 where a derivative is a difference of nearly equal terms) |
| grid terms of all subsystems: LDA/TF, PBE/LC94, PBE without kinetic functional, TPSS/LC94 (also with `rho_cutoff_xc = 1e-6`), BLYP/APBEK with PBE non-additive, PBE0 (semilocal part) | energies 9e-13 Ha, subsystem energies 2e-13, potential blocks 3e-15 (TPSS 2e-12: CuPy against Numba meta-GGA) |
| one density on a frozen background (PBE, LDA, TPSS, BLYP/PBE; with and without the subsystem potential) | energies 1e-13 Ha, potential 6e-13 (largest element 47) |
| sDFT, 5 molecules: monomolecular PBE/LC94, LDA/TF, TPSS/LC94, BP86/TW02 with PBE non-additive, PBE0, four-center integrals, spherical functions, Harris step; supermolecular PBE/LC94, LDA/TF four-center, PBE with the Harris step | total energy 1.1e-12 Ha, Harris energy 1.5e-11 Ha, the same number of cycles |
| FDE, 5 molecules (3 + 12 atoms): frozen environment, freeze-and-thaw, LDA/TF four-center, supermolecular, TPSS, PBE0 active / PBE environment, spherical functions, Harris step | total energy 1e-12 Ha in the same iterations of every SCF; embedding potential and the written `.npz`/text files 2e-12 |
| sDFT, water clusters of 32 to 500 molecules, PBE/LC94 (section 8.6) | 1.5e-11 Ha ((H2O)139 of the paper set, 10 cycles on both) to 5e-10 Ha ((H2O)500, 12 cycles on both) |

`tests/test_fde_sdft_gpu.py` (marked `gpu`, 49 tests; an earlier set of 33 took 26 s on the RTX 5070 with the
kernels compiled) checks these with tolerances of 1e-9 Ha for the energies (1e-10 for the grid terms), the same
numbers of cycles and iterations, and the embedding-potential files. A calculation runs on the default CUDA
stream and makes the stream of the caller current again afterwards, so that sDFT and FDE can follow any other
GPU calculation in the same process.

### 8.6 Timings

Water spheres of 32, 139, 300 and 500 molecules carved from one liquid-water snapshot
(`benchmarks_tests/sdft_gpu_water`: the structures, one directory per run with its script, log and results,
`collect.py` and a README), PBE with LC94, def2-SVP (Cartesian), def2-universal-jfit, level-3 grid pruned by
the starting density, `conv_crit = 1e-7`, one subsystem per molecule. Wall time of `scf()`: GPU runs after a
warm-up calculation of the same system in the same process, CPU runs after a 5-molecule warm-up (the
compiled kernels loaded). The GPU is an A100 80GB PCIe with 4 host cores of its node (Xeon E5-2650 v4); the
CPU reference is a complete ara CPU node (2 x 12-core Xeon E5-2650 v4, all 48 hardware threads; one thread
per physical core, pinned, is 1 to 5 % slower), next to a Core i9-12900K at 16 threads and an RTX 5070
(12 GB, 4 host threads):

| molecules | basis / auxiliary functions | grid points | A100 | ara node, 48 threads | i9-12900K, 16 threads | RTX 5070 | A100 vs ara node |
|---|---|---|---|---|---|---|---|
| 32 | 800 / 2 720 | 0.88 M | 1.2 s | 3.2 s | 2.4 s | 1.7 s | 2.6x |
| 139 | 3 475 / 11 815 | 3.7 M | 7.7 s | 21.7 s | 21.8 s | 16.9 s | 2.8x |
| 300 | 7 500 / 25 500 | 7.9 M | 23.0 s | 68.0 s | 83.8 s | 120 s (pages) | 3.0x |
| 500 | 12 500 / 42 500 | 13.2 M | 53.2 s | 163.7 s | | | 3.1x |

Every run of a size converges in the same number of cycles (10, 12, 12, 12) to energies within 5e-10 Ha
of each other; for (H2O)500 -38142.5328396932 Ha on the CPU node and -38142.5328396937 Ha on the A100. The
500-molecule calculation needs 27 GB of host memory on the CPU (the metric alone is 14.5 GB), 11.6 GB of
host and at most 45 GB of device memory on the A100 (including the blocks CuPy keeps for reuse).

The cycles and the setup gain differently (A100 against the 48 threads of the ara node):

| molecules | time per cycle (grid terms, Coulomb, DIIS) | setup (everything else) |
|---|---|---|
| 139 | 0.24 s against 1.22 s (5.0x) | 4.8 s against 7.0 s (1.5x) |
| 300 | 0.65 s against 3.08 s (4.8x) | 15.3 s against 31.0 s (2.0x) |
| 500 | 1.31 s against 5.36 s (4.1x) | 37.4 s against 99.3 s (2.7x) |

Steps of the 500-molecule calculation in s:

| step | A100 | ara node, 48 threads |
|---|---|---|
| one-electron integrals | 3.94 | 11.76 |
| metric / its Cholesky factorization / three-center plan | 5.97 / 1.60 / 2.30 | 9.30 / 42.52 / 3.46 |
| grid construction | 11.79 | 28.25 |
| grid partition and pruning | 11.43 | 3.57 |
| Coulomb matrices, 12 cycles (`gamma` / solve / `J`) | 7.86 (3.26 / 0.24 / 4.36) | 21.96 (7.18 / 7.26 / 6.96) |
| exchange-correlation and non-additive terms, 12 cycles | 7.82 | 41.71 |
| DIIS and diagonalization, 12 cycles | 0.10 | 0.67 |
| complete `scf()` | 53.19 | 163.68 |

One evaluation of the grid terms takes 0.65 s on the A100 (basis functions 0.13 s, densities 0.18 s,
functionals 0.05 s, pair kernel 0.10 s, potential 0.14 s) against 3.5 s on the CPU node, and it grows
linearly (0.18, 0.39 and 0.65 s for 139, 300 and 500 molecules). What dominates the A100 run at 500 molecules
is setup that grows quadratically with the system or runs on the four host cores: the Becke partition of the
grid (it evaluates the cell function of an atom over all atoms, for every point, as the CPU kernel it
reproduces: 0.8, 4.1 and 11.8 s), the partition of the grid into leaves and its device tables (the k-d tree
and the shell lists on the host), the metric (Rys quadrature, one element per thread) and the attraction of
the blocks by all nuclei (the kernel of `nuc_mat_symm_cupy`). These are the steps to move to the device or to
make linear for larger systems; the Cholesky factorization, the largest step on the CPU, takes 1.6 s on the
A100.

The RTX 5070 runs double precision at 1/64 of its single-precision rate and has 12 GB: it is 1.3 to 1.4
times faster than 16 threads of the i9 up to 139 molecules; at 300 molecules the calculation needs 12.8 GB
(the factor of the metric alone 5.2 GB), the driver pages and the run is slower than the CPU.

Larger spheres, the Harris step and Kohn-Sham DFT of the whole system (`benchmarks_tests/sdft_gpu_water/final`,
same settings, 24 threads of the ara node, one per physical core). Its spheres are complete; the spheres above
miss 1 to 46 molecules of the liquid within their radius, which does not affect the comparison of machines.
Wall time of `scf()` in s:

| molecules | sDFT, 24 threads | sDFT, A100 | sDFT + Harris step, 24 threads | sDFT + Harris step, A100 | KS-DFT, 24 threads |
|---|---|---|---|---|---|
| 139 | 22.4 | 7.7 | 46.0 | 13.2 | 230.5 |
| 300 | 69.4 | 23.0 | 204.6 | 74.5 | 1499 |
| 500 | 175.7 | 53.7 | 623.9 | | |
| 800 | 443.0 | 147.5 | | | |

sDFT lies 8.2, 10.4 and 10.9 mHa per molecule above KS-DFT for 32, 139 and 300 molecules; with the Harris
step 0.44, 0.45 and 0.47 mHa per molecule below it. The CPU and the A100 agree to 1.4e-9 Ha (800 molecules).

### 8.7 The Harris step on the GPU

`pyfock/Harris_Helper_cupy.py` follows section 6.2 step by step, with every matrix of the whole system on the
device and at most three of them at a time:

* **Between the subsystems** (`pyfock/Integrals/intersubsystem_matrix_cupy.py`): the significant products of
  primitives are listed on the host, sorted by their total angular momentum and box, and each is evaluated by
  one warp, whose lanes share the recurrences and run over the auxiliary primitives of the box, sorted by
  angular momentum and by reach. The distant sources enter through the local expansion of the box.
* **Exchange-correlation** (`pyfock/Integrals/eval_xc_whole_cupy.py`): the products are batched GEMMs. The
  leaves of the grid are sorted by their padded size, because every size is a batched product of its own:
  (H2O)47 with def2-TZVP has 51 sizes, but the size changes 6886 times in the spatial order, and sorting made
  the products about ten times faster. When the device runs out of memory the pass goes on after the last
  complete chunk with smaller ones.
* **Eigenvalue sum**: the solver of the CPU with cuBLAS and cuSOLVER; below 1000 functions, or when the iterations
  do not converge, the matrix is diagonalized with cuSOLVER.

The exact exchange of a hybrid functional and the matrix of effective core potentials come from the host.

**Accuracy.** With `conv_crit = 1e-7` the Harris energies of the clusters in the table differ from those of
the CPU by 1.9e-8 to 9.4e-8 Ha. The exchange-correlation pass of the GPU keeps smaller products (down to 1e-12,
on the CPU 1e-10), which makes 2e-8 Ha for (H2O)47 with def2-TZVP. For systems of 5 to 14 atoms (def2-SVP,
`conv_crit = 1e-9`) with PBE, LDA, TPSS, PBE0, spherical functions, an effective core potential and `ao_cutoff`
both agree to 5e-11 Ha.

**Timings.** PBE with LC94, `conv_crit = 1e-7`, A100 with 40 GB and 8 threads of its node (ara), one calculation
per process after a warm-up with 5 and 47 molecules. Wall time in s and the largest device memory in GB, which
includes the blocks that CuPy keeps for reuse; "anew" is the previous GPU routine:

| basis | molecules | functions | sDFT + step, anew | sDFT + step, direct | step, anew | step, direct | integrals / XC / eigenvalues |
|---|---|---|---|---|---|---|---|
| def2-SVP | 47 | 1175 | 2.9, 14.6 | 2.1, 17.4 | 1.12 | 0.28 | 0.10 / 0.07 / 0.10 |
| def2-SVP | 139 | 3475 | 14.1, 22.2 | 12.5, 22.9 | 4.87 | 0.78 | 0.41 / 0.23 / 0.14 |
| def2-SVP | 300 | 7500 | out of memory | 29.1, 17.9 | | 2.25 | 1.28 / 0.54 / 0.42 |
| def2-TZVP | 47 | 2256 | 5.3, 19.6 | 3.5, 17.0 | 2.39 | 0.39 | 0.15 / 0.13 / 0.10 |
| def2-TZVP | 100 | 4800 | 15.9, 36.4 | 8.6, 15.7 | 8.49 | 0.88 | 0.38 / 0.31 / 0.18 |
| def2-TZVP | 139 | 6672 | out of memory | 16.1, 16.5 | | 1.33 | 0.61 / 0.46 / 0.26 |
| def2-TZVP | 300 | 14400 | not run | 42.0, 30.5 | | 4.08 | 1.80 / 1.03 / 1.25 |

**Memory and the largest systems.** The step needs matrices of the whole system, so it runs out of device memory
long before the subsystem calculation does. They are symmetric, and only one triangle of each is stored:

* The Kohn-Sham matrix and the overlap matrix share one square of `n (n + 1)` double-precision numbers, one in the
  triangle below the diagonal and the other in the one above it. The transformation to the orbitals of the
  subsystems overwrites this square block by block.
* The two matrices of the unoccupied orbitals, which the relaxation of the occupied space needs, share the first
  part of the same memory in the same way. The rest of it takes two of the factors in single precision, again as two
  triangles of one square, where it is large enough (it is for water with def2-SVP and def2-TZVP).
* The relaxation uses one factor per group of orbital energies (four for water). They are all kept if there is
  memory for them; otherwise some are computed again in every iteration.
* The other arrays of the relaxation (occupied times unoccupied orbitals) are reduced to six, two of them in single
  precision; everything else is computed in batches of orbitals.

Nothing is neglected, and the energies are those of the version with full matrices to all printed digits. On a P100,
for 700 molecules with def2-SVP, the arrays of the step take at most 5.5 GB instead of 11.8 GB, and the step takes
27.8 s instead of 28.6 s; for 400 molecules with def2-TZVP it takes 17.4 s instead of 17.6 s.

The partition of the grid needs a table of the leaves and the shells on the host. It is made in blocks of 256 MB: for
2000 molecules with def2-SVP (67 million points, 524 288 leaves, 24 000 shells) the partition takes at most 7.3 GB of
host memory instead of 19.8 GB.

Two kinds of memory that no array uses are given back to the device, once between the setup and the cycles of `sDFT`
and before and during the Harris step:

* *Stacks of the kernels.* The driver reserves the stack of the most demanding kernel for every thread the device
  can hold (221 184 on an A100) and keeps it: 4.1 GB after the nuclear attraction integrals (17 kB per thread),
  11.2 GB after a grid with `partition_radius` (49 kB). `cudaLimitStackSize` set to its initial value frees all but
  0.5 GB; a kernel that needs more gets it again when it is launched.
* *Blocks of CuPy's pool.* The pool cuts small arrays out of the blocks of freed matrices, which then cannot be
  given back. Every large matrix is freed as soon as it is not needed, and its block returned before the next
  allocation.

Largest clusters of water that run on one A100 (spheres cut from a snapshot of liquid water, `sao = True`, the default
grid, `max_memory_ints3c2e = 10`, `conv_crit = 1e-7`; sizes tried in steps of 50 molecules with def2-SVP and 25 with
def2-TZVP), before and after the storage of single triangles. The functions are Cartesian, because the matrices are
stored in them also with `sao = True`:

| card | basis | full matrices | triangles | first that fails | Cartesian functions | sDFT + step | step | host memory |
|---|---|---|---|---|---|---|---|---|
| 40 GB | def2-SVP | 1250 | 1950 | 2000 | 48 750 | 650 s | 96.6 s | 20.9 GB |
| 40 GB | def2-TZVP | 750 | 1200 | 1225 | 57 600 | 518 s | 87.9 s | 18.2 GB |
| 80 GB | def2-SVP | 1800 | 2800 | 2850 | 70 000 | 1252 s | 239 s | 37.3 GB |
| 80 GB | def2-TZVP | 1075 | 1725 | 1750 | 82 800 | 917 s | 207 s | 25.9 GB |

These sizes were searched with `partition_radius = 18` and `conv_crit = 1e-4`, and the largest one was repeated with
the default grid and `conv_crit = 1e-7`. The matrices of the whole system set the limit, so it grows with the square
root of the memory: twice the memory runs 1.4 times as many molecules.

The iterative solver needs a gap between the occupied and the unoccupied levels of the whole system. For spheres cut from
liquid water it is small with PBE and changes from one size to the next (0.007 to 0.029 Ha between 1325 and 1725
molecules with def2-TZVP); for 1400 molecules it is closed. The step then diagonalizes the whole matrix, which needs
several full matrices, and stops with an error message when they do not fit.

Near the limit the step takes longer, because there is no memory for all factors: with 1200 molecules and def2-TZVP
(or 1725 on the larger card) 16 factorizations are needed instead of four, with 2800 molecules and def2-SVP 19.

The Harris energies of 1000 molecules with def2-SVP and of 500 with def2-TZVP (`partition_radius = 18`) differ from
those of the CPU by 4.4e-7 and 1.9e-7 Ha.

### 8.8 Limitations

* Meta-GGAs: the CuPy implementations of TPSS and r2SCAN dominate (4.2 s per evaluation for TPSS on the
  32 million pairs of 139 molecules on the RTX 5070, of 5.0 s); `rho_cutoff_xc` reduces the pairs.
* Hybrids (exact exchange) and four-center integrals run on the host (the CPU code), the rest on the GPU.
* Memory (dense fit, `fit_solver = 'direct'`; the numbers of this section): the dense metric
  (`8 naux^2` bytes) and, before the work of section 9, two dense matrices of the whole basis on the device; a
  12 GB card runs about 150 to 200 water molecules with def2-SVP without paging (300 need 12.8 GB),
  (H2O)800 runs on an 80 GB card (80.7 GB in use at the peak), (H2O)1000 does not (the metric alone is
  57.8 GB).
* The Harris step of FDE, of the supermolecular expansion and with `harris_direct = False` evaluates everything
  anew and builds the DF_algo=12 plan of all pairs of the whole system: 300 molecules with def2-SVP fit on the
  80 GB card, but not on one with 40 GB.
* Setup steps that grow quadratically or run on the host dominate the largest systems (section 8.6).

## 9. Large systems: the fit of the total density without the dense metric

The fit of section 2.2 is global on purpose: the total density in the auxiliary functions of the whole
system. With the dense metric its cost is global too, and beyond about 500 water molecules the calculations
of sections 7 and 8 stopped: on the CPU at the factorization of the metric, on the GPU at its size. This
section describes what failed, the fit that replaces the dense metric for large systems
(`fit_solver = 'iterative'`), and what else was changed so that an `sDFT` calculation needs memory
proportional to the size of the system. Both fits are available; `fit_solver = 'auto'` (default) takes the
dense one up to `fit_direct_max` auxiliary functions and the iterative one beyond.

### 9.1 What limited the dense fit

**Memory.** The metric `(P|Q)` of all auxiliary functions takes `8 naux^2` bytes: 14.5 GB for 500 water
molecules with def2-universal-jfit (85 Cartesian functions per molecule), 57.8 GB for 1000, 520 GB for 3000.
The DF_algo=12 driver additionally took the density and returned the Coulomb matrices as matrices of the whole
orbital basis (with a Schwarz table of the same size, and two more on the GPU), although only the blocks of
the subsystems are non-zero: 1.25 GB each for 500 molecules, 45 GB each for 3000.

**Spherical auxiliary functions.** With `sao` the fit space is spanned by the spherical functions, and the fit
was done with its Cartesian representation, the projected metric `P V P`. That matrix is singular (one null
direction per d shell, three per f and six per g: 14 per water molecule), and was made factorizable by adding
1e-12 to its diagonal. The pivots of the null directions are then 1e-12 next to rounding errors of the
elimination that reach 1e-13 for 139 molecules, a margin of one digit, and the shift lowers the fitted Coulomb
energy by `1e-12 |c|^2 / 2`: 3.7e-11 Hartree per water molecule (the difference between the SAO energies of
this section and those of section 8). The dense fit now fills the null space with the identity instead,
`P V P + (1 - P)` (`Basis.spherical_complement_add_inplace`, in place and block by block like the projection):
positive definite with the smallest eigenvalue of the spherical metric (9.5e-4 for 139 molecules; the
Cartesian metric has 5.8e-6) and the same fit, since right-hand sides and coefficients lie in the range of `P`.

**The factorization.** The failures that were reported as a metric that is "not positive definite" are
failures of the factorization routine, not properties of the matrix. On a 32-core node (OpenBLAS 0.3.27, 32
threads) LAPACK's `potrf` returns a non-positive pivot for the metric of 800 molecules (68 000 functions) at
pivot 51 073 and for 1000 molecules (85 000) at pivot 63 809: both a few dozen rows after three quarters of
the matrix, for Cartesian and for spherical functions alike, and a direct call of the routine on the
800-molecule metric ends in a segmentation fault. The same 800-molecule calculation runs on another machine
with 24 threads (section 8.6), where 1000 molecules fail in turn. From 32 768
auxiliary functions on, the dense fit therefore factors the metric with
`Integrals.cholesky_helpers.cho_factor_rows_blocked`: a right-looking blocked Cholesky written out with BLAS
calls on parts of the matrix (LAPACK only for diagonal blocks of 1024 rows, one triangular solve for the rows
below them, matrix products for the rest, all in place in the memory of the metric), which does the same work
(1.95 s instead of 1.61 s for the 11 815 functions of 139 molecules on 16 threads, with the same factor)
without handing the library a problem of that size. On the cluster it factors the metrics of 800 and 1000 molecules (68 000 and 85 000 functions), which the library routine does not, and a factorization of the 800-molecule matrix block by block finds all pivots positive (smallest 5.5e-4).

### 9.2 The Coulomb metric as an operator

`pyfock.Integrals.coulomb_metric_sparse.SparseCoulombMetric` represents the metric as `V = N + F`:

* `F` is the interaction of the multipole moments of the auxiliary functions about their own atoms (a
  Gaussian shell on one centre has a finite multipole expansion about it, so this is exact for charge
  distributions that do not overlap): for every pair of atoms further apart than the sum of their multipole
  radii, the bipolar expansion with irregular solid harmonics up to `l_A + l_B`. Applying `F` to a vector is
  one pass over the pairs of atoms, with 25 moments per oxygen atom.
* `N` is what the multipoles miss, stored as a sparse matrix (CSR): the integrals of the shell pairs of atoms
  closer than that, and, for pairs of atoms that are treated by multipoles but whose diffuse shells still
  overlap, the difference between the integral and its multipole value. A shell pair is stored when its
  penetration error (an `erfc` of the distance in units of the widths of the two shells) exceeds `precision`
  (1e-13). For liquid water this is about 1000 elements (13 kB) per function, within 18 bohr.

With spherical functions (`sao`) the operator is the metric of the spherical functions themselves, `C V C^T`,
which is positive definite: no projector and no null space. Against the dense matrix of 139 molecules the
product with a vector differs by 8.5e-14 of its norm; `dense()`, the diagonal and the blocks that the
preconditioner needs are exact. Memory: 0.9 GB per 1000 water molecules instead of 57.8 GB; it is built in
0.9 s for 1000 molecules on 32 threads (the dense metric of 500 molecules and its factorization: 28.6 s).

### 9.3 Solving the fitting equations

`pyfock.Integrals.coulomb_metric_solver` solves `V c = gamma` in every SCF cycle:

* **Solver.** Generalized conjugate residuals (the iterates of GMRES) with right preconditioning. The search
  directions and their images are kept from cycle to cycle: a solve starts from the solution of the previous
  cycle and first projects the new residual on the stored images, so that later cycles pay for the change of
  the density only (29, 24, 23, 19, 18, 16, 14, 12, 10, 9, 7 iterations in the eleven cycles of 500
  molecules). Before a solve ends, the residual is evaluated with the operator (the residual of the
  recurrence drifts from the true one when the metric is ill-conditioned) and the iterations continue from it
  if necessary. A direction that is numerically contained in the stored ones is replaced by the next vector
  of the Krylov space (generalized conjugate residuals stagnate where a step leaves the residual unchanged);
  a solve that would end more than ten times above its tolerance drops the stored directions once and goes
  on with new ones, and stops with `FitNotConverged` if that does not help.
* **Preconditioner.** Restricted additive Schwarz with one block per subsystem: the domain of a block is its
  own functions plus the s and p functions of the atoms within 8 bohr, the local problem is the inverse of
  the metric on the domain, of which the rows of the block itself are kept. The overlap is what makes it
  work: every hydrogen bond contributes one nearly dependent combination of diffuse s functions of its two
  molecules (canonical correlation 0.99), which a block-diagonal preconditioner does not see (1957 instead
  of 157 iterations for the SCF of 139 molecules; 462 with an overlap of 4 bohr, 122 with 12 bohr).
* **Coarse space.** The preconditioner is local, but the metric couples the charges of all subsystems at any
  distance: the collective charge modes are eigenvectors of the preconditioned operator whose number and
  eigenvalues grow with the system, and with them the iterations of the first solve (67 for 139 molecules,
  186 for 500, 308 for 800, 360 for 1000). They are removed by deflation with one vector per subsystem, the
  coefficients on the subsystem whose potential on it is that of its charge (`ChargeDeflation`). Each vector
  lives on one subsystem, so the far fields of all of them cost one pass over the pairs of atoms and are
  stored (subsystems x atoms x 25 numbers: 5.4 GB for 3000 molecules); the coarse matrix has one row per
  subsystem and is factored directly. With it the first solve takes 26 to 31 iterations for 139 to 2000
  molecules (9.7), and a whole SCF about 200 applications of the metric whatever the size.
* **Energy.** The Coulomb energy is evaluated as the robust functional `c . gamma - c . V c / 2`, i.e.
  `gamma . c / 2` plus half the overlap of `c` with the residual, which is of second order in the error of
  `c`. With the default tolerance (norm of the residual below 1e-6) the energy of 139 molecules is within
  7e-11 Hartree of the dense fit; with 1e-4 it is within 2e-10.

Cartesian auxiliary functions work with def2-universal-jfit as well, at about twice the number of iterations
(first solve: 49 for 139 molecules, 62 for 1000): their metric has 14 nearly dependent combinations per water
molecule (the s-type parts of the d, f and g shells against the s shells). These combinations carry charge,
which is why the coarse vectors are built from the eigenvectors of the metric of a subsystem above 1e-4 of its
largest eigenvalue: with the exact inverse the coarse space slows the first solve of 139 molecules down to
323 iterations (106 without it).

On the GPU (`Embedding_Helper_cupy.DensityFitSparseGPU`) the stored near field and the local inverses are
built on the host and uploaded; the products with the metric (cuSPARSE for the near field, one block of
threads per target atom for the multipoles), the preconditioner, the coarse space (its far fields are
evaluated on the device) and the solver itself run on the device.

### 9.4 Options, and where the iterative fit does not apply

* `fit_solver`: `'direct'` (the dense metric and its Cholesky factor), `'iterative'` (this section), or
  `'auto'` (default): the dense fit up to `fit_direct_max` auxiliary functions (10 000, about 120 water
  molecules), the iterative one beyond.
* `fit_options` (iterative fit): `tol` (1e-6), `precision` (1e-13), `overlap_radius` (8 bohr), `overlap_lmax`
  (1), `coarse` (True), `coarse_memory` (16 GB), `max_directions` (600), `max_iterations` (600 per solve),
  `direct_below` (0: up to this number of functions one block, i.e. a direct solution inside the iterative
  class).

Where the two fits meet (PBE/LC94/def2-SVP, spherical functions, 16 threads of a Core i9-12900K, whole
calculation and the parts of the fit):

| molecules | auxiliary functions | dense: total / setup / solves (s) | iterative: total / setup / solves (s) |
|---|---|---|---|
| 32 | 2 720 | 2.81 / 0.10 / 0.02 | 3.12 / 0.08 / 0.37 |
| 50 | 4 250 | 4.96 / 0.24 / 0.05 | 5.40 / 0.15 / 0.59 |
| 70 | 5 950 | 7.94 / 0.54 / 0.10 | 8.41 / 0.20 / 0.87 |
| 100 | 8 500 | 13.17 / 1.23 / 0.21 | 13.23 / 0.30 / 1.26 |
| 139 | 11 815 | 21.27 / 2.75 / 0.36 | 20.36 / 0.41 / 1.91 |
| 200 | 17 000 | 36.63 / 6.81 / 0.73 | 33.20 / 0.60 / 3.17 |

The energies of the two columns agree in all digits printed (1e-9 Hartree). On a GPU the iterative fit is
ahead earlier (RTX 5070 with 4 host threads: 5.2 s for both at 70 molecules, 8.7 s against 9.3 s at 100,
14.1 s against 16.0 s at 139), since the factorization of the dense metric is not what a GeForce card is
fast at; `fit_direct_max` is a compromise between the two.

The iterative fit is made for compact fitting sets in spherical functions. Two things take a fit out of its
range, and `fit_solver = 'auto'` then uses the dense fit as long as the dense metric fits into the memory
(`'iterative'` prints a warning in the first case and stops with `FitNotConverged` when the solver gives up):

* **An ill-conditioned metric.** The stored pairs of directions and images, and the local inverses of the
  preconditioner, agree with the operator to about the condition number times the machine precision. The
  condition number of the metric of one water molecule is the indicator (it is computed with the coarse space):

  | fitting set | spherical | Cartesian |
  |---|---|---|
  | def2-universal-jfit | 1.1e5 | 3.4e7 |
  | def2-universal-jkfit | 2.5e7 | 4.6e11 |
  | cc-pVTZ-RIFIT | 5.7e5 | 8.5e10 |
  | aug-cc-pVTZ-RIFIT | 7.5e6 | 1.9e12 |

  Up to 1e8 the fit behaves as described (first solve of 20 molecules: 19 iterations with def2-universal-jfit,
  29 with cc-pVTZ-RIFIT, 134 with def2-universal-jkfit, all spherical; 28 with Cartesian def2-universal-jfit).
  Beyond 1e10 (`ILL_CONDITIONED`) it is erratic: Cartesian cc-pVTZ-RIFIT still converges (38 iterations),
  Cartesian def2-universal-jkfit stops with `FitNotConverged` in the second cycle, and whether it does
  depends on rounding (without the coarse space it converges on 16 threads and stops on 8). `'auto'` takes
  the dense fit from the start for such sets.
* **Diffuse auxiliary functions.** With aug-cc-pVTZ-RIFIT the metric is long-ranged: the stored near field
  holds half of the matrix of 20 water molecules, the default preconditioner needs more than 500 iterations
  for the first solve and later solves stop with `FitNotConverged`; domains of all functions within 12 bohr
  bring the first solve to 76 iterations, with domains that are most of the system. `'auto'` continues with
  the dense fit when the solver gives up.

The dense fit remains usable for large systems as far as its memory allows: from 32 768 auxiliary functions
on it is factored by `cholesky_helpers.cho_factor_rows_blocked` (9.1).

### 9.5 The other steps

* **Three-center passes.** The DF_algo=12 plan of the pairs within subsystems takes the density and returns
  the Coulomb matrices as the blocks of the subsystems (`build_plan(..., blocks=True)`: one flat array, the
  block of a shell group addressed through its offset), on the CPU and on the GPU; the Schwarz factors, the
  starting density (`atomic_guess_blocks`), the orthogonalization (per block) and the nuclear attraction on
  the GPU (`nuc_blocks_cupy`) are evaluated block by block as well. No array of the size of the square of the
  basis is left in the monomolecular expansion with density fitting.
* **Grid.** Becke's partitioning lets every atom act on every grid point (a cell function is a product of
  factors with all other atoms, and the factor of a distant atom differs from 1 only by about the eighth power
  of a distance ratio, but not by nothing): the grid costs the square of the number of atoms, a quarter of the
  time of the calculation of 1000 molecules on 32 threads. `grids_options = {'partition_radius': 18.0}` partitions a point
  among the atoms within that radius of it (`Grids.becke_partition_weights_local`; points further than the
  radius from their own atom get no weight), which is a partition of unity as well, at a cost per point that
  does not depend on the size of the system. The energy of 139 molecules changes by 3.6e-9 Hartree per
  molecule at 15 bohr, 3.0e-9 at 18 and 4e-10 at 22. On 16 threads the level-3 grid of 1000 molecules takes
  58.8 s instead of 158.6 s (37.4 s with 15 bohr); the two meet at about 300 molecules (`xc_grids.md`). It is
  not the default: the weights are not Becke's.

### 9.6 Validation

`tests/test_sdft_sparse_fit.py` (the operator against the dense matrix, the solver and its coarse space
against direct solutions, the blocked plan against the plan of the whole basis, complete calculations with
both fits on the CPU and the GPU), with additions to `test_embedding_kernels.py` (blocked Cholesky),
`test_grids.py` and `test_grids_cupy.py` (local partitioning).

Total energies (Hartree; PBE/LC94/def2-SVP, def2-universal-jfit, level-3 grid):

| system | functions | commit a37ed97 | dense fit | iterative fit |
|---|---|---|---|---|
| 32 molecules | Cartesian | -2441.0056941238 | | -2441.0056941238 |
| 32 molecules | spherical | -2440.9521194481 | -2440.9521194469 | -2440.9521194469 |
| 139 molecules | Cartesian | -10603.4289363009 | | -10603.4289363008 |
| 139 molecules | spherical | -10603.1934182336 | -10603.1934182285 | -10603.1934182285 |
| 139 molecules, GPU | spherical | -10603.1934182337 | | -10603.1934182286 |
| 500 molecules | spherical | -38142.0606586110 | | -38142.0606585920 |

In Cartesian functions the new code reproduces the old energies; in spherical functions the difference is
the removed shift of the projected metric (3.7e-11 Hartree per molecule: 5.1e-9 for 139 molecules, 1.9e-8 for
500), which the dense fit of the new code shows as well.

Edge cases (`D:/pyfock_sdft_large_scale/edge_cases`, each with the dense fit as the reference): ions in water
(Na+ and Cl-, also with a net charge of the system), iodide with its ECP, decane (one subsystem of 32 atoms)
in 67 water molecules, a chain of 80 molecules, molecules 15 and 60 Angstrom apart, a single molecule and a
dimer, a cluster compressed to O-O distances of 1.8 Angstrom, def2-TZVP, def2-universal-jkfit and
cc-pVTZ-RIFIT, PBE0 and B3LYP, the Harris step, and three of them on the GPU. With default settings the
energies of the two fits agree to 6e-11 Hartree or better in every case (139 molecules: 5.6e-11; all smaller
systems: below 2e-11), in the same number of SCF cycles. The fits that are out of the range of the
iterative solver are those of section 9.4.

### 9.7 Timings and memory

One node of the CPU cluster draco (2 x Xeon Platinum 8360Y, 32 threads, 251 GB), spherical functions, a
32-molecule warm-up calculation in the same process; wall time of `scf()` and peak memory
(`D:/pyfock_sdft_large_scale/runs`).

| molecules | a37ed97 | dense fit | iterative fit | iterative fit, `partition_radius = 18` |
|---|---|---|---|---|
| 139 | 10.4 s, 5.5 GB | 10.3 s, 5.0 GB | 9.0 s, 4.3 GB |  |
| 500 | 72.8 s, 25.9 GB | 70.9 s, 22.8 GB | 50.3 s, 9.5 GB |  |
| 800 | fails (`potrf`, 9.1) | 174.5 s, 49.9 GB | 109.2 s, 15.1 GB |  |
| 1000 | fails (`potrf`, 9.1) | 330.2 s, 73.8 GB | 164.6 s, 19.3 GB | 123.3 s, 19.4 GB |
| 1500 |  |  | 332.0 s, 30.3 GB |  |
| 2000 |  |  | 586.6 s, 43.4 GB | 353.1 s, 43.4 GB |
| 2500 |  |  | 889.1 s, 53.7 GB |  |
| 3000 |  |  | 1222.1 s, 70.6 GB | 662.8 s, 68.4 GB |

The dense and the iterative fit give the same energies (800 molecules: -61027.79915761 and -61027.79915761 Hartree;
1000: -76284.86595037 and -76284.86595036), in the same number of cycles; the dense fit of 800 and 1000 molecules
is factored by the blocked Cholesky of 9.1. The local grid changes the energy of 3000 molecules by 7.4e-10 Hartree
per molecule. Steps of the 3000-molecule calculation with Becke's grid (1222 s): grid 640 s, one-electron
integrals 95 s, Coulomb setup 28 s, Coulomb cycles 322 s (gamma 107, fit 107, J 107),
exchange-correlation and kinetic terms 121 s. The fit takes 208 iterations in the 12 cycles (31, 26, 25, 21, 20, 18, 16, 14, 12, 10, 9, 6).

A workstation (Core i9-12900K, 16 threads, 13 GB of free memory) runs 800 molecules in 304.4 s with 8.8 GB and
1000 molecules in 443.5 s with 11.5 GB (`partition_radius = 18`, the stored three-center integrals limited with
`max_memory_ints3c2e`), with the energy of the cluster run of 1000 molecules with the same grid
(-76284.86595101 Hartree).

One A100 80 GB of draco (`gpu-test`, 4 host cores), the same settings; wall time, peak memory of the host / of
CuPy's pool on the device, and the difference of the energy from the CPU run with the iterative fit (Hartree):

| molecules | a37ed97 | dense fit | iterative fit | iterative fit, `partition_radius = 18` | energy against the CPU |
|---|---|---|---|---|---|
| 139 | 6.3 s, 4.8 / 9.9 GB | 5.6 s, 4.0 / 9.8 GB | 7.3 s, 5.4 / 11.1 GB |  | 1.6e-11 |
| 500 | 47.8 s, 13.3 / 45.2 GB | 43.9 s, 8.2 / 43.8 GB | 45.3 s, 8.8 / 30.0 GB |  | 5.9e-10 |
| 800 | fails (`potrf`) | fails (`potrf`) | 98.7 s, 11.3 / 42.6 GB |  | 2.6e-10 |
| 1000 | fails (`potrf`) |  | 155.4 s, 14.9 / 37.7 GB | 126.7 s, 14.6 / 37.7 GB | 7.1e-10 |
| 1500 |  |  | 309.9 s, 19.9 / 61.7 GB |  | 1.3e-09 |
| 2000 |  |  | 542.8 s, 27.7 / 71.3 GB | 367.7 s, 27.1 / 67.3 GB | 2.3e-09 |
| 2500 |  |  | 817.8 s, 31.9 / 65.8 GB |  | 2.5e-09 |
| 3000 |  |  | 1169.1 s, 38.3 / 53.9 GB | 704.4 s, 38.1 / 53.8 GB | 5.2e-09 |

All sizes give the energy of the CPU node within 5e-09 Hartree in the same number of cycles (3000 molecules:
-228856.32853976 against -228856.32853977 Hartree). With four host cores the card is as fast as the 32-thread node. Steps of the
3000-molecule calculation with Becke's grid (1169 s): grid 571 s (108 s with `partition_radius = 18`), grid
partition and pruning 64 s, one-electron integrals 44 s, Coulomb setup 57 s, Coulomb cycles 371 s (gamma
155, fit 60, J 156), exchange-correlation and kinetic terms 62 s. The dense fit on the device stops at 800
molecules in a37ed97 and in the new code (cuSOLVER `potrf` reports a pivot near 4400 of 54 400; the metric then has
more than 2^31 elements, the blocked factorization of 9.1 is used on the host only): beyond about 46 000 auxiliary
functions the device needs the iterative fit, which `fit_solver = 'auto'` selects from 10 000 on. The first
attempt at 3000 molecules ran out of device memory in the exchange-correlation pass of the first cycle (a
4.6 GB array of basis-function values with 77 GB in use, the chunks of the grid having been sized from the
memory that was free before); `eval_subsystems_cupy` now repeats the pass with halved chunks when that happens,
and the two 3000-molecule results are from the repeated runs with that change (the other A100 runs are from
the code before it).

The solver alone, with the right-hand sides of an SCF (the fitting coefficients of the ten cycles of 139
molecules assigned to the molecules of the larger spheres; spherical functions, 16 threads of a Core
i9-12900K):

| molecules | auxiliary functions | iterations: first solve / ten solves | time of the ten solves | memory |
|---|---|---|---|---|
| 139 | 9 869 | 26 / 150 | 1.7 s | 0.8 GB |
| 500 | 35 500 | 29 / 177 | 11.0 s | 1.5 GB |
| 1000 | 71 000 | 30 / 188 | 39.3 s | 2.8 GB |
| 2000 | 142 000 | 31 / 200 | 135.8 s | 6.3 GB |

The number of iterations is independent of the size; the time per iteration is not: 68 % of the time of the
2000-molecule solves is the multipole far field, a pass over all pairs of atoms (36 million pairs, 0.44 s per
application of the metric). The same holds for the far field of the three-center passes (branches of orbital
pairs against all atoms, twice per cycle), for the nuclear attraction of the subsystem blocks (all nuclei),
and for Becke's partitioning unless `partition_radius` is set. These are the steps that a hierarchical
multipole scheme would make linear.

### 9.8 Related work

Iterative solutions of the density-fitting equations are not new. L. Grajciar, *Low-memory iterative density
fitting*, J. Comput. Chem. 36, 1521 (2015), implemented in the `riper` module of TURBOMOLE, solves them with
preconditioned conjugate gradients, the products with the metric by a continuous fast multipole method and
preconditioners from blocks of the metric; V. D. Dominguez-Soria, G. Geudtner, J. L. Morales, P. Calaminici
and A. M. Koster, *Robust and efficient density fitting*, J. Chem. Phys. 131, 124102 (2009), use a
conjugate-gradient variant with quasi-Newton preconditioners; an incomplete LU factorization as
preconditioner is studied in Lecture Notes in Computer Science 4705 (ICCSA 2007),
doi:10.1007/978-3-540-74472-6_21. What is specific here follows from the subsystem structure: the blocks of
the preconditioner are the subsystems with a small overlap, the coarse space is their charges, the multipoles
are atom-centred and exact (no hierarchy of boxes, at the price of a cost that grows with the square of the
number of atoms), and the search directions are kept across the SCF cycles.
