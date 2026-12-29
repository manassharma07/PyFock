# Spin-polarized calculations

PyFock calculates radicals, triplets and other open shells with unrestricted Kohn-Sham DFT and unrestricted
Hartree-Fock: energies, analytical gradients, geometry optimizations with ASE, Mulliken charges and spin populations,
on the CPU and on the GPU. The number of unpaired electrons is given, or the SCF finds it. Closed-shell molecules run
through the same restricted code as before.

```python
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(atoms=[['O', 0, 0, 0], ['O', 0, 0, 1.21]], multiplicity=3)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
dft = DFT(mol, basis, xc='PBE')
energy, dmat_alpha, dmat_beta = dft.scf()      # a closed-shell run returns (energy, dmat)
forces = DFT_Grad(dft).calculate()['forces']
```

Examples: `examples/ex45_DFT_spin_polarized.py`, `examples/ex46_DFT_free_spin_moment.py`,
`examples/ex47_Properties_spin_density_cube.py`, and their GPU versions in `examples/gpu/`.

Not available yet: embedding (FDE, sDFT) and RT-TDDFT of open shells. Restricted open-shell methods (ROKS, ROHF) are
not planned.

## 1. The spin state

The spin state belongs to the molecule, next to its charge: `Mol(..., multiplicity=3)` or, equivalently,
`Mol(..., unpaired_electrons=2)`. `DFT.spin_polarized` is only needed for the special cases.

| Multiplicity given | `spin_polarized` | Calculation |
|---|---|---|
| no | not set | even number of electrons: closed shell; odd: doublet, with a note in the output; a single atom: its ground state (Hund's rules) |
| yes | not set | the given state; a singlet runs as a closed shell |
| yes | `True` | the given state with separate orbitals for both spins, also for a singlet (section 1.1) |
| no | `True` | the SCF finds the number of unpaired electrons (section 3) |
| no | `False` | closed shell; an odd number of electrons is an error |

Contradictory input is a `ValueError` that names the allowed values, for example a singlet with an odd number of
electrons. The numbers of alpha and beta electrons are printed at the top of the output. An odd number that you did not
expect usually means that the charge is missing.

Default states of single atoms: neutral atoms have the multiplicity of the NIST ground state (Ce: the triplet). Ions
with up to 18 electrons take that of the neutral atom with as many electrons; heavier ions take the lowest multiplicity
and a note asks to give it, because their configuration can differ from that of the isoelectronic atom (Fe3+ is a
sextet).

### 1.1 Starting moments and broken symmetry

`DFT.atomic_moments` is a list with the unpaired electrons of every atom in the starting density, negative for beta spin.
It only shapes the start: the multiplicity stays as given. By default the unpaired electrons are distributed over the
atoms in proportion to those of the free atoms.

Its main use is a singlet with opposite spins on two atoms, such as a dissociating bond or two coupled metal atoms:

```python
mol = Mol(atoms=[['H', 0, 0, 0], ['H', 0, 0, 3.0]], multiplicity=1)
dft = DFT(mol, basis, xc='PBE')
dft.spin_polarized = True
dft.atomic_moments = [1, -1]
```

Without the moments a singlet starts, and stays, with equal alpha and beta densities.

### 1.2 Results

| Attribute | Content |
|---|---|
| `dmat_alpha`, `dmat_beta`, `dmat` | density matrices of the spins and their sum |
| `mo_energies_alpha`, `mo_coefficients_alpha`, `mo_occupations_alpha`, and the same with `_beta` | orbitals |
| `nalpha`, `nbeta` | numbers of electrons |
| `S2` | expectation value of S^2 |
| `atomic_charges`, `atomic_spin_populations` | Mulliken analysis |

The spin density and the orbitals of each spin can be written as cube files, see [cube_files.md](cube_files.md). A second
`scf()` of the same object, or `dft.dmat = (dmat_alpha, dmat_beta)`, starts from the given densities.

## 2. Method

The alpha and beta orbitals solve the Pople-Nesbet equations [1] with

    F_s = H + J[D_alpha + D_beta] + Vxc_s - a_x K[D_s]
    E_x = -1/2 a_x sum_s tr(D_s K[D_s])

The Coulomb matrix, the one-electron integrals, the grid with its pruning, D3 and the nonlocal correlation VV10 and rVV10
only depend on the total density and are those of a closed-shell calculation. The exchange matrix is built once per spin,
with (RI-K) or without density fitting. One set of DIIS coefficients [2] extrapolates both Kohn-Sham matrices.

**Functionals.** Exchange follows from the closed-shell functionals by the exact spin scaling
E_x[rho_a, rho_b] = (E_x[2 rho_a] + E_x[2 rho_b]) / 2 [3], so every exchange functional of PyFock works. Every
correlation functional of PyFock has a native spin-polarized version with analytic derivatives: PW92, VWN5, VWN-RPA and
PZ81 (LDA), PBE, PBEsol, PW91, P86 and LYP (GGA), TPSS, SCAN, r2SCAN and M06-L (meta-GGA), and the B97 family with wB97,
wB97X, wB97X-D, wB97X-D3, wB97X-V, B97M-V and wB97M-V. All functionals that PyFock has for closed shells therefore work
for open shells, the hybrids and those with VV10 and rVV10 included. Other LibXC functionals need pylibxc, which then
evaluates the functional while PyFock does the rest; without it they are an error that names the functional.

**Skala.** The neural functional takes the densities of both spins. The densities and the potential matrices come from the
same kernels as for the meta-GGAs, the derivatives of the energy with respect to the densities of each spin from the
model. Its gradient contains the response of the grid, as for closed shells.

**Spin contamination.** <S^2> of the determinant is printed next to the value S(S+1) of a pure spin state. A note
appears when it is more than 10 % higher. Common causes are a low-spin state with several open shells and Hartree-Fock.

**Convergence.** A small gap between occupied and empty orbitals, typical of transition metals, makes the SCF oscillate.
`dft.level_shift` (Hartree, for example 0.3) raises the empty orbitals [4] and `dft.damping` (for example 0.3) mixes the
new density with the previous one until the energy changes by less than 1e-3 Ha. Neither changes the converged energy, and
both also work for closed shells. Atoms with a partly filled d or p shell converge slowly in every program, because each
of several orientations of the shell is a solution: the iodine atom (PBE/def2-SVP) needs `level_shift = 0.3` and then takes 9
iterations. The energy on the integration grid depends on that orientation by about 1e-6 Ha.

## 3. Finding the number of unpaired electrons

`spin_polarized = True` without a multiplicity leaves the spin moment free:

1. The SCF starts from the superposition of free atoms with all moments parallel, or from `atomic_moments`.
2. The electrons occupy the orbitals of both spins up to one common Fermi level, with fractional occupations at a
   temperature [5] that drops from k_B T = 0.03 Ha (plus 0.22 Ha times the fraction of exact exchange) to 0.002 Ha by a factor
   of 0.6 per iteration. In this phase the densities are mixed and extrapolated with their own change as the error, because
   the usual DIIS error does not see a wrong moment when symmetry determines the orbitals.
3. When the moment changes by less than 0.05 electrons, the numbers of alpha and beta electrons are rounded and the SCF
   converges with these.
4. If an occupied orbital of one spin then lies above an empty one of the other spin, an electron changes its spin and
   the SCF continues, at most four times. The state with the lowest energy is kept.

The output shows the moment of every iteration and at the end `Spin multiplicity found (2S+1)`.

**What it finds.** The table counts the molecules for which the multiplicity found is that of the lowest energy among
fixed multiplicities (def2-SVP; for well-known closed shells and radicals, the known ground state).

| Method | Molecules | Right | Iterations |
|---|---|---|---|
| PBE | O2, S2 (also stretched), O2+, O2-, Se2, B2, C2, Si2, CN, NO, CO, N2, OH, CH2, CH3, H2O, O3, NO2, C2H4, benzene, N, O | 24 of 24 | 9-13 |
| PBE | ScO, TiO, VO, CrO, MnO, FeO, NiO, CuO, ZnO, FeH, CrH, NiCO, FeCO, and the atoms V, Cr, Mn, Fe, Co | 18 of 18 | 11-28 |
| B3LYP | ScO, TiO, VO, CrO, MnO, FeO, NiO, CuO, FeH, CrH, FeCO, NiCO, O2, CH2, H2O, NO, NO2, benzene | 17 of 18 (FeH) | 10-20 |
| HF | O2, S2, SO, CH2, CH3, H2O, OH, NO, NO2, O3, C2H4, CO, N2, CN, N, O, benzene | 16 of 17 (O3) | 13-32 |

**Limits.** The state found is stable against moving an electron between the spins, but it is not proven to be the lowest
one. Where two spin states are close, as in spin-crossover complexes, calculate each multiplicity and compare the energies.
Exact exchange stabilizes high-spin states, so hybrids and Hartree-Fock have more such local minima: for FeH, B3LYP
converges to a sextet 27 mHa above the quartet, and for FeO to a quintet 8 mHa above the lowest quintet. A start without
moments (`atomic_moments` all zero) stays without moments. Along a geometry optimization give the multiplicity, because the
energy is discontinuous where the moment found changes.

## 4. Gradients and geometry optimization

`DFT_Grad` gives the analytical gradient of every spin-polarized energy above, with and without density fitting, with
ECPs, D3, VV10 and optionally with the response of the grid (`grid_response=True`).

The exact-exchange term is the sum over the spins,

    dE_x = -a_x sum_s [sum_P,ij (D_s c^P D_s)_ij d(ij|P) - 1/2 sum_PQ <Y_P,s, Y_Q,s> d(P|Q)] ,

where c^P are the fitting coefficients of the pair densities and Y_P,s their occupied blocks. Both spins and the
Coulomb term share one pass over the three-center derivatives. The exchange-correlation term first evaluates both densities
and the functional on the grid and then contracts the basis function derivatives with one spin at a time.

The ASE calculator takes `multiplicity` or `unpaired_electrons`. Initial magnetic moments of the `Atoms` object request
a spin-polarized calculation and become its `atomic_moments`; without a multiplicity the total moment is then free.
`get_magnetic_moment()` and `get_magnetic_moments()` return the number of unpaired electrons and the Mulliken spin
populations. All starting densities of `density_guess` work for each spin: along the optimization of CH3, extrapolated
densities converge in 3 iterations at the last step instead of 5.

## 5. Accuracy

Differences from PySCF 2.9 UKS and UHF with the same grid (level 3) and fitting basis, def2-SVP, in the tests of
`tests/short`; the reference scripts are in `tests/pyscf_references`.

| Molecule | Method | Energy difference (Ha) |
|---|---|---|
| O2, triplet | LDA (PW92), Cartesian AOs | 9e-9 |
| O2, triplet | PBE | 9e-9 |
| CH2, triplet | PBE, free moment | 6e-10 |
| CH3 | BP86 | 1e-9 |
| CH3 | PBE0 | 7e-10 |
| CH3 | CAM-B3LYP | 1e-9 |
| N, quartet | PBE | 4e-11 |
| O, triplet | BLYP, Cartesian AOs | 5e-7 |
| OH | B3LYP | 3e-7 |
| NO | PW91 | 4e-9 |
| NO | PBE, no density fitting, Cartesian AOs | 2e-8 |
| H2 at 3 Angstrom, broken symmetry | PBE | 3e-12 |
| H2O+ | HF, Cartesian AOs | 2e-10 |
| H2O+ | HF, no density fitting, Cartesian AOs | 2e-10 |
| O2, triplet | HF, no density fitting, Cartesian AOs | 4e-9 |
| CrO, quintet | PBE, free moment | 5e-7 |
| CH3 | TPSS | 6e-10 |
| CH3 | SCAN | 6e-10 |
| CH3 | r2SCAN | 5e-10 |
| CH3 | M06-L | 8e-10 |
| CH3 | wB97X | 2e-9 |
| CH3 | B97M-V | 3e-7 |
| CH3 | wB97M-V | 3e-7 |

The nonlocal correlation of B97M-V and wB97M-V uses a level-3 grid in the reference and the default level 1 in PyFock. The
energies of O, OH, NO and CrO depend on the orientation of a partly filled degenerate shell on the grid (section 2), which
limits their agreement to about 5e-7 Ha. Other tests of the implementation:

* a singlet with `spin_polarized = True` reproduces the closed-shell energy to 1e-12 Ha in as many iterations, also for the
  meta-GGAs and the B97 family (TPSS, SCAN, r2SCAN, TASK, M06-L, wB97, wB97X, wB97X-D, wB97X-D3, wB97X-V, B97M-V, wB97M-V);
* the gradients of CH3 and O2 (PBE, PBE0, CAM-B3LYP, the seven functionals at the end of the table, HF without density
  fitting, grid response) agree with PySCF to 6e-7 Ha/Bohr, and those of twelve combinations of
  molecule and method (LDA, GGA, meta-GGA, hybrids, HF) with finite differences of the energy to 2e-6 Ha/Bohr, the error of
  the differences;
* the native functionals and their derivatives agree with the polarized functionals of LibXC 7: at 99 % of the points tested,
  which include unpolarized and almost fully polarized densities, to 5e-12 (relative), TPSS correlation to 1e-9. The largest
  deviations are 1e-10 for general polarization, 1e-8 where one spin is almost empty (M06-L, wB97M-V), and 4e-8 for TPSS;
* Skala gives the closed-shell energy and gradient of water with `spin_polarized = True` to 1e-9 Ha and 2e-9 Ha/Bohr, and its
  potential for each spin agrees with finite differences of the energy with respect to the density matrix to 5e-5 (relative).
  The gradient of triplet O2 agrees with four-point differences of the energy to 2e-6 Ha/Bohr at a step of 0.005 Angstrom
  (5e-6 at 0.01 Angstrom), as that of closed-shell N2 does (4e-7 and 2e-6).

## 6. Timings and memory

AMD Threadripper 3990X (64 cores, 247 GB), one calculation at a time on the idle machine, compiled kernels, best of two runs
in one process, defaults of PyFock (`conv_crit = 1e-7`), def2-SVP in spherical AOs. The icosyl radical C20H41 (doublet) is
icosane C20H42 without one hydrogen atom of a methyl group. Efficiency is the speedup divided by the number of threads.

**PBE**, 10 SCF iterations for the radical and 9 for icosane:

| Threads | Radical: SCF (s) | Speedup | Efficiency | Gradient (s) | Speedup | Icosane: SCF (s) | Speedup | Efficiency | Gradient (s) | Speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 45.2 | 1.0 | 100 % | 17.8 | 1.0 | 33.7 | 1.0 | 100 % | 13.5 | 1.0 |
| 2 | 24.2 | 1.9 | 93 % | 9.7 | 1.8 | 18.0 | 1.9 | 93 % | 7.5 | 1.8 |
| 4 | 14.3 | 3.2 | 79 % | 5.5 | 3.3 | 10.5 | 3.2 | 80 % | 4.1 | 3.3 |
| 8 | 8.5 | 5.3 | 66 % | 3.1 | 5.8 | 6.4 | 5.2 | 65 % | 2.4 | 5.6 |
| 16 | 5.9 | 7.6 | 48 % | 1.8 | 9.8 | 4.4 | 7.7 | 48 % | 1.4 | 9.8 |
| 32 | 5.3 | 8.5 | 27 % | 1.1 | 16.1 | 3.7 | 9.1 | 28 % | 0.8 | 16.2 |

**B3LYP**, 10 SCF iterations for the radical and 8 for icosane:

| Threads | Radical: SCF (s) | Speedup | Efficiency | Gradient (s) | Speedup | Icosane: SCF (s) | Speedup | Efficiency | Gradient (s) | Speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 98.0 | 1.0 | 100 % | 58.4 | 1.0 | 60.4 | 1.0 | 100 % | 51.0 | 1.0 |
| 2 | 50.7 | 1.9 | 97 % | 31.0 | 1.9 | 32.9 | 1.8 | 92 % | 26.2 | 1.9 |
| 4 | 29.9 | 3.3 | 82 % | 16.8 | 3.5 | 18.7 | 3.2 | 81 % | 14.3 | 3.6 |
| 8 | 18.7 | 5.3 | 66 % | 10.2 | 5.7 | 11.2 | 5.4 | 67 % | 8.3 | 6.2 |
| 16 | 13.0 | 7.5 | 47 % | 6.4 | 9.1 | 7.7 | 7.8 | 49 % | 5.0 | 10.1 |
| 32 | 10.7 | 9.1 | 29 % | 4.3 | 13.5 | 6.2 | 9.7 | 30 % | 3.2 | 15.9 |

Per SCF iteration, the radical needs 1.2 to 1.6 times as long as icosane for the exchange-correlation term and 1.8 to 2.0
times as long for RI-K. The Coulomb matrix, the integrals and the grid are those of the total density and cost the same. The
gradient takes 1.3 (PBE) and 1.1 to 1.4 (B3LYP) times as long. The peak memory of SCF and gradient is 1.1 to 1.3 GB for the
radical and 1.0 to 1.2 GB for icosane with PBE, 2.9 to 3.2 GB and 2.8 to 3.1 GB with B3LYP, for 1 to 32 threads. Both
molecules scale alike.

PySCF 2.12 on the same machine, with the same grid level, basis sets and convergence threshold (one run on 1 thread, the best
of two or three otherwise):

| Functional | Molecule | Threads | SCF, PyFock (s) | SCF, PySCF (s) | Gradient, PyFock (s) | Gradient, PySCF (s) | Peak memory, PyFock / PySCF (GB) |
|---|---|---|---|---|---|---|---|
| PBE | icosyl radical | 1 | 45.2 | 320 | 17.8 | 124 | 1.1 / 4.1 |
| PBE | icosyl radical | 4 | 14.3 | 104 | 5.5 | 46.2 | 1.2 / 4.2 |
| PBE | icosyl radical | 16 | 5.9 | 62.1 | 1.8 | 23.1 | 1.2 / 4.3 |
| PBE | icosyl radical | 32 | 5.3 | 59.7 | 1.1 | 18.9 | 1.3 / 4.4 |
| PBE | icosane | 1 | 33.7 | 203 | 13.5 | 83.3 | 1.0 / 4.1 |
| PBE | icosane | 4 | 10.5 | 64.5 | 4.1 | 28.8 | 1.0 / 4.2 |
| PBE | icosane | 16 | 4.4 | 32.3 | 1.4 | 14.3 | 1.1 / 4.3 |
| PBE | icosane | 32 | 3.7 | 29.8 | 0.8 | 11.6 | 1.2 / 4.5 |
| B3LYP | icosyl radical | 1 | 98.0 | 402 | 58.4 | 225 | 2.9 / 7.9 |
| B3LYP | icosyl radical | 4 | 29.9 | 133 | 16.8 | 81.0 | 3.0 / 7.9 |
| B3LYP | icosyl radical | 16 | 13.0 | 76.0 | 6.4 | 42.1 | 3.1 / 8.2 |
| B3LYP | icosyl radical | 32 | 10.7 | 70.4 | 4.3 | 35.2 | 3.2 / 8.6 |
| B3LYP | icosane | 1 | 60.4 | 188 | 51.0 | 140 | 2.8 / 8.0 |
| B3LYP | icosane | 4 | 18.7 | 60.2 | 14.3 | 46.5 | 2.9 / 8.1 |
| B3LYP | icosane | 16 | 7.7 | 33.5 | 5.0 | 23.1 | 3.0 / 8.4 |
| B3LYP | icosane | 32 | 6.2 | 31.6 | 3.2 | 18.9 | 3.1 / 8.8 |

The energies agree within 3e-06 Ha, for the radical as for the closed shell. PySCF needs as long with a single-threaded
OpenBLAS.

**Closed-shell calculations** are as fast as before the spin-polarized code was added, with identical energies and numbers of
iterations (best of the runs, versions in alternation, same machine):

| Molecule | Functional | Threads | SCF before (s) | SCF after (s) | Ratio |
|---|---|---|---|---|---|
| icosane | PBE | 1 | 33.16 | 33.52 | 1.01 |
| icosane | PBE | 4 | 10.25 | 10.54 | 1.03 |
| icosane | PBE | 16 | 4.41 | 4.43 | 1.00 |
| icosane | B3LYP | 1 | 59.60 | 60.03 | 1.01 |
| icosane | B3LYP | 4 | 18.62 | 18.70 | 1.00 |
| icosane | B3LYP | 16 | 7.73 | 7.76 | 1.00 |
| (H2O)32 | PBE | 1 | 97.54 | 96.98 | 0.99 |
| (H2O)32 | PBE | 4 | 31.78 | 31.35 | 0.99 |
| (H2O)32 | PBE | 16 | 13.35 | 13.30 | 1.00 |
| (H2O)32 | B3LYP | 16 | 27.49 | 27.73 | 1.01 |

The first spin-polarized calculation on a computer compiles its kernels once, which took 43 s for the SCF and 14 s for the
gradient of CH3 with PBE on an Apple M4, in addition to the kernels shared with closed shells. Do not pin the threads
(`OMP_PROC_BIND`) when a hybrid functional is used: the threads of OpenBLAS then share one core, and RI-K of icosane on 16
threads took 9.8 s instead of 2.5 s.

## 7. On the GPU

`DFT(..., use_gpu=True)` runs every calculation of the sections above on the device, and `DFT_Grad` follows it. The
densities, the orbitals, the populations and the forces come back as NumPy arrays, so the scripts, the ASE calculator
and the cube files need no other change.

### 7.1 Method

**SCF.** The loop is the one of the CPU (`SCF_spin.run_scf`) on CuPy arrays. The Coulomb matrix of the total density
comes from the GPU builders of closed shells (density fitting with `DF_algo` 10, 11 or 12, or four-center integrals).
The exchange matrix is built once per spin, by RI-K (`Integrals.df_algo11_exchange_cupy`, with the long-range rows of a
range-separated hybrid) or from the four-center integrals. The Kohn-Sham matrices, DIIS, the level shift, the projection
onto the spherical functions and the two diagonalizations stay on the device. Only the orbital energies come to the
host, where the occupations are decided: the fixed numbers of electrons, the Fermi level of the free moment (section 3)
and the electrons that change their spin.

**Exchange-correlation term.** `Integrals.eval_xc_4_spin_cupy` is algorithm 4 ([xc_algo3.md](xc_algo3.md), section 5)
for two spin densities, on the same plan, chunks of leaves and kernels:

1. The basis functions of a chunk are evaluated once for both spins.
2. Pass 1, one spin after the other: the blocks of D_s, `F = chi D_s` as batched GEMMs, the density, its gradient and
   tau at the points of the chunk.
3. The functional at these points. Exchange is the closed-shell functional of the device at twice the density of each
   spin [3]. Correlation and the B97 family are the scalar kernels of the CPU (`XC.pointwise_spin`) compiled for CUDA,
   one launch with one thread per point (`XC.pointwise_spin_cupy`). A functional that only LibXC has is evaluated on
   the host, together with the others.
4. Pass 2, one spin after the other: `Bm = f0 chi + f . grad chi` with `f = w (2 v_ss grad rho_s + v_ab grad rho_s')`,
   `M = chi^T Bm`, and its upper triangle into the potential matrix of that spin.

The work arrays are those of one closed-shell evaluation, because the spins take turns, and the AO cache
(`save_ao_values`) is shared with the closed-shell algorithm.

**Dynamic precision.** As for closed shells, the exchange-correlation term and RI-K are evaluated in single precision
until the energy changes by less than 5e-7 of its value, and in double precision from there on. The SCF converges only
on two successive double-precision energies, so it can take one or two iterations more than on the CPU. Meta-GGAs and
Skala use double precision throughout.

**Gradient.** The densities of both spins and the functional are evaluated on the whole grid, and the derivatives of
the basis functions are then contracted with one spin at a time by the closed-shell kernels
(`Integrals.eval_xc_grad_4_spin_cupy`), with the grid response if it is requested. The RI exchange gradient forms the
occupied fit blocks `Y_P,s` of each spin on the device and adds their three-center weights
`Gamma^P = sum_s F_s Y_P,s F_s^T` in one pass over the derivative integrals, which the Coulomb term shares. Without
density fitting the device contracts the four-center derivatives with the total density for the Coulomb term and with
each spin density for the exchange. The term of effective core potentials stays on the CPU, as for closed shells.

**Skala.** The two passes of algorithm 4 for two spins give the densities to the model and contract its derivatives
(`Integrals.eval_xc_skala_spin_cupy`); the model runs on the device and takes the densities through the host, as for
closed shells.

### 7.2 Accuracy

The reference of a GPU calculation is the CPU calculation. Differences for the methyl radical and triplet O2
(def2-SVP, `conv_crit = 1e-10`, an RTX 5070 against the CPU of the same machine):

| Molecule | Method | Energy (Ha) | Gradient (Ha/Bohr) |
|---|---|---|---|
| CH3 | LDA, BP86, PBE | 9e-14 | 2e-9 |
| CH3 | PBE0 | 5e-14 | 2e-9 |
| CH3 | CAM-B3LYP | 6e-14 | 3e-9 |
| CH3 | wB97X | 2e-14 | 6e-10 |
| CH3 | TPSS, SCAN, r2SCAN, M06-L | 1e-13 | 9e-14 |
| CH3 | B97M-V, wB97M-V | 9e-11 | 3e-11 |
| CH3 | HF | 1e-14 | 1e-8 |
| CH3 | TPSS, B3LYP with the grid response | 7e-14 | 2e-9 |
| O2, triplet | PBE with the grid response | 1e-14 | 1e-8 |
| O2, triplet | PBE0, CAM-B3LYP without density fitting | 5e-11 | 2e-8 |
| O2, triplet | HF without density fitting, Cartesian AOs | 3e-11 | 3e-7 |

The exchange-correlation energy and both potential matrices of one density agree with `eval_xc_3_spin` to 4e-15 Ha
and 3e-15 for the fifteen functionals LDA, PBE, BLYP, BP86, PW91, B3LYP, PBE0, TPSS, SCAN, r2SCAN, M06-L, CAM-B3LYP,
wB97X, B97M-V and wB97M-V, and the device kernels of the correlation functionals with the CPU kernels to 4e-12
(relative) at 100 000 points with random spin densities. The gradients of the meta-GGAs agree best because these run
in double precision from the first iteration; the others differ by the density at which the SCF stopped. The cases of
`tests/short` for open shells are all in `tests/gpu` as well, with the reference outputs of the CPU.

Skala (triplet O2, def2-SVP): the energy on the GPU differs by 8e-9 Ha from the CPU, the size of the single-precision
arithmetic inside the model, and the forces by 4e-9 Ha/Bohr; their sum over the atoms is 4e-13 on both devices.

### 7.3 Timings and memory

NVIDIA RTX 5070 (12 GB) against 8 threads of an Intel Core i9-12900K, the same molecules and settings as in section 6
(def2-SVP in spherical AOs, `conv_crit = 1e-7`, defaults, so with dynamic precision on the GPU), second run of each
calculation in one process, `benchmarks_tests/benchmark_spin_polarized_gpu.py`. Both devices need the same number of
iterations: 10 for the radical, and 9 (PBE) and 8 (B3LYP) for icosane.

| Functional | Molecule | SCF, CPU (s) | SCF, GPU (s) | Speedup | Gradient, CPU (s) | Gradient, GPU (s) | Speedup | Peak device memory (GB) |
|---|---|---|---|---|---|---|---|---|
| PBE | icosyl radical | 7.83 | 2.70 | 2.9 | 2.10 | 1.26 | 1.7 | 5.6 |
| PBE | icosane | 5.76 | 1.91 | 3.0 | 1.69 | 0.96 | 1.8 | 5.4 |
| B3LYP | icosyl radical | 18.36 | 6.73 | 2.7 | 7.84 | 3.00 | 2.6 | 5.3 |
| B3LYP | icosane | 10.73 | 3.67 | 2.9 | 6.19 | 2.37 | 2.6 | 5.3 |

The energies of the two devices agree within 2e-9 Ha and the gradients within 2e-8 Ha/Bohr, for the radical as for the
closed shell. The GPU gains as much for the open shell as for the closed one. On the device the radical takes 1.4 (PBE)
and 1.8 (B3LYP) times as long as icosane for the SCF and 1.3 times as long for the gradient, as on the CPU (1.4, 1.7
and 1.2 to 1.3). Per iteration with PBE, the exchange-correlation term of the radical takes 1.6 times as long as that
of icosane (0.13 s and 0.08 s) and the two diagonalizations twice as long as the one. In the gradient the
exchange-correlation term takes twice as long (0.60 s and 0.29 s), because the derivatives of the basis functions are
evaluated once per spin.

The peak of the device memory in use is that of the closed shell: it is dominated by the stored three-center integrals,
which only depend on the basis sets, and the two spins take turns in the work arrays of the exchange-correlation term.
Molecules of this size do not fill the device yet (see [the guide](../guide/gpu.md)).

## References

1. J. A. Pople, R. K. Nesbet, J. Chem. Phys. 22, 571 (1954).
2. P. Pulay, J. Comput. Chem. 3, 556 (1982).
3. G. L. Oliver, J. P. Perdew, Phys. Rev. A 20, 397 (1979).
4. V. R. Saunders, I. H. Hillier, Int. J. Quantum Chem. 7, 699 (1973).
5. N. D. Mermin, Phys. Rev. 137, A1441 (1965).
6. O. Gunnarsson, B. I. Lundqvist, Phys. Rev. B 13, 4274 (1976).
7. R. S. Mulliken, J. Chem. Phys. 23, 1833 (1955).
