# Changelog

The changes in every version of PyFock on [PyPI](https://pypi.org/project/pyfock/), newest first.

## 0.3.1 (2026-12-30)

**Added**
- Charges of the atoms: Mulliken, Löwdin and Bader (`pyfock.Charges`), with spin populations for open shells.
- Localized orbitals: Boys, Pipek-Mezey and Edmiston-Ruedenberg (`pyfock.Localization`).

## 0.3.0 (2026-12-29)

**Added**
- Spin-polarized (unrestricted) DFT and Hartree-Fock on the GPU, with gradients, ASE, all native functionals and Skala.
- New documentation: a searchable user guide, an API reference made from the docstrings, and separate developer notes.
  The README is now short.
- New logo.

**Fixed**
- With one basis set per element, all atoms could get the basis set and ECP of the first element.
- `exportCoords` and `exportXYZs` of `Mol`.
- The GPU RI-K build now counts the unused memory of CuPy's pool as free.

## 0.2.9 (2026-12-29)

**Added**
- Spin-polarized (unrestricted) DFT and Hartree-Fock on the CPU, with gradients, ASE, all native functionals and Skala.
  Includes broken-symmetry singlets, level shift, damping, spin populations and cube files of the spin density.

**Fixed**
- Range-separated LibXC functionals are recognized with pylibxc 7.2 and later.

## 0.2.8 (2026-12-27)

**Added**
- Range-separated hybrids (CAM-B3LYP, LC-BLYP, the wB97 family) and the VV10 and rVV10 nonlocal correlation (wB97X-V,
  wB97M-V, B97M-V, ...), on the CPU and the GPU, for energies and gradients. Also SCAN0, r2SCAN0 and TPSSh.
- Cube files of the density and orbitals on the GPU.
- Many more tests, and the examples reorganized into a course (`ex01` to `ex44`) with GPU versions in `examples/gpu`.

**Changed**
- The native meta-GGAs (TPSS, M06-L, r2SCAN, TASK) use analytic derivatives, which corrects their gradients. Total
  energies change by at most about 1e-8 Ha in the tests.
- The benchmark data of the paper moved from the repository to Zenodo.

**Faster**
- Calculations without density fitting.
- The Harris step of subsystem DFT, which also needs much less memory.
- Cube files on the CPU.

**Fixed**
- **The sign of the molecular charge.** In all earlier versions a positive charge added electrons instead of removing
  them, so calculations of charged molecules had the wrong number of electrons.
- RPBE and PBEsol exchange on the GPU, which stopped with an error.
- The Harris step screened the Coulomb term but not the nuclear attraction. The error grew with the system, to 0.6 mHa
  for 100 molecules, so Harris energies change by this amount.
- DIIS no longer fails when its error vectors are linearly dependent (e.g. H2 in a minimal basis).
- `use_gpu=True` runs on the CPU when CuPy is installed but no GPU is usable.

## 0.2.7 (2026-12-02)

**Added**
- Frozen-density embedding (`FDE`) and subsystem DFT (`sDFT`), on the CPU and the GPU, with 29 kinetic-energy
  functionals.
- Harris step for `sDFT` and `FDE` (`harris_step`): the Kohn-Sham energy of the whole system, evaluated once on the sum
  of the subsystem densities.
- Iterative density fitting in `sDFT` for large systems.

**Changed**
- `XC_algo=4` is the new default for the exchange-correlation term on the GPU.

**Faster**
- Density fitting and the exchange-correlation term on the GPU: 139 water molecules on an A100 in 17.6 s instead of
  44.0 s.
- Scaling over many CPU cores.

## 0.2.6 (2026-11-06)

**Faster**
- Grid generation on the CPU, with screened Becke partitioning: 7 s instead of 399 s for 139 water molecules on 4 cores,
  with unchanged weights.

**Fixed**
- A crash in Hartree-Fock calculations, introduced in 0.2.5.

## 0.2.5 (2026-11-05)

**Added**
- RI-K exchange on the GPU for Hartree-Fock and hybrid functionals.
- Analytical gradients of Hartree-Fock and hybrid functionals, on the CPU and the GPU.

**Changed**
- `XC_algo=3` is the new default for the exchange-correlation term on the CPU, 10 to 19 times faster than `XC_algo=2`.

**Faster**
- RI-K on the CPU, by up to 2.2 times.
- Hartree-Fock and hybrid DFT without density fitting, with both the Rys and the Obara-Saika integrals.

## 0.2.4 (2026-10-03)

**Changed**
- DFT forces use `DF_algo=12` (density fitting with multipoles).

## 0.2.3 (2026-10-02)

**Added**
- Extrapolated starting densities for geometry optimizations (`density_guess` of the ASE calculator).
- Ghost atoms in the grid generation.
- `skala_max_points_per_chunk` for `DFT` and `DFT_Grad`, to limit the memory of Skala.

**Fixed**
- Forces with Skala did not include the dispersion correction.
- Geometry optimizations on the GPU.

## 0.2.2 (2026-09-19)

**Added**
- Analytical gradients on the GPU, also with Skala.
- Skala within GPU calculations.

**Fixed**
- GPU kernels could start before their input was uploaded.

## 0.2.1 (2026-09-15)

**Added**
- `DF_algo=12` on the GPU.

**Changed**
- `DF_algo=12` is the new default, on the CPU and the GPU.

## 0.2.0 (2026-09-15)

**Added**
- `DF_algo=12`: density fitting with a multipole treatment (CFMM) of the far field in the Coulomb term.
- Skala can be evaluated on the GPU, with a simpler input.

## 0.1.9 (2026-09-14)

**Added**
- The Skala neural functional, with forces.
- DFT-D3 dispersion corrections in `DFT` itself, without ASE.
- Grid response in the gradients.
- Grid generation and pruning on the GPU.

**Changed**
- New default initial guess, SANO (superposition of atomic natural-orbital densities), instead of the core guess: 41 %
  fewer SCF iterations over a set of 22 calculations.
- New default grids: native Treutler-Ahlrichs radial and Lebedev angular grids with levels 0 to 9. The numgrid grids
  remain available. Energies change slightly.
- `dynamic_precision` is on by default on the GPU, except for meta-GGAs.

## 0.1.8 (2026-09-13)

**Added**
- Global hybrid functionals with RI exact exchange: native B3LYP, B3LYP5 and PBE0, and the hybrids of LibXC.
- RI-HF exchange with `DF_algo=11`.
- The ASE calculator starts each geometry from the converged density of the previous one.

**Changed**
- `DF_algo=11` is the new default on the CPU and the GPU: a shell-blocked build with a memory limit
  (`max_memory_ints3c2e`). The three-center integrals are 4 to 8 times faster on the CPU and 12 to 24 times faster on
  the GPU.

**Faster**
- Screening of the basis functions before the SCF.

**Fixed**
- GGA energies on the GPU were wrong by about 1e-4 Ha when grid points lay on an axis plane through an atom.
- Schwarz screening with spherical basis functions.

## 0.1.7 (2026-08-23)

**Fixed**
- Import on Python 3.13, which removed `re.T`.

## 0.1.6 (2026-08-22)

No changes in the code. The test suite of complete calculations was added to the repository.

## 0.1.5 (2026-08-01)

**Added**
- Analytical DFT gradients and forces for LDA, GGA and meta-GGA functionals, including the ECP term. The ASE calculator
  uses them.
- GPU kernels for the derivatives of the one-electron integrals.
- The qavg-vSZP basis sets and ECPs.

**Changed**
- ASE is an optional dependency.

**Fixed**
- `dynamic_precision`, which an earlier change had broken.

## 0.1.4 (2026-05-25)

**Added**
- Effective core potentials (ECPs).
- Native meta-GGA functionals: TPSS, M06-L, r2SCAN and TASK.
- RI-HF with `DF_algo` 1, 2 and 3.
- Ghost atoms, for counterpoise corrections of the basis set superposition error.
- Dispersion corrections in the ASE calculator.
- Spherical basis functions (SAO) on the GPU and with `DF_algo` 2 and 3.
- New implementations of the gradients of the overlap, kinetic and nuclear potential matrices.
- A tutorial notebook and examples of VQE calculations.

**Faster**
- Three-center integrals.

**Fixed**
- The BP86 and PW91 functionals.
- The gradients of the basis functions on the grid.
- Unnecessary exchange integrals in DFT without density fitting.

## 0.1.3 (2026-04-21)

**Added**
- Hartree-Fock, without density fitting.
- Meta-GGA functionals from LibXC.
- More native functionals: PW91, P86, PBEsol, RPBE and PZ.
- Obara-Saika algorithm for the four-center and three-center integrals.
- DFT forces from numerical derivatives.
- An ASE calculator, with a nudged elastic band example (ethane rotation).
- Examples of TDHF in the Tamm-Dancoff approximation.
- A first test suite.

**Changed**
- LibXC is no longer needed, and `numba-scipy` is no longer a dependency.
- With spherical basis functions (SAO), the diagonalization is done in the SAO basis.

**Faster**
- Transformations between Cartesian and spherical basis functions.

**Fixed**
- Gradients of the nuclear potential matrix.
- Several problems of the GPU version, among them running it without LibXC.

## 0.1.2 (2026-02-06)

**Fixed**
- Density fitting with spherical basis functions (SAO), including a tighter Schwarz threshold.

## 0.1.1 (2026-02-02)

**Fixed**
- DFT without density fitting: wrong screening in the Coulomb matrix and an index overflow.

## 0.1.0 (2026-02-01)

**Added**
- DFT without density fitting in three ways: direct, with sparse storage and with full storage of the four-center
  integrals.
- The LibXC citation is printed in the output.

**Changed**
- `ray` is no longer a dependency, and `psutil` is a new one.

## 0.0.9 (2026-01-13)

**Changed**
- Improved printed output and documentation.

## 0.0.8 (2026-01-10)

**Faster**
- Three-center integrals of the Coulomb term.

**Fixed**
- `rys_4c2e_symm`, by going back to its earlier implementation.

## 0.0.7 (2026-01-04)

**Faster**
- Coulomb integrals, by almost 2 times.

## 0.0.6 (2025-12-02)

Only the project links on PyPI and the README changed.

## 0.0.5 (2025-11-30)

Only the README and the documentation changed.

## 0.0.4 (2025-11-29)

**Added**
- `DFT` keeps whether the SCF converged, the number of iterations and the energy of each iteration.

**Faster**
- GPU calculations.

## 0.0.3 (2025-09-06)

**Fixed**
- Installation with pip: `requirements.txt` was missing in the package. Versions 0.0.2 and 0.0.3 only correct the
  packaging of 0.0.1.

## 0.0.2 (2025-09-06)

See 0.0.3.

## 0.0.1 (2025-09-06)

First version on PyPI: DFT with density fitting for LDA and GGA functionals on CPUs and GPUs, and molecular integrals
over Gaussian basis functions.
