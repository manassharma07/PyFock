---
title: Developer documentation
short: Overview
summary: How the methods of PyFock are implemented, how accurate and how fast they are, and how to change them. Written for developers and for AI coding assistants.
keywords: developers contributing roadmap internals ai assistants llm benchmarks
---

The [user guide](../guide/first-calculation.md) says how to run a calculation. The notes here say what happens inside: the method with its references, the design decisions, the validation against independent programs, the timings with the machine they were measured on, and the known limits.

## Start here

1. [Architecture](architecture.md): the path of a calculation through the code, and which module does what.
2. [Rules for contributions](../../AGENTS.md): dependencies, platforms, performance, documentation, wording, commits.
3. [Tests](../../tests/README.md): every case is one ordinary calculation. [All cases](../../tests/TESTS.md) with links.
4. [This documentation](../README.md): how it is built, and where to add a page.

## The notes

| Note | Subject |
|---|---|
| [Density fitting with multipoles](df_algo12_multipoles.md) | the default Coulomb algorithm, `DF_algo = 12`: near field, far field, accuracy, timings |
| [Shell-blocked density fitting](df_algo11_benchmarks.md) and [on the GPU](df_algo11_gpu.md) | `DF_algo = 11`: storage in blocks, memory budget, load balancing |
| [Exact exchange with density fitting](ri_k_exchange.md) | Hartree-Fock and hybrid functionals, CPU and GPU, gradients |
| [Four-center integrals](four_center_integrals.md) | Coulomb and exchange without density fitting: batched McMurchie-Davidson kernels |
| [Range-separated hybrids and nonlocal correlation](range_separated_hybrids_and_vv10.md) | the ωB97 family, CAM-B3LYP, VV10, rVV10 |
| [Integration grids](xc_grids.md) | radial and angular grids, pruning, partitioning with screening |
| [Exchange-correlation term](xc_algo3.md) | `XC_algo = 3` on the CPU and `4` on the GPU, analytic derivatives of the meta-GGAs |
| [Skala](skala.md) | the neural functional: evaluation, dispersion, validation, cost |
| [Analytical gradients](gradients.md) | what is differentiated, the grid response, GPU timings |
| [SANO starting density](sano_guess.md) | atomic natural orbitals projected onto the basis set |
| [Starting densities along a path](geometry_guess.md) | projection, transfer and extrapolation during geometry optimizations |
| [Spin polarization](spin_polarized.md) | the unrestricted SCF, finding the number of unpaired electrons |
| [Frozen-density embedding and subsystem DFT](fde_sdft.md) | method, implementation, the Harris step, thousands of atoms, GPU |
| [Cube files](cube_files.md) | densities and orbitals on regular grids |
| [Charges and localized orbitals](charges_and_localization.md) | Mulliken, Löwdin and Bader charges; Boys, Pipek-Mezey and Edmiston-Ruedenberg orbitals |
| [ECP integrals](ecp_integrals.tex) | derivation of the integrals over effective core potentials (LaTeX) |

The [source reference](../../developers/source/index.html) lists all modules with their internal functions. It is generated from the docstrings.

## How to read a benchmark

Every table names the machine, the number of cores, the basis set and the convergence threshold. The first call of a kernel, which compiles it, is left out. The scripts are in [`benchmarks_tests/`](../../benchmarks_tests), so a number that looks wrong can be measured again.

## For AI coding assistants

- [`AGENTS.md`](../../AGENTS.md) in the root of the repository has the rules. Read it before changing anything.
- The pages of the user guide and of this section exist as Markdown next to the HTML: replace `.html` by `.md` in the address. `llms.txt` in the root of the site lists them.
- The names and defaults in the [API reference](../../api/index.html) come from the source, so they are right for the version of this site. Prefer them to what you remember.

## Roadmap

- [x] Density fitting with Schwarz screening, with multipoles for the far field
- [x] GPU kernels for the integrals, the exchange-correlation term, the grid and the gradients
- [x] Analytical gradients, with and without density fitting, with effective core potentials
- [x] ASE calculator
- [x] Hybrid and range-separated functionals, VV10 and rVV10
- [x] Skala
- [x] Frozen-density embedding and subsystem DFT
- [x] Spin-polarized calculations on the CPU and on the GPU
- [ ] Spin-polarized calculations for subsystem DFT and for embedding
- [ ] Several GPUs in one calculation
- [ ] Excited states and electron dynamics (RT-TDDFT)
- [ ] Periodic boundary conditions

The code is on [GitHub](https://github.com/manassharma07/PyFock), and ideas and problems are collected in its [issues](https://github.com/manassharma07/PyFock/issues). The [GUI](https://pyfock.streamlit.app) has a [repository of its own](https://github.com/manassharma07/PyFock-GUI).
