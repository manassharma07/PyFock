---
title: What works with what
summary: Which features can be combined.
runs: CPU, GPU
keywords: feature matrix support limitations supported combinations not implemented gpu open shell gradient hybrid ecp overview capabilities
---

## Energies

| | Closed shell | Open shell | GPU | Forces |
|---|:---:|:---:|:---:|:---:|
| LDA, GGA, meta-GGA | yes | yes | yes | yes |
| Global hybrids, Hartree-Fock | yes | yes | yes | yes |
| Range-separated hybrids | yes | yes | yes | yes |
| Nonlocal correlation VV10, rVV10 | yes | yes | yes | yes |
| Skala | yes | yes | yes | yes |
| D3 dispersion | yes | yes | yes | yes |
| Without density fitting | yes | yes | yes | yes |
| Effective core potentials | yes | yes | yes | yes, on the CPU |
| Functionals of LibXC | yes | yes | yes, evaluated on the CPU | yes, except with the Laplacian |
| [MP2](mp2-and-coupled-cluster.md) | yes | yes | no | no |
| [CCSD, CCSD(T)](mp2-and-coupled-cluster.md) | yes | no | no | no |

The GPU column holds for closed and for open shells.

## Clusters and embedding

| | Subsystem DFT | Frozen-density embedding |
|---|:---:|:---:|
| LDA, GGA, meta-GGA | yes | yes |
| Global hybrids | yes | yes |
| Hartree-Fock, range-separated hybrids, VV10, Skala | no | no |
| Open-shell subsystems | no | no |
| Effective core potentials | yes, monomolecular expansion | yes, monomolecular expansion |
| GPU | yes, exact exchange on the CPU | yes, exact exchange on the CPU |
| Forces | no | no |
| Harris step | yes | yes, with one functional |

## Analysis

| | Closed shell | Open shell | GPU | Effective core potentials |
|---|:---:|:---:|:---:|:---:|
| Mulliken, Löwdin and Bader [charges](charges-and-dipoles.md#atomic-charges) | yes | yes, with spin populations | runs on the CPU | yes |
| [Localized orbitals](localized-orbitals.md) | yes | yes, one spin at a time | runs on the CPU | yes |
| [Cube files](cube-files.md) | yes | yes | yes | yes |

## Structures

Everything with forces works with the [ASE calculator](geometry-optimization.md), and therefore with optimizations, reaction paths, vibrations and molecular dynamics. If a combination has no analytical forces, the calculator uses finite differences and says so.

## What happens without a GPU

`use_gpu=True` in `DFT`, `DFT_Grad`, `Grids`, the cube functions and the calculator continues on the CPU with a message. `sDFT`, `FDE` and the `_cupy` functions stop with an error.

## Not available

- periodic boundary conditions (see [Periodic chains as rings](periodic-chains.md))
- excited states, except as a [short script](excited-states.md)
- restricted open-shell methods (ROKS, ROHF)
- analytical second derivatives; [frequencies](vibrations.md) use finite differences
- spin-orbit coupling
- coupled cluster for open shells, and forces of MP2 and coupled cluster
- MP2 and coupled cluster inside an embedding potential; PyFock provides the [potential](wavefunction-in-dft.md) for another program
- implicit solvent models
