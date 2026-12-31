# PyFock examples

Short scripts, each showing one feature with plain PyFock calls. They are ordered as a course: start at
`ex01` and go on as far as you need. Run them from this folder, because they read the xyz files in it:

```text
cd examples
python ex01_DFT_first_calculation.py
```

The [user guide](https://pyfock-docs.bragitoff.com) explains the features that they show.

The GPU versions are in [`gpu/`](gpu). Each one has the number of the CPU example it mirrors, so
comparing the two files shows what changes on a GPU. Run them from `examples/gpu`.

Extras that some examples need are listed in the last column. Install them with
`pip install "pyfock[ase,dispersion,skala]"`, or install `pennylane`, `pylibxc` or `pyscf` separately.

## Getting started

| Example | Shows | Needs |
|---|---|---|
| [ex01_DFT_first_calculation.py](ex01_DFT_first_calculation.py) | A DFT energy: molecule, basis set, functional, SCF | |
| [ex02_Mol_molecule_input.py](ex02_Mol_molecule_input.py) | Molecules from xyz files and atom lists, charge, ghost atoms | |
| [ex03_Basis_sets.py](ex03_Basis_sets.py) | Built-in basis sets, per element, from a string or a file | |

## Running DFT

| Example | Shows | Needs |
|---|---|---|
| [ex04_DFT_functionals.py](ex04_DFT_functionals.py) | LDA, GGA and meta-GGA functionals by name or LibXC number | |
| [ex05_DFT_hybrids_and_HF.py](ex05_DFT_hybrids_and_HF.py) | B3LYP, PBE0 and Hartree-Fock with density-fitted exchange | |
| [ex06_DFT_spherical_basis.py](ex06_DFT_spherical_basis.py) | Cartesian or spherical basis functions (`sao`) | |
| [ex07_DFT_without_density_fitting.py](ex07_DFT_without_density_fitting.py) | Four-center integrals, stored or direct SCF | |
| [ex08_DFT_initial_guess.py](ex08_DFT_initial_guess.py) | The SANO guess against the core-Hamiltonian guess | |
| [ex09_DFT_XC_grids.py](ex09_DFT_XC_grids.py) | Integration grids: schemes, levels, options | |
| [ex10_DFT_D3_dispersion.py](ex10_DFT_D3_dispersion.py) | DFT-D3 dispersion correction | `dftd3` |
| [ex11_DFT_ECP.py](ex11_DFT_ECP.py) | Effective core potentials: hydrogen iodide | |
| [ex12_DFT_performance_options.py](ex12_DFT_performance_options.py) | Settings for speed and memory: `save_ao_values`, memory budget, algorithms | |
| [ex43_DFT_range_separated_hybrids.py](ex43_DFT_range_separated_hybrids.py) | CAM-B3LYP, wB97X, wB97M-V and other range-separated hybrids: energy and gradient | |
| [ex44_DFT_nonlocal_correlation.py](ex44_DFT_nonlocal_correlation.py) | Dispersion with VV10 and rVV10: the water dimer with SCAN and SCAN-rVV10 | |
| [ex45_DFT_spin_polarized.py](ex45_DFT_spin_polarized.py) | Radicals and triplets: a given multiplicity, spin populations, forces | |
| [ex46_DFT_free_spin_moment.py](ex46_DFT_free_spin_moment.py) | The SCF finds the number of unpaired electrons: chromium oxide | |

## MP2 and coupled cluster

| Example | Shows | Needs |
|---|---|---|
| [ex50_Correlation_MP2.py](ex50_Correlation_MP2.py) | MP2 on top of Hartree-Fock: the binding energy of the water dimer | |
| [ex51_Correlation_CCSD_T.py](ex51_Correlation_CCSD_T.py) | CCSD(T) with frozen natural orbitals: the hydrogenation energy of ethylene | |

## Properties

| Example | Shows | Needs |
|---|---|---|
| [ex13_Properties_dipole_moment.py](ex13_Properties_dipole_moment.py) | Dipole moment from the converged density | |
| [ex14_Properties_cube_files.py](ex14_Properties_cube_files.py) | Cube files of the density, HOMO and LUMO | |
| [ex15_Properties_density_on_grid.py](ex15_Properties_density_on_grid.py) | Basis functions, their gradients and the density on the grid | |
| [ex47_Properties_spin_density_cube.py](ex47_Properties_spin_density_cube.py) | Cube files of the spin density and the singly occupied orbital of a radical | |
| [ex48_Properties_atomic_charges.py](ex48_Properties_atomic_charges.py) | Mulliken, Löwdin and Bader charges | |
| [ex49_Properties_localized_orbitals.py](ex49_Properties_localized_orbitals.py) | Localized orbitals (Boys, Pipek-Mezey, Edmiston-Ruedenberg): the bonds of ethylene | |

## Forces and geometries

| Example | Shows | Needs |
|---|---|---|
| [ex16_Gradients_analytical.py](ex16_Gradients_analytical.py) | Analytical forces, checked against finite differences | |
| [ex17_ASE_geometry_optimization.py](ex17_ASE_geometry_optimization.py) | Geometry optimization with the ASE calculator | `ase` |
| [ex18_ASE_density_extrapolation.py](ex18_ASE_density_extrapolation.py) | Extrapolated starting densities along an optimization | `ase` |
| [ex19_ASE_NEB_ethane_rotation.py](ex19_ASE_NEB_ethane_rotation.py) | Rotation barrier of ethane with CI-NEB (takes a while) | `ase` |

## Skala, the neural functional

| Example | Shows | Needs |
|---|---|---|
| [ex20_Skala_neural_functional.py](ex20_Skala_neural_functional.py) | Energy and forces with Skala | `pyfock[skala]` |
| [ex21_Skala_geometry_optimization.py](ex21_Skala_geometry_optimization.py) | Geometry optimization with Skala | `pyfock[ase,skala]` |

## Embedding: FDE and subsystem DFT

| Example | Shows | Needs |
|---|---|---|
| [ex22_FDE_frozen_density_embedding.py](ex22_FDE_frozen_density_embedding.py) | Frozen-density embedding with freeze-and-thaw cycles | |
| [ex23_FDE_hybrid_functional.py](ex23_FDE_hybrid_functional.py) | A hybrid functional for the active subsystem | |
| [ex24_sDFT_water_cluster.py](ex24_sDFT_water_cluster.py) | Subsystem DFT of 20 water molecules | |
| [ex25_sDFT_Harris_step.py](ex25_sDFT_Harris_step.py) | The Harris energy after subsystem DFT | |
| [ex26_sDFT_large_systems.py](ex26_sDFT_large_systems.py) | The iterative density fit for large systems | |
| [ex27_FDE_with_sDFT_environment.py](ex27_FDE_with_sDFT_environment.py) | An environment density from subsystem DFT | |
| [ex28_sDFT_water_dimer_interaction_curve.py](ex28_sDFT_water_dimer_interaction_curve.py) | Interaction curve: KS-DFT, sDFT and the Harris step (takes a while) | `matplotlib` |
| [ex29_FDE_CCSD_in_DFT_with_PySCF.py](ex29_FDE_CCSD_in_DFT_with_PySCF.py) | CCSD in a DFT embedding potential | `pyscf` |

## Applications

| Example | Shows | Needs |
|---|---|---|
| [ex30_Interaction_energy_counterpoise.py](ex30_Interaction_energy_counterpoise.py) | Interaction energy with the counterpoise correction | |
| [ex31_Basis_set_comparison.py](ex31_Basis_set_comparison.py) | Binding energy of the water dimer in several basis sets (takes a while) | |
| [ex32_HF_isolated_atoms.py](ex32_HF_isolated_atoms.py) | Hartree-Fock of free atoms | |
| [ex33_PBC_ring_LiH.py](ex33_PBC_ring_LiH.py) | A periodic chain approximated by a ring | |

## Building blocks: integrals and methods

| Example | Shows | Needs |
|---|---|---|
| [ex34_Integrals_one_electron.py](ex34_Integrals_one_electron.py) | Overlap, kinetic and nuclear-attraction matrices, blocks of them | |
| [ex35_Integrals_two_electron.py](ex35_Integrals_two_electron.py) | Four-, three- and two-center integrals by three methods | |
| [ex36_Integrals_Schwarz_screening.py](ex36_Integrals_Schwarz_screening.py) | Schwarz screening of the three-center integrals | |
| [ex37_Integrals_cartesian_to_spherical.py](ex37_Integrals_cartesian_to_spherical.py) | Matrices over Cartesian and spherical basis functions | |
| [ex38_XC_functional_evaluation.py](ex38_XC_functional_evaluation.py) | A functional at given densities, PyFock against LibXC | `pylibxc` |
| [ex39_HF_TDA_excitations.py](ex39_HF_TDA_excitations.py) | Excitation energies (TDA) built from Hartree-Fock orbitals and integrals | |
| [ex40_VQE_PennyLane.py](ex40_VQE_PennyLane.py) | VQE for H2 on PyFock's integrals | `pennylane` |
| [ex41_VQE_dissociation_curves.py](ex41_VQE_dissociation_curves.py) | VQE dissociation curves of H2 and LiH (takes a while) | `pennylane`, `matplotlib` |
| [ex42_Utils_system_information.py](ex42_Utils_system_information.py) | The machine a calculation runs on | |

## GPU examples

They need an NVIDIA GPU and CuPy for its CUDA version (for example `pip install cupy-cuda12x`).
Without them, `DFT`, `DFT_Grad`, `Grids`, the cube file functions and the ASE calculator run on the CPU and print a message.
`FDE`, `sDFT` and the `*_cupy` integral functions stop with an error instead.

| Example | Mirrors | Shows |
|---|---|---|
| [gpu/ex01_DFT_first_calculation_gpu.py](gpu/ex01_DFT_first_calculation_gpu.py) | ex01 | A DFT energy on the GPU |
| [gpu/ex04_DFT_functionals_gpu.py](gpu/ex04_DFT_functionals_gpu.py) | ex04 | LDA, GGA and meta-GGA functionals |
| [gpu/ex05_DFT_hybrids_and_HF_gpu.py](gpu/ex05_DFT_hybrids_and_HF_gpu.py) | ex05 | Hybrids and Hartree-Fock (RI-K), compared with the CPU |
| [gpu/ex07_DFT_without_density_fitting_gpu.py](gpu/ex07_DFT_without_density_fitting_gpu.py) | ex07 | Four-center integrals, evaluated on the device |
| [gpu/ex09_DFT_XC_grids_gpu.py](gpu/ex09_DFT_XC_grids_gpu.py) | ex09 | Integration grids built on the GPU |
| [gpu/ex11_DFT_ECP_gpu.py](gpu/ex11_DFT_ECP_gpu.py) | ex11 | Effective core potentials |
| [gpu/ex12_DFT_performance_options_gpu.py](gpu/ex12_DFT_performance_options_gpu.py) | ex12 | Dynamic precision |
| [gpu/ex14_Properties_cube_files_gpu.py](gpu/ex14_Properties_cube_files_gpu.py) | ex14 | Cube files of the density, HOMO and LUMO |
| [gpu/ex16_Gradients_analytical_gpu.py](gpu/ex16_Gradients_analytical_gpu.py) | ex16 | Analytical forces, compared with the CPU |
| [gpu/ex17_ASE_geometry_optimization_gpu.py](gpu/ex17_ASE_geometry_optimization_gpu.py) | ex17 | Geometry optimization with ASE |
| [gpu/ex20_Skala_neural_functional_gpu.py](gpu/ex20_Skala_neural_functional_gpu.py) | ex20 | Skala on the GPU |
| [gpu/ex22_FDE_frozen_density_embedding_gpu.py](gpu/ex22_FDE_frozen_density_embedding_gpu.py) | ex22 | Frozen-density embedding |
| [gpu/ex24_sDFT_water_cluster_gpu.py](gpu/ex24_sDFT_water_cluster_gpu.py) | ex24 | Subsystem DFT |
| [gpu/ex25_sDFT_Harris_step_gpu.py](gpu/ex25_sDFT_Harris_step_gpu.py) | ex25 | The Harris energy after subsystem DFT |
| [gpu/ex34_Integrals_one_electron_gpu.py](gpu/ex34_Integrals_one_electron_gpu.py) | ex34 | One-electron integrals as CuPy arrays |
| [gpu/ex35_Integrals_two_electron_gpu.py](gpu/ex35_Integrals_two_electron_gpu.py) | ex35 | Three- and two-center integrals as CuPy arrays |
| [gpu/ex43_DFT_range_separated_hybrids_gpu.py](gpu/ex43_DFT_range_separated_hybrids_gpu.py) | ex43 | Range-separated hybrids: energy and gradient of decane |
| [gpu/ex44_DFT_nonlocal_correlation_gpu.py](gpu/ex44_DFT_nonlocal_correlation_gpu.py) | ex44 | VV10 and rVV10 |
| [gpu/ex45_DFT_spin_polarized_gpu.py](gpu/ex45_DFT_spin_polarized_gpu.py) | ex45 | Radicals and triplets: energy, spin populations and forces |
| [gpu/ex46_DFT_free_spin_moment_gpu.py](gpu/ex46_DFT_free_spin_moment_gpu.py) | ex46 | The SCF finds the number of unpaired electrons |
| [gpu/ex47_Properties_spin_density_cube_gpu.py](gpu/ex47_Properties_spin_density_cube_gpu.py) | ex47 | Cube files of the spin density and the singly occupied orbital |

## Notebooks

[`Notebook_Tutorial/`](Notebook_Tutorial) has a guided introduction (`Introduction-to-PyFock-Tutorial.ipynb`)
and two notebooks on Skala.

## Earlier numbering

The examples were renumbered in December 2026. The old files stay available under the git tag
[`examples-2026-11`](https://github.com/manassharma07/PyFock/tree/examples-2026-11/examples). They
correspond to the new ones as follows:

| Old | New |
|---|---|
| ex01_Basis, ex02_Basis | ex03_Basis_sets |
| ex03_Graphics_visualize_mol | ex02_Mol_molecule_input (commented) |
| ex04_Integrals_nuclear, ex05_Integrals_kinetic, ex06_Integrals_overlap | ex34_Integrals_one_electron |
| ex07 to ex13 (4c2e, 3c2e, 2c2e integrals) | ex35_Integrals_two_electron |
| ex14_Integrals_schwarz_screening_density_fitting | ex36_Integrals_Schwarz_screening |
| ex15_DFT_LDA_GGA_metaGGA_DF | ex01_DFT_first_calculation, ex04_DFT_functionals |
| ex16_system_information | ex42_Utils_system_information |
| ex17_CAO_2_SAO_conversion | ex37_Integrals_cartesian_to_spherical |
| ex18_XC_funcs_libxc, ex19_XC_funcs_libxc_pyfock | ex38_XC_functional_evaluation |
| ex20_XC_grids_generate | ex09_DFT_XC_grids, gpu/ex09_DFT_XC_grids_gpu |
| ex21, ex22, ex23 (AO values, AO gradients, density on grids) | ex15_Properties_density_on_grid |
| ex24, ex25 (cube files) | ex14_Properties_cube_files |
| ex26_PBC_ring_gen | ex33_PBC_ring_LiH |
| ex27_PBC_ring_gen | benchmarks_tests/benchmark_PBC_ring_LiH.py |
| ex28_DFT_LDA_GGA_metaGGA_without_DF | ex07_DFT_without_density_fitting |
| ex29_TDHF-TDA | ex39_HF_TDA_excitations |
| ex30_HF_for_isolated_atoms | ex32_HF_isolated_atoms |
| ex31_DFT_LDA_numerical_gradients, ex41_DFT_LDA_analytical_gradients | ex16_Gradients_analytical |
| ex32_ASE_water_optimization | ex17_ASE_geometry_optimization |
| ex33_ASE_CI_NEB_ethane_torsional_barrier | ex19_ASE_NEB_ethane_rotation |
| ex34_DFT_LDA_GGA_metaGGA_DF_pyscf_grids | ex09_DFT_XC_grids (the default grid now matches it) |
| ex35_VQE_using_PyFock_and_Pennylane | ex40_VQE_PennyLane |
| ex36_VQE_H2_dissociation_curve, ex37_VQE_LiH_dissociation_curve | ex41_VQE_dissociation_curves |
| ex38_H2O_dimer_binding_BSSE | ex30_Interaction_energy_counterpoise |
| ex39_ECP_integrals_and_DFT | ex11_DFT_ECP |
| ex40_qavg_vSZPs_basis_H2O_dimer_comparison | ex31_Basis_set_comparison |
| ex42_SANO_initial_guess | ex08_DFT_initial_guess |
| ex43_D3_dispersion_correction | ex10_DFT_D3_dispersion |
| ex44_Skala_neural_functional | ex20_Skala_neural_functional, gpu/ex20_Skala_neural_functional_gpu |
| ex45_ASE_geometry_optimization_with_Skala | ex21_Skala_geometry_optimization |
| ex46_GPU_analytical_gradients | gpu/ex16_Gradients_analytical_gpu |
| ex47_ASE_geometry_optimization_density_extrapolation | ex18_ASE_density_extrapolation |
| ex48_RI_K_HF_and_hybrids_on_the_GPU | gpu/ex05_DFT_hybrids_and_HF_gpu |
| ex49_FDE_frozen_density_embedding | ex22_FDE_frozen_density_embedding |
| ex50_sDFT_water_cluster | ex24_sDFT_water_cluster |
| ex51_WFT_in_DFT_embedding_with_PySCF | ex29_FDE_CCSD_in_DFT_with_PySCF |
| ex52_FDE_with_sDFT_environment | ex27_FDE_with_sDFT_environment |
| ex53_FDE_hybrid_functional | ex23_FDE_hybrid_functional |
| ex54_sDFT_Harris_step | ex25_sDFT_Harris_step |
| ex55_sDFT_Harris_water_dimer_interaction_curve | ex28_sDFT_water_dimer_interaction_curve |
| ex56_sDFT_large_systems | ex26_sDFT_large_systems |
