<div align="center">

<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/manassharma07/PyFock/main/docs/images/logo-dark.png">
  <img src="https://raw.githubusercontent.com/manassharma07/PyFock/main/docs/images/logo.png" alt="PyFock" width="220">
</picture></h1>

**Quantum chemistry with Gaussian basis functions, written entirely in Python, for CPUs and GPUs**

[![PyPI](https://img.shields.io/pypi/v/pyfock.svg)](https://pypi.org/project/pyfock/)
[![Documentation](https://img.shields.io/badge/docs-pyfock--docs.bragitoff.com-blue.svg)](https://pyfock-docs.bragitoff.com)
[![MIT License](https://img.shields.io/github/license/manassharma07/PyFock.svg)](https://github.com/manassharma07/PyFock/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/paper-J.%20Phys.%20Chem.%20A-b31b1b.svg)](https://doi.org/10.1021/acs.jpca.6c03727)
[![Stars](https://img.shields.io/github/stars/manassharma07/PyFock.svg?style=flat)](https://github.com/manassharma07/PyFock/stargazers)

[Documentation](https://pyfock-docs.bragitoff.com) ·
[Try it in the browser](https://pyfock.streamlit.app) ·
[Kaggle notebook](https://www.kaggle.com/code/ducktape07/pyfock-tutorial) ·
[Homepage](https://pyfock.bragitoff.com) ·
[Report a problem](https://github.com/manassharma07/PyFock/issues)

<a href="https://pyfock.streamlit.app"><img src="https://raw.githubusercontent.com/manassharma07/PyFock/main/docs/images/gui.gif" alt="A DFT calculation of benzene in the web interface: choose the molecule and the method, run it, look at the energies and orbitals" width="700"></a>

*The [web interface](https://pyfock.streamlit.app): no installation needed*

</div>

PyFock calculates energies, forces and properties of molecules with density functional theory and Hartree-Fock. All of it is Python, including the molecular integrals. [Numba](https://numba.pydata.org) compiles the time-critical parts, so that it runs about as fast as programs written in C++ or Fortran, and up to 14 times faster on a GPU than on four CPU cores.

It is easy to install, to read and to change, for research, teaching and for trying out new methods.

## Installation

```bash
pip install pyfock
```

This works on Windows, macOS and Linux, without a compiler. The [installation page](https://pyfock-docs.bragitoff.com/guide/installation.html) covers GPUs and the optional packages.

## Examples

**The energy of a molecule**

```python
from pyfock import Basis, DFT, Mol

mol = Mol(atoms=[['O', 0.000,  0.000,  0.117],
                 ['H', 0.000,  0.757, -0.469],
                 ['H', 0.000, -0.757, -0.469]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

print('Energy (Hartree):', energy)      # -76.273760
```

Add `use_gpu=True` to run it on a GPU. The very first run takes longer, because Numba compiles the code once.

**A geometry optimization**, with [ASE](https://ase-lib.org) (`pip install "pyfock[ase]"`)

```python
from ase.build import molecule
from ase.optimize import BFGS
from pyfock import PyFockCalculator

ethanol = molecule('CH3CH2OH')
ethanol.calc = PyFockCalculator(functional='PBE', basis='def2-SVP', ncores=4)

BFGS(ethanol).run(fmax=0.04)
ethanol.write('ethanol_optimized.xyz')
```

**Integrals for a method of your own**, with `mol` and `basis` from above

```python
from pyfock import Integrals

S = Integrals.overlap_mat_symm(basis)      # NumPy arrays
T = Integrals.kin_mat_symm(basis)
V = Integrals.nuc_mat_symm(basis, mol)
eri = Integrals.rys_4c2e_symm(basis)       # (ij|kl)
```

The [`examples`](https://github.com/manassharma07/PyFock/tree/main/examples) folder has more than 40 short scripts, ordered as a course.

## What it can do

| | |
|---|---|
| **Methods** | [DFT](https://pyfock-docs.bragitoff.com/guide/dft.html) and [Hartree-Fock](https://pyfock-docs.bragitoff.com/guide/hartree-fock.html), [LDA, GGA, meta-GGA](https://pyfock-docs.bragitoff.com/guide/functionals.html), [hybrid and range-separated functionals](https://pyfock-docs.bragitoff.com/guide/hybrid-functionals.html), [VV10 and D3 dispersion](https://pyfock-docs.bragitoff.com/guide/dispersion.html), the neural functional [Skala](https://pyfock-docs.bragitoff.com/guide/skala.html), [radicals and open shells](https://pyfock-docs.bragitoff.com/guide/open-shells.html), [heavy elements](https://pyfock-docs.bragitoff.com/guide/heavy-elements.html) |
| **Structures** | [forces](https://pyfock-docs.bragitoff.com/guide/forces.html), [geometry optimization](https://pyfock-docs.bragitoff.com/guide/geometry-optimization.html), [reaction paths (NEB)](https://pyfock-docs.bragitoff.com/guide/reaction-paths.html), [vibrations](https://pyfock-docs.bragitoff.com/guide/vibrations.html), [molecular dynamics](https://pyfock-docs.bragitoff.com/guide/molecular-dynamics.html) |
| **Large clusters** | [subsystem DFT](https://pyfock-docs.bragitoff.com/guide/subsystem-dft.html) and [frozen-density embedding](https://pyfock-docs.bragitoff.com/guide/frozen-density-embedding.html) |
| **Properties** | [charges and dipole moments](https://pyfock-docs.bragitoff.com/guide/charges-and-dipoles.html), [cube files of densities and orbitals](https://pyfock-docs.bragitoff.com/guide/cube-files.html), [interaction energies](https://pyfock-docs.bragitoff.com/guide/interaction-energies.html) |
| **Speed** | [several CPU cores, GPUs](https://pyfock-docs.bragitoff.com/guide/gpu.html), density fitting with multipoles, a [limit on the memory](https://pyfock-docs.bragitoff.com/guide/speed-and-memory.html) |

[What works with what](https://pyfock-docs.bragitoff.com/guide/what-works-with-what.html) shows which of these can be combined. With matching settings, the energies [agree with PySCF](https://pyfock-docs.bragitoff.com/guide/accuracy.html) to 10⁻⁷ Hartree.

## Where to go next

- **New here:** [A first calculation](https://pyfock-docs.bragitoff.com/guide/first-calculation.html), then the user guide page for your task. Every page has a complete script.
- **Without installing anything:** the [web interface](https://pyfock.streamlit.app) ([source](https://github.com/manassharma07/PyFock-GUI)), or a notebook on [Kaggle](https://www.kaggle.com/code/ducktape07/pyfock-tutorial) or [Colab](https://colab.research.google.com/drive/1d2QpcE2vLt7c6_s48r3GUXruMT7rB-ua?usp=sharing). There are [more notebooks](https://pyfock-docs.bragitoff.com/guide/gui-and-notebooks.html), also with GPUs and benchmarks.
- **Looking up a class or a setting:** the [API reference](https://pyfock-docs.bragitoff.com/api/index.html).
- **Changing PyFock:** the [developer documentation](https://pyfock-docs.bragitoff.com/developers/overview.html) has the methods, the validation and the benchmarks. Read [AGENTS.md](https://github.com/manassharma07/PyFock/blob/main/AGENTS.md) before a pull request. Contributions and [bug reports](https://github.com/manassharma07/PyFock/issues) are welcome.

## Citation

If PyFock helps your research, please cite:

> M. Sharma and M. Sierka, *PyFock: A Just-In-Time Compiled Gaussian Basis DFT Python Code for CPU and GPU Architectures*, J. Phys. Chem. A (2026), [doi:10.1021/acs.jpca.6c03727](https://doi.org/10.1021/acs.jpca.6c03727)

[BibTeX and the references for functionals and basis sets](https://pyfock-docs.bragitoff.com/guide/citing.html). The data of the paper are on [Zenodo](https://doi.org/10.5281/zenodo.24948076).

## License and contact

PyFock is free software under the [MIT License](https://github.com/manassharma07/PyFock/blob/main/LICENSE).

Manas Sharma · [manas.sharma@uni-jena.de](mailto:manas.sharma@uni-jena.de) · [manas.bragitoff.com](https://manas.bragitoff.com) · [LinkedIn](https://www.linkedin.com/in/manassharma07)
