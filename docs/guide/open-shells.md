---
title: Radicals and open shells
short: Open shells
summary: Spin-polarized DFT and Hartree-Fock for radicals, triplets, atoms and magnetic molecules.
runs: CPU, [GPU](gpu.md)
examples: ex45 ex46 ex47
notes: spin-polarized
keywords: spin polarized unrestricted uks uhf radical triplet doublet multiplicity unpaired electrons magnetic moment spin density diradical broken symmetry s2 contamination alpha beta
---

The spin state belongs to the molecule. A molecule with unpaired electrons is calculated with separate orbitals for both spins, without further settings:

```python title="open_shell.py"
from pyfock import Basis, DFT, Mol

mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]], multiplicity=3)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

print('Energy (Ha):', energy)
print('Electrons:', dft.nalpha, 'alpha,', dft.nbeta, 'beta')
print('<S^2>:', dft.S2)
print('Spin populations:', dft.atomic_spin_populations)
```

```output
Energy (Ha): -150.24884691743847
Electrons: 9 alpha, 7 beta
<S^2>: 2.004302122227662
Spin populations: [1. 1.]
```

> [!IMPORTANT]
> `scf()` returns **three** values here: the energy and one density matrix per spin. The total density is `dmat_alpha + dmat_beta`, also in `dft.dmat`.

## Giving the spin state

| Case | Input |
|---|---|
| Triplet | `Mol(..., multiplicity=3)` or `Mol(..., unpaired_electrons=2)` |
| Radical with an odd number of electrons | nothing: a doublet is the default |
| Radical cation or anion | `Mol(..., charge=1)`: again a doublet |
| Single atom | nothing: its ground state is known |
| Closed shell | nothing |

## Letting the SCF find it

If you do not know the number of unpaired electrons, as for a transition-metal compound, set `spin_polarized` and give no multiplicity:

```python title="free_spin.py"
from pyfock import Basis, DFT, Mol

mol = Mol(atoms=[['Cr', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.62]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.sao = True
dft.spin_polarized = True
energy, dmat_alpha, dmat_beta = dft.scf()

print('Multiplicity:', dft.nalpha - dft.nbeta + 1)
```

```output
Multiplicity: 5
```

The state found is stable, but it need not be the lowest one, in particular with hybrid functionals and Hartree-Fock. Calculate the neighbouring multiplicities and compare their energies before you trust it.

## Results

| Attribute | Content |
|---|---|
| `mo_energies_alpha`, `mo_coefficients_alpha`, `mo_occupations_alpha`, and with `_beta` | orbitals of each spin; `mo_energies` without a spin is `None` |
| `S2` | ⟨S²⟩. A value well above S(S+1), which is printed next to it, means spin contamination |
| `atomic_charges`, `atomic_spin_populations` | Mulliken analysis |

The spin density shows where the unpaired electron is. Write it as a [cube file](cube-files.md#spin-density) and look at it.

## Diradicals and coupled spins

A singlet with one unpaired electron on each of two atoms needs a start with opposite spins:

```python
mol = Mol(atoms=[['H', 0, 0, 0], ['H', 0, 0, 3.0]], multiplicity=1)
dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.spin_polarized = True
dft.atomic_moments = [1, -1]        # unpaired electrons per atom, negative for beta
```

`atomic_moments` is only a start. If both moments vanish during the SCF, the closed shell is more stable.

## On a GPU

`use_gpu=True` is all it takes, as for a closed shell:

```python
dft = DFT(mol, basis, xc='PBE', ncores=4, use_gpu=True)
energy, dmat_alpha, dmat_beta = dft.scf()
forces = DFT_Grad(dft).calculate()['forces']
```

The energies and forces are those of the CPU. The density matrices, the orbitals and the other results come back as NumPy arrays. See [Calculations on a GPU](gpu.md) for when it pays off.

## Limits

- [Subsystem DFT](subsystem-dft.md) and [frozen-density embedding](frozen-density-embedding.md) need closed shells.
- ROKS and ROHF are not available.

All functionals, density fitting, [forces](forces.md), [heavy elements](heavy-elements.md) and [geometry optimization](geometry-optimization.md) work, on the CPU and on the GPU.
