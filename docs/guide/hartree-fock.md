---
title: Hartree-Fock
summary: Hartree-Fock is the functional `'HF'`, with fitted or exact integrals.
runs: CPU, [GPU](gpu.md)
examples: ex05 ex07 ex32
notes: ri-k-exchange, four-center-integrals
keywords: hf hartree fock rhf uhf ri-k rijk exact exchange atoms scf wavefunction
---

```python title="hartree_fock.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

hf = DFT(mol, basis, xc='HF', ncores=4)
energy, dmat = hf.scf()

print('Energy (Ha):', energy)
print('Exchange energy (Ha):', hf.Exx_energy)
```

```output
Energy (Ha): -75.96175622010261
Exchange energy (Ha): -8.944167281415838
```

Both the Coulomb and the exchange term are fitted here, with the auxiliary basis set `def2-universal-jkfit`. Everything on the [DFT page](dft.md) applies, except the settings of the integration grid: Hartree-Fock has none.

## With exact four-center integrals

```python
hf = DFT(mol, basis, xc='HF', ncores=4)
hf.isDF = False
energy, dmat = hf.scf()
```

This is Hartree-Fock without approximations, for small molecules and reference values. [Without density fitting](without-density-fitting.md) explains the settings.

## Open shells

A molecule with unpaired electrons gives unrestricted Hartree-Fock (UHF):

```python
mol = Mol(coordfile='h2o.xyz', charge=1)       # the cation has 9 electrons: a doublet
hf = DFT(mol, basis, xc='HF', ncores=4)
energy, dmat_alpha, dmat_beta = hf.scf()
```

See [Radicals and open shells](open-shells.md). Restricted open-shell Hartree-Fock (ROHF) is not available.

`HF_atoms` calculates free atoms in their ground-state configuration, see [ex32](../../examples/ex32_HF_isolated_atoms.py).

## Methods on top of Hartree-Fock

[MP2, CCSD and CCSD(T)](mp2-and-coupled-cluster.md) are built in: `CCSD(hf, triples=True).run()`.

For other methods, the orbitals, their energies and the integrals are available as NumPy arrays. [Excited states](excited-states.md) builds one in thirty lines, and [ex40](../../examples/ex40_VQE_PennyLane.py) passes the integrals to a quantum-computing library.
