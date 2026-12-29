---
title: Coupled cluster in a DFT environment
short: Wavefunction in DFT
summary: Export the embedding potential and add it to a wavefunction calculation in another program.
runs: CPU
needs: a program for the wavefunction method, here `pyscf`
examples: ex29
notes: fde-sdft
context: FDE
keywords: wft-in-dft ccsd in dft embedding potential export pyscf turbomole embdpot wavefunction coupled cluster mp2
---

[Frozen-density embedding](frozen-density-embedding.md) turns the environment into a potential: a matrix in the basis functions of the active part. Added to the one-electron Hamiltonian, it embeds any method that works with orbitals.

```python title="ccsd_in_dft.py"
from pyscf import cc, gto, scf

from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', ncores=4)
fde.sao = True
energy_fde, dmat_active = fde.scf()
potential = fde.embedding_potential_matrix('pyscf')

# the active molecule alone, with the potential in its Hamiltonian
active = fde.mol_active
molecule = gto.M(atom=[[active.atomicSpecies[i], tuple(active.coordsBohrs[i])] for i in range(active.natoms)],
                 unit='Bohr', basis='def2-svp')
hf = scf.RHF(molecule)
hcore = hf.get_hcore()
hf.get_hcore = lambda *args: hcore + potential
hf.kernel()
ccsd = cc.CCSD(hf).run()

energy = energy_fde - fde.energies['active_in_embedding_potential'] + ccsd.e_tot
print('DFT in DFT (Ha): ', energy_fde)
print('CCSD in DFT (Ha):', energy)
```

```output
DFT in DFT (Ha):  -152.5179554187
CCSD in DFT (Ha): -152.4202526713
```

The last formula replaces the DFT energy of the active molecule in the potential by that of CCSD.

## Other programs

`embedding_potential_matrix('pyscf')` and `embedding_potential_matrix('turbomole')` return the matrix with the order and the normalization of the basis functions of these programs. `scf()` also writes the files `embdpot.npz` and `embdpot`, a text file in the TURBOMOLE format. `save_embedding_potential = False` switches the files off.

For a program of your own, `fde.embedding_potential` is the matrix in the functions of `fde.basis_active`, which belongs to the [integrals](integrals.md) of PyFock.
