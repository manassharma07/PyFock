# Wave-function-in-DFT embedding: FDE with PyFock, coupled cluster for the active subsystem with PySCF
#
# FDE stores the embedding potential of the active subsystem as a matrix in its basis functions.
# Added to the one-electron Hamiltonian of a calculation on the active subsystem alone, it embeds
# that calculation in the environment ('pyscf' or 'turbomole' selects the basis-function convention).
from pyscf import cc, gto, scf

from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', kedf='LC94', ncores=4)
fde.sao = True                        # spherical basis functions, the default of PySCF
energy_fde, dmat_active = fde.scf()   # also writes embdpot.npz and embdpot
vemb = fde.embedding_potential_matrix('pyscf')

# The active subsystem alone in PySCF, same basis set, with the embedding potential
active = fde.mol_active
mol_pyscf = gto.M(atom=[[active.atomicSpecies[i], tuple(active.coordsBohrs[i])] for i in range(active.natoms)],
                  unit='Bohr', basis='def2-svp')
mf = scf.RHF(mol_pyscf)
hcore = mf.get_hcore()
mf.get_hcore = lambda *args: hcore + vemb
mf.kernel()
mycc = cc.CCSD(mf).run()

# Replace the DFT energy of the active subsystem in the fixed embedding potential by the CCSD one
print('FDE (DFT-in-DFT) energy (Ha):', energy_fde)
print('CCSD-in-DFT energy (Ha):     ', energy_fde - fde.energies['active_in_embedding_potential'] + mycc.e_tot)
