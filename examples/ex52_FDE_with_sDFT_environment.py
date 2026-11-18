# FDE with the density of the environment from subsystem DFT
#
# For a molecule in a large environment of small molecules (a solute in water) the frozen density
# of the environment can come from an sDFT calculation of the environment alone, which costs much
# less than its Kohn-Sham calculation. FDE then only has to converge the active subsystem.
from pyfock import Basis, FDE, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# The environment alone (all atoms but the first molecule), every molecule a subsystem
mol_env = Mol(atoms=mol.atoms[3:])
basis_env = Basis(mol_env, {'all': Basis.load(mol=mol_env, basis_name='def2-SVP')})
env = sDFT(mol_env, basis_env, xc='PBE', kedf='LC94', ncores=4)
env.scf()

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', kedf='LC94', ncores=4)
fde.env_dmat = env.total_density_matrix()
energy, dmat_active = fde.scf()

# FDE treats the given density like that of a single Kohn-Sham determinant; the non-additive
# kinetic energy between the molecules of the environment completes the total energy.
print('\nTotal energy (Ha):', energy + env.energies['kinetic_nonadditive'])
print('Embedding potential of the active molecule:', fde.embedding_potential.shape, 'matrix, also in embdpot.npz')
