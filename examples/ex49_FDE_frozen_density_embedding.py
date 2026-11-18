# Frozen-density embedding (FDE)
#
# A system is split into an active subsystem and an environment. The active subsystem is solved in
# the embedding potential of the frozen density of the environment (its nuclei, its Coulomb
# potential, and the non-additive exchange-correlation and kinetic potentials), which is much
# cheaper than a Kohn-Sham calculation of the whole system when the environment is large.
# With freeze-and-thaw cycles the two subsystems swap roles until the energy is stationary.
from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# Atoms 0-2 (the first water molecule) are the active subsystem, all other atoms the environment.
# kedf is the kinetic-energy functional of the non-additive kinetic term ('LC94' is also known as PW91k).
fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', kedf='LC94', ncores=4)
fde.fat_cycles = 3                        # 0 (default): the environment keeps its isolated density
# fde.basis_expansion = 'supermolecular'  # give both subsystems the basis functions of all atoms
# fde.isDF = False                        # four-center integrals instead of density fitting
energy, dmat_active = fde.scf()

print('\nTotal energy (Ha):', energy)
print('Energy after the initial step and after every freeze-and-thaw cycle:', fde.fat_energies)
print('Non-additive kinetic energy (Ha):', fde.energies['kinetic_nonadditive'])
print('Non-additive exchange-correlation energy (Ha):', fde.energies['xc_nonadditive'])
# The embedding potential of the active subsystem was written to embdpot.npz and embdpot (see ex51).
