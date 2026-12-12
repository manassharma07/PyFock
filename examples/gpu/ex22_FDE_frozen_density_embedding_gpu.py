# Frozen-density embedding on the GPU (the CPU example ex22 with use_gpu=True)
#
# The grid terms, the density-fitted Coulomb term and the matrix algebra of both subsystems run on the
# device. Unlike DFT, FDE stops with an error when use_gpu=True finds no CuPy or no GPU.
from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='../h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# Atoms 0-2 (the first water molecule) are the active subsystem, all other atoms the environment.
fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', kedf='LC94', ncores=4, use_gpu=True)
fde.fat_cycles = 3
energy, dmat_active = fde.scf()

print('\nTotal energy (Ha):', energy)
print('Non-additive kinetic energy (Ha):', fde.energies['kinetic_nonadditive'])
print('Non-additive exchange-correlation energy (Ha):', fde.energies['xc_nonadditive'])
