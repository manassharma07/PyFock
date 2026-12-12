# FDE with a hybrid functional for the active subsystem
#
# The functional of a subsystem may be a global hybrid (B3LYP, PBE0): its exact exchange is that of
# the subsystem's own orbitals, so its cost depends on the size of that subsystem only. xc_env gives
# the environment another functional, here a GGA, which keeps a large environment cheap. The
# non-additive exchange-correlation term always needs an LDA or GGA (xc_nadd; by default the GGA
# the hybrid is built on, PBE for PBE0 and BLYP for B3LYP).
from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE0', xc_env='PBE', kedf='LC94', ncores=4)
fde.fat_cycles = 3
energy, dmat_active = fde.scf()

print('\nTotal energy (Ha):', energy)
print('Exact exchange of the active subsystem (Ha):', fde.energies['exact_exchange_active'])
print('Non-additive exchange-correlation energy (Ha):', fde.energies['xc_nonadditive'])
