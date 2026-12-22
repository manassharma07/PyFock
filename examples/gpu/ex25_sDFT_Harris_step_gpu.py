# Harris step after subsystem DFT on the GPU (the CPU example ex25 with use_gpu=True)
#
# The Kohn-Sham energy functional of the whole cluster is evaluated once on the converged subsystem densities.
# The Kohn-Sham matrix of the whole system is built on the device from what the subsystem calculation already
# knows, and its occupied eigenvalues are summed without a diagonalization, so the step stays cheap and small in
# memory for hundreds of molecules.
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='../water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=4, use_gpu=True)
sdft.harris_step = True
energy, dmats = sdft.scf()

print('\nSubsystem-DFT energy (Ha):', energy)
print('Harris energy (Ha):       ', sdft.Harris_energy)
print('Time of the step (s):     ', sdft.timings['harris'])
