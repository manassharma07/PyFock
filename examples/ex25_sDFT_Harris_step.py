# Harris step after subsystem DFT
#
# Subsystem DFT gives the density of a cluster cheaply, but its energy carries the error of the approximate
# kinetic-energy functional. With harris_step the Kohn-Sham energy functional of the whole cluster is evaluated
# once on the converged subsystem densities (one Kohn-Sham matrix of the whole system and its occupied
# eigenvalues, no further self-consistency). That energy is much closer to a Kohn-Sham calculation of the
# whole cluster, and the step takes less time than the subsystem calculation itself.
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=4)
sdft.harris_step = True
energy, dmats = sdft.scf()

print('\nSubsystem-DFT energy (Ha):', energy)
print('Harris energy (Ha):       ', sdft.Harris_energy)
print('Time of the step (s):     ', sdft.timings['harris'])
# Kohn-Sham DFT of the same cluster for comparison: DFT(mol, basis, xc='PBE', ncores=4).scf()
# The same switch exists in FDE: fde.harris_step = True, result in fde.Harris_energy.
