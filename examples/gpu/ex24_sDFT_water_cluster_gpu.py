# Subsystem DFT of a water cluster on the GPU (the CPU example ex24 with use_gpu=True)
#
# Every molecule is a subsystem with its own orbitals, embedded in the density of all the others; the
# grid terms, the fit of the total density and the subsystem matrices run on the device. Unlike DFT,
# sDFT stops with an error when use_gpu=True finds no CuPy or no GPU.
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='../water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=4, use_gpu=True)
energy, dmats = sdft.scf()

print('\nNumber of subsystems:', sdft.nsub)
print('Total energy (Ha):', energy)
print('Cycles:', sdft.niter)
