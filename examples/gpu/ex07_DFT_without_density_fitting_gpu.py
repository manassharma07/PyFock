# DFT and Hartree-Fock without density fitting on the GPU (the CPU example ex07 with use_gpu=True)
#
# The four-center integrals are evaluated with Rys quadrature on the device, stored or, in direct SCF,
# recomputed in every iteration.
from pyfock import Basis, DFT, Mol

xc = 'PBE'
# xc = 'R2SCAN'
# xc = 'HF'

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# 1. The significant four-center integrals stored in memory
dft = DFT(mol, basis, xc=xc, ncores=4, use_gpu=True)
dft.isDF = False
energy_stored, dmat = dft.scf()

# 2. Direct SCF
dft = DFT(mol, basis, xc=xc, ncores=4, use_gpu=True)
dft.isDF = False
dft.direct_scf = True
energy_direct, dmat = dft.scf()

print('\nRan on the GPU:', dft.use_gpu)
print('Integrals stored (Ha):', energy_stored)
print('Direct SCF (Ha):      ', energy_direct)
