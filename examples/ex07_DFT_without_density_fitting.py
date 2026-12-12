# DFT and Hartree-Fock without density fitting: four-center integrals
#
# Density fitting (the default) is fast and accurate. Without it, the Coulomb and exchange terms use the
# four-center electron repulsion integrals, either stored in memory (fast, but the memory grows with the
# fourth power of the number of basis functions) or recomputed in every iteration (direct SCF: little
# memory, slower). Use it for small molecules and for comparisons.
from pyfock import Basis, DFT, Mol

xc = 'PBE'
# xc = 'R2SCAN'
# xc = 'HF'

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# 1. The significant four-center integrals stored in memory
dft = DFT(mol, basis, xc=xc, ncores=4)
dft.isDF = False
energy_stored, dmat = dft.scf()

# 2. Direct SCF
dft = DFT(mol, basis, xc=xc, ncores=4)
dft.isDF = False
dft.direct_scf = True
# dft.rys = False   # Obara-Saika instead of Rys quadrature: the same energy, Rys is as fast or faster
energy_direct, dmat = dft.scf()

print('\nIntegrals stored (Ha):', energy_stored)
print('Direct SCF (Ha):      ', energy_direct)
