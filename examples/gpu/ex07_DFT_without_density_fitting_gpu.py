# DFT and Hartree-Fock without density fitting on the GPU (the CPU example ex07 with use_gpu=True)
#
# The four-center integrals are evaluated on the device in every iteration. Nothing is stored, so that the
# memory grows only with the square of the number of basis functions. The first run compiles the kernels, which
# takes a few minutes; later runs load them from the disk.
from pyfock import Basis, DFT, Mol

xc = 'PBE'
# xc = 'R2SCAN'
# xc = 'CAM-B3LYP'
# xc = 'HF'

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc=xc, ncores=4, use_gpu=True)
dft.isDF = False
energy, dmat = dft.scf()

print('\nRan on the GPU:', dft.use_gpu)
print('Total energy (Ha):', energy)
