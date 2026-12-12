# Your first DFT calculation on the GPU: the CPU example ex01 with use_gpu=True
#
# use_gpu=True runs the whole SCF on an NVIDIA GPU: integrals, density fitting, the exchange-correlation
# term and the matrix algebra. It needs CuPy for your CUDA version (for example pip install cupy-cuda12x).
# Without CuPy or a GPU the calculation runs on the CPU and says so; dft.use_gpu tells what ran.
# The first GPU run also compiles the CUDA kernels. Run the GPU examples from this folder.
from pyfock import Basis, DFT, Mol

xyz_file = '../h2o.xyz'
# xyz_file = '../Serotonin.xyz'
# xyz_file = '../Decane_C10H22.xyz'

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'
# basis_name = '6-31G'

xc = 'PBE'
# xc = 'LDA'
# xc = 'R2SCAN'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4, use_gpu=True)
energy, dmat = dft.scf()

print('Ran on the GPU:', dft.use_gpu)
print('Total energy (Ha):', energy)
print('Converged:', dft.converged, 'after', dft.niter, 'iterations')
