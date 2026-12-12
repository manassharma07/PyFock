# XC integration grids built on the GPU (the CPU example ex09)
#
# Grids(..., use_gpu=True) builds the default 'treutler' grid on the device: the same points, atom
# indices and order as the CPU build, the weights equal to about 1e-13, and about 6 times faster from
# around 30 atoms on. grids.use_gpu tells where it was built (without CuPy it falls back to the CPU).
# A DFT calculation with use_gpu=True builds its grid on the GPU as well, unless grids_options says no.
from pyfock import Basis, DFT, Grids, Mol

mol = Mol(coordfile='../Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

grids_gpu = Grids(mol, level=3, ncores=4, use_gpu=True)
grids_cpu = Grids(mol, level=3, ncores=4)
print('Grid built on the GPU:', grids_gpu.use_gpu)
print('Points:', grids_gpu.size, '(GPU)', grids_cpu.size, '(CPU)')
print('Largest difference of the weights: %.1e' % abs(grids_gpu.weights - grids_cpu.weights).max())

# DFT on the GPU, with the grid built on the CPU
dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, use_gpu=True)
dft.grids_options = {'use_gpu': False}
energy, dmat = dft.scf()
print('Energy (Ha):', energy)
