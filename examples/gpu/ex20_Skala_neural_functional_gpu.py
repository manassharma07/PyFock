"""Skala, the neural exchange-correlation functional, on the GPU (the CPU example ex20).

use_gpu=True runs the whole SCF on the GPU, Skala included, and is the fastest way to use it.
skala_gpu=True is the lighter alternative: it moves only the neural functional to the device and leaves
the rest of the SCF on the CPU. Both need a CUDA build of PyTorch, and use_gpu also needs CuPy.

Needs:  pip install "pyfock[skala]"
"""

from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True, ncores=4, use_gpu=True)
# dft = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True, ncores=4, skala_gpu=True)
dft.conv_crit = 1e-8

energy, dmat = dft.scf()
forces = DFT_Grad(dft).calculate()['forces']   # on the GPU as well, D3 included

print('\nRan on the GPU:', dft.use_gpu)
print('Energy (Skala + D3) = %.8f Ha' % energy)
print('forces (Ha/Bohr):')
print(forces)
