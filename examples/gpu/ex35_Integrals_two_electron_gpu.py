# Three- and two-center electron repulsion integrals on the GPU (the CPU example ex35)
#
# The integrals of density fitting, (ij|P) and the Coulomb metric (P|Q), computed with Rys quadrature on
# the device and returned as CuPy arrays. They need CuPy and an NVIDIA GPU.
import cupy as cp
import numpy as np

from pyfock import Basis, Integrals, Mol

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

ints3c2e = Integrals.rys_3c2e_symm_cupy(basis, auxbasis)
ints2c2e = Integrals.rys_2c2e_symm_cupy(auxbasis)

print('(ij|P):', ints3c2e.shape, '  (P|Q):', ints2c2e.shape)
print('Largest difference to the CPU: (ij|P) %.1e, (P|Q) %.1e' % (
    np.abs(cp.asnumpy(ints3c2e) - Integrals.rys_3c2e_symm(basis, auxbasis)).max(),
    np.abs(cp.asnumpy(ints2c2e) - Integrals.rys_2c2e_symm(auxbasis)).max()))
