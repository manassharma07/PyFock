# One-electron integrals on the GPU (the CPU example ex34)
#
# The *_cupy functions compute the same matrices as their CPU counterparts and return CuPy arrays in GPU
# memory; cupy.asnumpy() copies them to the host. They need CuPy and an NVIDIA GPU.
import cupy as cp
import numpy as np

from pyfock import Basis, Integrals, Mol

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

S = Integrals.overlap_mat_symm_cupy(basis)
T = Integrals.kin_mat_symm_cupy(basis)
V = Integrals.nuc_mat_symm_cupy(basis, mol)
dipole = Integrals.dipole_moment_mat_symm_cupy(basis)

print('Overlap', S.shape, type(S))
print('Largest difference to the CPU: overlap %.1e, kinetic %.1e, nuclear %.1e, dipole %.1e' % (
    np.abs(cp.asnumpy(S) - Integrals.overlap_mat_symm(basis)).max(),
    np.abs(cp.asnumpy(T) - Integrals.kin_mat_symm(basis)).max(),
    np.abs(cp.asnumpy(V) - Integrals.nuc_mat_symm(basis, mol)).max(),
    np.abs(cp.asnumpy(dipole) - Integrals.dipole_moment_mat_symm(basis)).max()))
