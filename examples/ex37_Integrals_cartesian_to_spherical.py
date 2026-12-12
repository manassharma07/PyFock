# From Cartesian to spherical basis functions
#
# PyFock computes integrals over Cartesian Gaussians (6 d functions per shell, 10 f, ...). Basis sets such
# as def2 are made for spherical ones (5 d, 7 f, ...). basis.cart2sph_basis() returns the matrix C that
# takes a matrix M from the Cartesian to the spherical basis functions: C M C^T.
from pyfock import Basis, Integrals, Mol

basis_name = 'def2-QZVPD'
# basis_name = 'def2-SVP'
# basis_name = 'cc-pVDZ'

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})

T_cartesian = Integrals.kin_mat_symm(basis)

C = basis.cart2sph_basis()
T_spherical = C @ T_cartesian @ C.T

print('Kinetic energy matrix over Cartesian functions:', T_cartesian.shape)
print('Kinetic energy matrix over spherical functions:', T_spherical.shape)
print(T_spherical[:5, :5])

# The same transformation, done shell block by shell block
print('Shell by shell gives the same matrix:', abs(basis.cart2sph_operator_blockwise(T_cartesian) - T_spherical).max() < 1e-12)
