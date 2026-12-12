# One-electron integrals: overlap, kinetic energy and nuclear attraction
#
# The matrices are over Cartesian basis functions (ex37 converts them to spherical ones). Any block of a
# matrix can be computed on its own with slice=[row_start, row_end, column_start, column_end].
import numpy as np

from pyfock import Basis, Integrals, Mol

xyz_file = 'h2o.xyz'
# xyz_file = 'Ethane.xyz'
# xyz_file = 'Serotonin.xyz'

basis_name = 'def2-SVP'
# basis_name = 'sto-3g'
# basis_name = 'def2-TZVP'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})

S = Integrals.overlap_mat_symm(basis)
T = Integrals.kin_mat_symm(basis)
# The nuclear attraction needs the nuclei, from a Mol object. The basis functions carry their own
# coordinates, so the nuclei may also come from another molecule.
V = Integrals.nuc_mat_symm(basis, mol)

print('Overlap matrix, the first 5 x 5 elements of', S.shape)
print(S[:5, :5])
print('Kinetic energy matrix')
print(T[:5, :5])
print('Nuclear attraction matrix')
print(V[:5, :5])

# A block on its own: rows 2 to 4, columns 3 to 6
V_block = Integrals.nuc_mat_symm(basis, mol, slice=[2, 5, 3, 7])
print('The block equals that of the full matrix:', np.allclose(V_block, V[2:5, 3:7]))
