# Basis sets: from the built-in library, per element, or your own in the TURBOMOLE format
#
# Basis takes a dictionary from element to basis set; the key 'all' gives every element the same one.
# Basis.load() takes a basis set from the library shipped with PyFock. The basis functions are
# Cartesian (6 d functions per shell); ex06 shows how to use spherical ones (5 d functions).
from pyfock import Basis, Mol

mol = Mol(coordfile='h2o.xyz')

# 1. A built-in basis set for every element
basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'
# basis_name = 'cc-pVDZ'
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
print('Basis functions:', basis.bfs_nao)
print('Primitive Gaussians:', basis.totalnprims)
print('Angular momentum of every shell:', basis.shellsLabel)
print('Atom of every basis function:', basis.bfs_atoms)

# 2. A different basis set for each element (keys: the element symbols in lower case)
basis_per_element = Basis(mol, {'o': Basis.load(atom='O', basis_name='def2-TZVP'),
                                'h': Basis.load(atom='H', basis_name='def2-SVP')})
print('\ndef2-TZVP on O and def2-SVP on H:', basis_per_element.bfs_nao, 'basis functions')

# 3. Your own basis set in the TURBOMOLE format, from a string...
sto3g = '''
*
*
o STO-3G
*
3   s
0.1307093214E+03       0.1543289673E+00
0.2380886605E+02       0.5353281423E+00
0.6443608313E+01       0.4446345422E+00
3   s
0.5033151319E+01      -0.9996722919E-01
0.1169596125E+01       0.3995128261E+00
0.3803889600E+00       0.7001154689E+00
3   p
0.5033151319E+01       0.1559162750E+00
0.1169596125E+01       0.6076837186E+00
0.3803889600E+00       0.3919573931E+00
*
*
h STO-3G
*
3   s
0.3425250914E+01       0.1543289673E+00
0.6239137298E+00       0.5353281423E+00
0.1688554040E+00       0.4446345422E+00
*
'''
basis_from_string = Basis(mol, {'all': sto3g})
print('\nSTO-3G from a string:', basis_from_string.bfs_nao, 'basis functions')

# ...or from a file
basis_from_file = Basis(mol, {'all': Basis.loadfromfile(mol=mol, basis_name='sto-3g.dat')})
print('STO-3G from a file:  ', basis_from_file.bfs_nao, 'basis functions')
