# Cartesian or spherical basis functions
#
# PyFock uses Cartesian basis functions by default (6 d functions per shell, 10 f, ...). Basis sets such
# as def2 are made for spherical ones (5 d, 7 f, ...), which most other programs use by default:
# dft.sao = True switches to them. The two give slightly different energies, so set it when you
# compare with results of other programs.
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

energies = {}
for sao in [False, True]:
    dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
    dft.sao = sao
    energies[sao], dmat = dft.scf()

print('\nCartesian:', basis.bfs_nao, 'basis functions, energy', energies[False], 'Ha')
print('Spherical:', basis.cart2sph_basis().shape[0], 'basis functions, energy', energies[True], 'Ha')
