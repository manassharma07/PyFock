# Schwarz screening of the three-center integrals of density fitting
#
# The Schwarz inequality |(ij|P)| <= sqrt((ij|ij)) sqrt((P|P)) bounds every three-center integral by
# two cheap diagonal quantities. Integrals whose bound is below a threshold are negligible, and only the
# remaining ones (with i >= j) are computed and stored. In extended molecules most of them are negligible.
import numpy as np

from pyfock import Basis, Integrals, Mol

xyz_file = 'Decane_C10H22.xyz'
# xyz_file = 'h2o.xyz'
# xyz_file = 'Icosane_C20H42.xyz'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
nao, naux = basis.bfs_nao, auxbasis.bfs_nao
threshold = 1e-9

# The diagonal (ij|ij) of the four-center integrals and the Coulomb metric (P|Q)
ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
ints2c2e = Integrals.rys_2c2e_symm(auxbasis)

# 1 for the triplets (i >= j, P) whose bound exceeds the threshold, 0 for the others
significant = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz(ints4c2e_diag, ints2c2e, nao, naux, threshold)
i, j, P = [index.astype(np.uint32) for index in significant.nonzero()]

# Only the significant integrals are computed; the array has a row for every pair i >= j
# (as Integrals.rys_3c2e_tri) and the negligible elements stay zero.
ints3c2e = Integrals.rys_3c2e_tri_schwarz(basis, auxbasis, i, j, P)

print('Three-center integrals (ij|P), all of them: ', nao * nao * naux)
print('                           with i >= j:      ', nao * (nao + 1) // 2 * naux)
print('                           significant:      ', len(i), '(%.1f %% of all)' % (100 * len(i) / (nao * nao * naux)))
print('Array of the integrals with i >= j:', ints3c2e.shape)
