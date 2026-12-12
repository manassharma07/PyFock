# Two-electron integrals: four-, three- and two-center electron repulsion integrals
#
#   (ij|kl)  four-center, of the basis functions: Hartree-Fock and DFT without density fitting
#   (ij|P)   three-center, with the auxiliary functions P: density fitting
#   (P|Q)    two-center, of the auxiliary functions: the Coulomb metric of density fitting
#
# Three methods give the same integrals: the explicit formulas of Taketa, Huzinaga and O-ohata (conv_,
# slow), Rys quadrature (rys_, fast) and Obara-Saika (os_, four-center only). The arrays are over
# Cartesian basis functions and take slice= like the one-electron integrals (ex34).
import numpy as np

from pyfock import Basis, Integrals, Mol

basis_name = 'def2-SVP'
# basis_name = '6-31G'
# basis_name = 'sto-3g'

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
print('Basis functions:', basis.bfs_nao, '  auxiliary functions:', auxbasis.bfs_nao)

# Four-center integrals (ij|kl)
eri_conv = Integrals.conv_4c2e_symm(basis)
eri_rys = Integrals.rys_4c2e_symm(basis)
eri_os = Integrals.os_4c2e_symm(basis)
print('\n(ij|kl):', eri_rys.shape)
print('largest difference conventional - Rys: %.1e, Obara-Saika - Rys: %.1e'
      % (abs(eri_conv - eri_rys).max(), abs(eri_os - eri_rys).max()))

# Three-center integrals (ij|P), and only the unique pairs i >= j (half the memory)
ints3c2e_conv = Integrals.conv_3c2e_symm(basis, auxbasis)
ints3c2e = Integrals.rys_3c2e_symm(basis, auxbasis)
ints3c2e_unique = Integrals.rys_3c2e_tri(basis, auxbasis)
i, j = np.tril_indices(basis.bfs_nao)
print('\n(ij|P):', ints3c2e.shape, ' unique pairs:', ints3c2e_unique.shape)
print('largest difference conventional - Rys: %.1e' % abs(ints3c2e_conv - ints3c2e).max())
print('unique pairs equal the full array:', np.allclose(ints3c2e_unique, ints3c2e[i, j]))

# Two-center integrals (P|Q)
ints2c2e_conv = Integrals.conv_2c2e_symm(auxbasis)
ints2c2e = Integrals.rys_2c2e_symm(auxbasis)
print('\n(P|Q):', ints2c2e.shape)
print('largest difference conventional - Rys: %.1e' % abs(ints2c2e_conv - ints2c2e).max())

# A block on its own: slice=[i_start, i_end, j_start, j_end, k_start, k_end, l_start, l_end]
eri_block = Integrals.rys_4c2e_symm(basis, slice=[2, 4, 1, 4, 5, 7, 5, 7])
print('\nThe block equals that of the full array:', np.allclose(eri_block, eri_rys[2:4, 1:4, 5:7, 5:7]))
