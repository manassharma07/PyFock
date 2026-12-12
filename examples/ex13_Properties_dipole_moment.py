# Dipole moment from the converged density
#
# The dipole moment is the nuclear part, sum_A Z_A R_A, minus the electronic part, sum_ij D_ij <i|r|j>,
# computed from the dipole integrals of the basis functions and the density matrix of the SCF.
import numpy as np

from pyfock import Basis, DFT, Integrals, Mol

xyz_file = 'h2o.xyz'
# xyz_file = 'Serotonin.xyz'

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

dipole_integrals = Integrals.dipole_moment_mat_symm(basis)   # x, y and z: shape (3, n, n)
dipole = mol.get_dipole_moment(dipole_integrals, dmat)

au_to_debye = 2.541746
print('Dipole moment (a.u.):', dipole)
print('Dipole moment (Debye):', dipole * au_to_debye)
print('|mu| = %.4f Debye' % (np.linalg.norm(dipole) * au_to_debye))
