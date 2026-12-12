# Your first DFT calculation with PyFock: the energy of a water molecule
#
# A calculation needs a molecule (Mol), a basis set (Basis) and an auxiliary basis set that fits the
# electron density for the Coulomb term (density fitting). DFT combines them with an
# exchange-correlation functional, and scf() solves the Kohn-Sham equations.
# Run the examples from this folder: they read the xyz files in it.
from pyfock import Basis, DFT, Mol

xyz_file = 'h2o.xyz'
# xyz_file = 'Serotonin.xyz'
# xyz_file = 'Decane_C10H22.xyz'

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'
# basis_name = '6-31G'

xc = 'PBE'
# xc = 'LDA'
# xc = 'R2SCAN'
# More functionals in ex04, hybrid functionals and Hartree-Fock in ex05.

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4)
energy, dmat = dft.scf()

print('Total energy (Ha):', energy)
print('Converged:', dft.converged, 'after', dft.niter, 'iterations')
