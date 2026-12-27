# Hybrid functionals and Hartree-Fock with density-fitted exact exchange (RI-K)
#
# The exact exchange of B3LYP, PBE0 and Hartree-Fock is fitted like the Coulomb term. That needs an
# auxiliary basis set made for exchange as well: def2-universal-jkfit (the J-fitting sets are too small).
# Hartree-Fock without density fitting is in ex07, range-separated hybrids such as CAM-B3LYP and wB97M-V in ex43.
from pyfock import Basis, DFT, Mol

xc = 'B3LYP'
# xc = 'PBE0'
# xc = 'SCAN0'
# xc = 'HF'

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jkfit')})

dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4)
energy, dmat = dft.scf()

print('Total energy (Ha):', energy)
print('Exact-exchange energy (Ha):', dft.Exx_energy)
