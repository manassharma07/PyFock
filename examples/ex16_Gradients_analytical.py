# Analytical nuclear gradients (forces), checked against finite differences
#
# DFT_Grad differentiates the energy of a converged SCF analytically: LDA, GGA, meta-GGA and hybrid
# functionals and Hartree-Fock, with or without density fitting, with ECPs. DFT_NumGrad instead repeats
# the SCF at displaced geometries (6 per atom): slow, for checks on small molecules only.
import numpy as np

from pyfock import Basis, DFT, DFT_Grad, DFT_NumGrad, Mol

xc = 'PBE'
# xc = 'LDA'
# xc = 'R2SCAN'

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4)
dft.conv_crit = 1e-9      # a tight convergence for a clean comparison with finite differences
dft.scf()

analytical = DFT_Grad(dft).calculate()
numerical = DFT_NumGrad(dft, step_size=1.0e-3, step_unit='bohr', method='central').calculate()

print('Total energy (Ha):', analytical['energy'])
print('Forces (Ha/Bohr):')
print(np.array2string(analytical['forces'], precision=8, suppress_small=False))
print('Largest difference to finite differences (Ha/Bohr): %.2e' % np.abs(analytical['forces'] - numerical['forces']).max())
