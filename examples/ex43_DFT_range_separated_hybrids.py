# Range-separated hybrid functionals: CAM-B3LYP, the wB97 family, LC-BLYP
#
# These functionals use more exact exchange between distant electrons than between close ones: 1/r is split into
# a short-range and a long-range part, erf(omega r)/r. PyFock fits both exchange matrices, which needs the
# auxiliary basis def2-universal-jkfit (the default for hybrids, so no auxiliary basis is given here).
# wB97M-V and wB97X-V contain the VV10 nonlocal correlation as well (see ex44).
from pyfock import Basis, DFT, DFT_Grad, Mol

xc = 'wB97M-V'
# xc = 'wB97X-V'
# xc = 'wB97X'
# xc = 'CAM-B3LYP'
# xc = 'LC-BLYP'
# xc = [428]    # HSE06 through LibXC (pip install pylibxc2), like any other range-separated hybrid of LibXC with erf

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc=xc, ncores=4)
dft.sao = True
# dft.isDF = False    # four-center integrals instead of density fitting
energy, dmat = dft.scf()

# analytical nuclear gradient, all terms included
gradient = DFT_Grad(dft).calculate()['gradient']

short, long, omega = dft.exx_coef, dft.exx_coef + dft.exx_coef_lr, dft.exx_omega
print(f'\nExact exchange: {100*short:.1f} % at short range, {100*long:.1f} % at long range, omega = {omega} 1/Bohr')
print('Total energy (Ha):', energy)
print('Exact-exchange energy (Ha):', dft.Exx_energy)
print('Gradient (Ha/Bohr):')
print(gradient)
