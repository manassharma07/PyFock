# Exchange-correlation functionals: by name or by LibXC number
#
# PyFock evaluates these functionals itself:
#   LDA:       'LDA' (= 'SVWN'), 'SPZ', 'SPZMOD', 'SPW', 'SPWMOD'
#   GGA:       'PBE', 'PBESOL', 'RPBE', 'PW91', 'BP86', 'BLYP'
#   meta-GGA:  'SCAN', 'R2SCAN', 'TPSS', 'M06L', 'TASK'
#   hybrids:   'B3LYP', 'B3LYP5', 'PBE0', 'SCAN0', 'R2SCAN0', 'TPSSH' (see ex05)
#   range-separated hybrids: 'CAM-B3LYP', 'LC-BLYP', 'WB97X', 'WB97X-V', 'WB97M-V' (see ex43)
#   with nonlocal correlation: 'VV10', 'RVV10', 'B97M-V', 'SCAN-RVV10' (see ex44)
# A functional can also be given by the LibXC numbers of its exchange and correlation parts. Any other
# LibXC functional is evaluated through pylibxc (pip install pylibxc, or conda install -c conda-forge pylibxc).
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

energies = {}
for xc in ['LDA', 'PBE', 'R2SCAN']:
    dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4)
    energies[xc], dmat = dft.scf()

# PBE again, from the LibXC numbers of PBE exchange (101) and PBE correlation (130)
dft = DFT(mol, basis, auxbasis, xc=[101, 130], ncores=4)
# dft.use_libxc = True    # evaluate it with LibXC instead of PyFock's own implementation
energies['[101, 130]'], dmat = dft.scf()

print()
for xc, energy in energies.items():
    print(f'{xc:12s} {energy:.10f} Ha')
