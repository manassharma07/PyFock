# Dispersion from the electron density: the nonlocal correlation VV10 and rVV10
#
# Semilocal functionals miss most of the dispersion energy. VV10 and rVV10 add it as a double integral over the density,
# without empirical atomic parameters. The interaction energy of the water dimer with and without this term:
from pyfock import Basis, DFT, Mol

functionals = ['SCAN', 'SCAN-rVV10']
# functionals = ['B97M-V', 'B97M-rV', 'VV10', 'r2SCAN-rVV10', 'wB97M-V', 'wB97X-V']

energies = {}
for xc in functionals:
    for name in ['h2o_dimer', 'h2o_dimer_water1', 'h2o_dimer_water2']:
        mol = Mol(coordfile=name + '.xyz')
        basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
        dft = DFT(mol, basis, xc=xc, ncores=4)
        dft.sao = True
        # dft.nlc_grids_level = 2    # finer grid for the nonlocal term (default: 1)
        energies[xc, name], dmat = dft.scf()
        print('Nonlocal correlation energy (Ha):', dft.NLC_energy)

print('\nInteraction energy of the water dimer, def2-TZVP, no counterpoise correction')
for xc in functionals:
    dimer, water1, water2 = (energies[xc, name] for name in ['h2o_dimer', 'h2o_dimer_water1', 'h2o_dimer_water2'])
    print(f'{xc:12s} {(dimer - water1 - water2) * 627.5095:8.3f} kcal/mol')
