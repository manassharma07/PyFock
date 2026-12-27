"""Dispersion from the electron density on the GPU: the nonlocal correlation VV10 and rVV10.

The CPU example ex44 with use_gpu=True: the double integral over all pairs of grid points runs on the device.

On Windows set CUPY_ACCELERATORS= (empty) in the shell first if CuPy cannot find cl.exe.
"""
from pyfock import Basis, DFT, Mol

functionals = ['SCAN', 'SCAN-rVV10']
# functionals = ['B97M-V', 'B97M-rV', 'VV10', 'r2SCAN-rVV10', 'wB97M-V', 'wB97X-V']

energies = {}
for xc in functionals:
    for name in ['h2o_dimer', 'h2o_dimer_water1', 'h2o_dimer_water2']:
        mol = Mol(coordfile='../' + name + '.xyz')
        basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
        dft = DFT(mol, basis, xc=xc, ncores=4, use_gpu=True)
        dft.sao = True
        # dft.nlc_grids_level = 2    # finer grid for the nonlocal term (default: 1)
        energies[xc, name], dmat = dft.scf()
        print('Nonlocal correlation energy (Ha):', dft.NLC_energy)

print('\nInteraction energy of the water dimer, def2-TZVP, no counterpoise correction')
for xc in functionals:
    dimer, water1, water2 = (energies[xc, name] for name in ['h2o_dimer', 'h2o_dimer_water1', 'h2o_dimer_water2'])
    print(f'{xc:12s} {(dimer - water1 - water2) * 627.5095:8.3f} kcal/mol')
