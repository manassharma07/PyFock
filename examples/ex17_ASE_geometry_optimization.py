# Geometry optimization with ASE
#
# PyFockCalculator makes PyFock an ASE calculator with analytical forces, so ASE's optimizers, molecular
# dynamics and other tools work with it. By default every step runs in a fresh subprocess and leaves its
# output in a subfolder of `directory`. Needs: pip install "pyfock[ase]"
from ase import Atoms
from ase.optimize import BFGS

from pyfock import PyFockCalculator

water = Atoms('OHH', positions=[[0.000, 0.000, 0.119],
                                [0.000, 0.763, -0.477],
                                [0.000, -0.763, -0.477]])

water.calc = PyFockCalculator(
    functional='PBE',
    # functional='R2SCAN',
    basis='def2-SVP',
    # basis='def2-TZVP',
    auxbasis='def2-universal-jfit',
    ncores=4,
    sao=True,
    # multiplicity=2,                                     # a radical, see ex45
    # dispersion=True, dispersion_kwargs={'xc': 'pbe'},   # D3 correction, needs dftd3 (see ex10)
    directory='ase_water_optimization',
)

opt = BFGS(water, trajectory='water_optimization.traj')
opt.run(fmax=0.02)

print('\nEnergy (eV):', water.get_potential_energy())
print('O-H (A): %.4f   H-O-H (deg): %.2f' % (water.get_distance(0, 1), water.get_angle(1, 0, 2)))
print('HOMO-LUMO gap (eV): %.4f' % water.calc.get_homo_lumo_gap())
