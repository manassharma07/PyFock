"""Geometry optimization with Skala through PyFock's ASE calculator.

Skala has analytical nuclear gradients in PyFock (grid response included), so any ASE optimizer drives it.
run_in_process=True runs every step in this process, so the Skala model stays loaded between steps; that
is several times faster than the default, a fresh subprocess per step, which is more robust for long
unattended runs.

Needs:  pip install "pyfock[ase,skala]"
"""

from ase import Atoms
from ase.optimize import LBFGSLineSearch

from pyfock import PyFockCalculator

# Water, started well off equilibrium so the optimizer has something to do.
water = Atoms('OHH', positions=[[0.000, 0.000, 0.150],
                                [0.000, 0.850, -0.500],
                                [0.000, -0.850, -0.500]])

water.calc = PyFockCalculator(
    functional='skala-1.1',
    basis='def2-SVP',
    auxbasis='def2-universal-jfit',
    dispersion=True,                     # Skala's own D3(BJ)/b3lyp5, as its checkpoint declares
    ncores=4,
    conv_crit=1e-8,
    run_in_process=True,
    directory='ase_skala_optimization',
)

opt = LBFGSLineSearch(water, trajectory='water_skala.traj')
opt.run(fmax=0.02)

print('\nOptimized water with Skala 1.1 + D3, %d steps' % opt.get_number_of_steps())
print('energy      %.8f eV' % water.get_potential_energy())
print('O-H         %.4f A' % water.get_distance(0, 1))
print('H-O-H       %.2f deg' % water.get_angle(1, 0, 2))
print('max force   %.5f eV/A' % abs(water.get_forces()).max())
