"""Water: geometry optimization with ASE's BFGS optimizer and PyFock's analytical forces, PBE/def2-SVP,
spherical AOs; each SCF starts from a density extrapolated from the previous steps.
"""

import os

from ase.io import read
from ase.optimize import BFGS
from ase.units import Hartree

from pyfock import PyFockCalculator

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

water = read("h2o_start.xyz")
water.calc = PyFockCalculator(
    xc="PBE",
    basis="def2-SVP",
    auxbasis="def2-universal-jfit",
    sao=True,
    conv_crit=1e-9,
    ncores=ncores,
    density_guess="extrapolate",  # starting density extrapolated from the previous steps
    directory="ase_run",  # one subdirectory with the PyFock output per step
)
BFGS(water).run(fmax=0.01)

print(f"Final energy (Ha): {water.get_potential_energy() / Hartree:.10f}")
print(f"O-H distances (Angstrom): {water.get_distance(0, 1):.6f} {water.get_distance(0, 2):.6f}")
print(f"H-O-H angle (degree): {water.get_angle(1, 0, 2):.4f}")
for symbol, (x, y, z) in zip(water.get_chemical_symbols(), water.positions):
    print(f"Final position {symbol}: {x:.8f} {y:.8f} {z:.8f}")
