"""Oxygen molecule: spin-polarized PBE/def2-SVP energy and forces with the ASE calculator.

The initial magnetic moments request a spin-polarized calculation, in which the SCF finds the total moment.
"""

import os

from ase.io import read
from ase.units import Bohr, Hartree

from pyfock import PyFockCalculator

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

o2 = read("o2.xyz")
o2.set_initial_magnetic_moments([1.0, 1.0])
o2.calc = PyFockCalculator(
    xc="PBE",
    basis="def2-SVP",
    auxbasis="def2-universal-jfit",
    sao=True,
    conv_crit=1e-9,
    ncores=ncores,
    use_gpu=True,
    directory="ase_run",
)

force = o2.get_forces()[1, 2] / Hartree * Bohr

print(f"Energy (Ha): {o2.calc.pyfock_results['total_energy_au']:.10f}")
print(f"Force on atom 2 along z (Ha/Bohr): {force:.8f}")
print(f"Unpaired electrons: {o2.get_magnetic_moment():.4f}")
print(f"Spin population of atom 1: {o2.get_magnetic_moments()[0]:.6f}")
