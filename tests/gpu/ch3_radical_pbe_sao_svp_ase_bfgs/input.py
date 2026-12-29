"""Methyl radical: geometry optimization with ASE's BFGS optimizer and PyFock's analytical forces, spin-polarized
PBE/def2-SVP in spherical AOs. The multiplicity is fixed along the optimization.
"""

import os

from ase.io import read
from ase.optimize import BFGS

from pyfock import PyFockCalculator

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

methyl = read("ch3_start.xyz")
methyl.calc = PyFockCalculator(
    xc="PBE",
    basis="def2-SVP",
    auxbasis="def2-universal-jfit",
    multiplicity=2,
    sao=True,
    conv_crit=1e-9,
    ncores=ncores,
    use_gpu=True,
    directory="ase_run",  # one subdirectory with the PyFock output per step
)
BFGS(methyl).run(fmax=0.01)

print(f"Final energy (Ha): {methyl.calc.pyfock_results['total_energy_au']:.10f}")
print(f"C-H distances (Angstrom): {methyl.get_distance(0, 1):.6f} {methyl.get_distance(0, 2):.6f}")
print(f"Unpaired electrons: {methyl.get_magnetic_moment():.4f}")
print(f"Spin population of C: {methyl.get_magnetic_moments()[0]:.6f}")
for symbol, (x, y, z) in zip(methyl.get_chemical_symbols(), methyl.positions):
    print(f"Final position {symbol}: {x:.8f} {y:.8f} {z:.8f}")
