"""Water: central finite-difference gradient (DFT_NumGrad, 18 extra SCFs) compared with the analytical
gradient, PBE/def2-SVP in spherical AOs with the production settings.
"""

import os

import numpy as np

from pyfock import Basis, DFT, DFT_Grad, DFT_NumGrad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1e-10, ncores=ncores)
dft.sao = True
dft.scf()

analytical = DFT_Grad(dft).calculate()["gradient"]
numerical = DFT_NumGrad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, numerical), start=1):
    print(f"Numerical gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
print(f"Largest difference to the analytical gradient (Ha/Bohr): {np.abs(numerical - analytical).max():.3e}")
