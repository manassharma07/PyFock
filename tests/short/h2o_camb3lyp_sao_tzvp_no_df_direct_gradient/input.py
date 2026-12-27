"""Water: CAM-B3LYP DFT analytical gradient with def2-TZVP in spherical AOs (SAO).

Range-separated hybrid without density fitting: four-center integrals up to f functions, evaluated in every
iteration (direct SCF).
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-TZVP")})

dft = DFT(mol, basis, xc="CAM-B3LYP", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.direct_scf = True
dft.scf()

gradient = DFT_Grad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
