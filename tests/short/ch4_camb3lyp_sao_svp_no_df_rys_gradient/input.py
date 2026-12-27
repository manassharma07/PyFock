"""Methane: CAM-B3LYP DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Range-separated hybrid without density fitting, with Rys quadrature instead of the default integral scheme.
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="CAM-B3LYP", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.scheme_4c2e = "rys"
dft.scf()

gradient = DFT_Grad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
