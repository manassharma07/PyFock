"""Twenty water molecules: PBE DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Large enough for the multipole far field of DF_algo 12 to
matter, in the SCF and the gradient.
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="water_cluster_20.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
dft.scf()

gradient = DFT_Grad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
