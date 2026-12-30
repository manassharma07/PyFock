"""Water: PBE DFT with def2-SVP in spherical AOs (SAO); Mulliken, Löwdin and Bader charges.

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 and DF_algo 12, all defaults.
"""

import os

from pyfock import Basis, Charges, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
energy, dmat = dft.scf()

Charges.mulliken(mol, basis, dmat)
Charges.lowdin(mol, basis, dmat, ncores=ncores)
Charges.bader(mol, basis, dmat, ncores=ncores)
