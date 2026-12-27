"""Water: WB97M-RV DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Meta-GGA. Range-separated hybrid: RI exact exchange of 1/r
and of erf(omega r)/r. rVV10 nonlocal correlation on a grid of its own.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="WB97M-RV", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()
