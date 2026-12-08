"""Stannane: LDA (Slater + VWN5) DFT energy with def2-SVP in Cartesian AOs (CAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Tin carries the def2 effective core potential (28 core
electrons).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="snh4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="LDA", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.scf()
