"""Iodine: PBE0 DFT energy with def2-TZVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Hybrid; both iodine atoms carry the def2 effective core
potential.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="i2.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-TZVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE0", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.scf()
