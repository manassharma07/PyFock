"""Hydroxide anion: PBE DFT energy with def2-SVPD in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Charge -1, diffuse basis.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="oh.xyz", charge=-1)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVPD")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.scf()
