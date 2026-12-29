"""Nitric oxide: PW91 DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized PW91.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="no.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc=[109, 134], conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()
