"""Hydroxyl radical: B3LYP DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized hybrid functional. An odd number of electrons without a multiplicity is a doublet.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="oh.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="B3LYP", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()
