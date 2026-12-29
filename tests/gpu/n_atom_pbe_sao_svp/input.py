"""Nitrogen atom: PBE DFT energy with def2-SVP in spherical AOs (SAO).

A single atom without a multiplicity gets the one of its ground state, here a quartet.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="n.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()
