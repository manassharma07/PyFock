"""Hydrogen iodide: CCSD(T) energy with def2-SVP in spherical AOs (SAO).

Iodine carries the def2 effective core potential (28 core electrons). Its 4s, 4p and 4d orbitals are frozen.
"""

import os

from pyfock import Basis, CCSD, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="hi.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

hf = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = True
hf.scf()

cc = CCSD(hf, triples=True)
cc.conv_crit = 1.0e-9
cc.run()
