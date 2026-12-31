"""Benzene: CCSD(T) energy with def2-SVP in spherical AOs (SAO).

Density-fitted CCSD(T) on top of RI-HF with the default settings, and the integrals over four virtual orbitals that do not fit
into 0.1 GB evaluated in every iteration.
"""

import os

from pyfock import Basis, CCSD, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="benzene.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

hf = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = True
hf.scf()

cc = CCSD(hf, triples=True)
cc.max_memory = 0.1
cc.run()
