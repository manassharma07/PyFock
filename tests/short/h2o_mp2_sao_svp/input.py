"""Water: MP2 energy with def2-SVP in spherical AOs (SAO).

RI-MP2 on top of RI-HF with the default settings: frozen core, the def2-SVP-rifit auxiliary basis set, and matrix products in
single precision.
"""

import os

from pyfock import Basis, DFT, MP2, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

hf = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = True
hf.scf()

mp2 = MP2(hf)
mp2.run()
