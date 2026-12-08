"""Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

DF_algo 12 with no stored three-center integrals (max_memory_ints3c2e = 0: direct).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.max_memory_ints3c2e = 0
dft.scf()
