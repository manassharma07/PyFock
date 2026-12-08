"""Water: LDA (Slater + VWN5) DFT energy with def2-SVP in Cartesian AOs (CAO).

GPU XC_algo 3 with DF_algo 11 and no stored three-center integrals.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="LDA", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.XC_algo = 3
dft.DF_algo = 11
dft.max_memory_ints3c2e = 0
dft.scf()
