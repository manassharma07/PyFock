"""Water: PBE DFT energy with def2-SVP in Cartesian AOs (CAO).

GPU XC_algo 4 with a GGA and DF_algo 11.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.XC_algo = 4
dft.DF_algo = 11
dft.scf()
