"""Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Production settings, all defaults. Finer grid: level 5.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, gridsLevel=5, ncores=ncores)
dft.sao = True
dft.scf()
