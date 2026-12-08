"""Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Legacy numgrid XC grid (grids_scheme = "numgrid", compact preset), otherwise production settings.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.grids_scheme = "numgrid"
dft.scf()
