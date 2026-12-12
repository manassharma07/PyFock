"""Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

No density fitting: direct SCF, the Rys four-center integrals evaluated in every iteration.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.direct_scf = True
dft.scf()
