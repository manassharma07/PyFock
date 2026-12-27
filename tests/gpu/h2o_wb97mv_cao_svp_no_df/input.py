"""Water: WB97M-V DFT energy with def2-SVP in Cartesian AOs (CAO).

Meta-GGA. Range-separated hybrid without density fitting (four-center integrals of 1/r and erf(omega
r)/r). VV10 nonlocal correlation on a grid of its own.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="WB97M-V", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = False
dft.isDF = False
dft.scf()
