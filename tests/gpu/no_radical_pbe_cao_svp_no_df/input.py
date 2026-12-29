"""Nitric oxide: PBE DFT energy with def2-SVP in Cartesian AOs (CAO).

Spin-polarized PBE without density fitting.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="no.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.isDF = False
dft.scf()
