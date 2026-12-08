"""Methane: PBE0 DFT energy with def2-SVP in spherical AOs (SAO).

Hybrid without density fitting: exact exchange from stored four-center integrals.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="PBE0", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.scf()
