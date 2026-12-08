"""Methane: LDA (Slater + modified PZ81) DFT energy with def2-SVP in spherical AOs (SAO).

No density fitting: direct SCF with Obara-Saika four-center integrals.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="SPZMOD", conv_crit=1.0e-9, save_ao_values=True, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.rys = False
dft.direct_scf = True
dft.coul_algo = 1
dft.XC_algo = 2
dft.scf()
