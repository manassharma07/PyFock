"""A chain of four water molecules: LDA (Slater + modified PZ81) DFT energy with def2-SVP in spherical
AOs (SAO).

Four water molecules 5 A apart: DF_algo 12 treats the distant three-center integrals by multipole
expansions.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_chain.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="SPZMOD", conv_crit=1.0e-9, save_ao_values=True, ncores=ncores)
dft.sao = True
dft.XC_algo = 2
dft.DF_algo = 12
dft.strict_schwarz = False
dft.scf()
