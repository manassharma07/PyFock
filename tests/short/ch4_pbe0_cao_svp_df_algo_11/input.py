"""Methane: PBE0 DFT energy with def2-SVP in Cartesian AOs (CAO).

Native PBE0 with RI exact exchange (DF_algo 11).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE0", conv_crit=1.0e-9, save_ao_values=True, ncores=ncores)
dft.sao = False
dft.DF_algo = 11
dft.strict_schwarz = False
dft.scf()
