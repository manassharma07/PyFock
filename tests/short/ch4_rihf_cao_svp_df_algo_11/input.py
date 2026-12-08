"""Methane: Hartree-Fock energy with def2-SVP in Cartesian AOs (CAO).

RI-HF: density-fitted Coulomb and exchange with DF_algo 11.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-9, ncores=ncores)
dft.sao = False
dft.DF_algo = 11
dft.strict_schwarz = False
dft.scf()
