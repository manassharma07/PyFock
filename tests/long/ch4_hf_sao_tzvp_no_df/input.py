"""Methane: Hartree-Fock energy with def2-TZVP in spherical AOs (SAO).

Hartree-Fock without density fitting: Rys four-center integrals, stored (coul_algo 2).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-TZVP")})

dft = DFT(mol, basis, xc="HF", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.isDF = False
dft.scf()
