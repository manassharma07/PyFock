"""Oxygen molecule: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Level shift and damping, which help an oscillating SCF: the energy does not depend on them.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="o2.xyz", multiplicity=3)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.level_shift = 0.2
dft.damping = 0.3
dft.scf()
