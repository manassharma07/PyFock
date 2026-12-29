"""Oxygen molecule: LDA DFT energy with def2-SVP in Cartesian AOs (CAO).

Spin-polarized LDA (Slater exchange, PW92 correlation); unpaired_electrons=2 is the same as multiplicity=3.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="o2.xyz", unpaired_electrons=2)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc=[1, 12], conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.scf()
