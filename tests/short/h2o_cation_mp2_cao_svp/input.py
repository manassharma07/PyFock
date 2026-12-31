"""Water cation: spin-polarized MP2 energy with def2-SVP in Cartesian AOs (CAO).

RI-MP2 with the orbitals of both spins of an unrestricted RI-HF calculation; all electrons are correlated, in double precision.
"""

import os

from pyfock import Basis, DFT, MP2, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz", charge=1, multiplicity=2)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

hf = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = False
hf.scf()

mp2 = MP2(hf, frozen_core=False)
mp2.precision = "double"
mp2.run()
