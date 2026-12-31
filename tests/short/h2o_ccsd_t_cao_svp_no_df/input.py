"""Water: CCSD(T) energy with def2-SVP in Cartesian AOs (CAO).

Hartree-Fock with exact four-center integrals, then density-fitted CCSD(T) for all electrons in double precision, with the
triples algorithm that needs less memory.
"""

import os

from pyfock import Basis, CCSD, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

hf = DFT(mol, basis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = False
hf.isDF = False
hf.scf()

cc = CCSD(hf, triples=True, frozen_core=False)
cc.conv_crit = 1.0e-9
cc.precision = "double"
cc.triples_algo = "ijk"
cc.run()
