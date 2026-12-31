"""Water: CCSD(T) energy with def2-TZVP in spherical AOs (SAO) and frozen natural orbitals.

The natural orbitals of the MP2 density with an occupation below 3e-5 are left out, and the MP2 energy that they contribute is
added to the result.
"""

import os

from pyfock import Basis, CCSD, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-TZVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

hf = DFT(mol, basis, auxbasis, xc="HF", conv_crit=1.0e-10, ncores=ncores)
hf.sao = True
hf.scf()

cc = CCSD(hf, triples=True)
cc.conv_crit = 1.0e-9
cc.fno_threshold = 3.0e-5
cc.run()
