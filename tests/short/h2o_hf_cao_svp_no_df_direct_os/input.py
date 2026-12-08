"""Water: Hartree-Fock energy with def2-SVP in Cartesian AOs (CAO).

Hartree-Fock without density fitting: direct SCF with Obara-Saika four-center integrals.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="HF", conv_crit=1.0e-9, ncores=ncores)
dft.sao = False
dft.isDF = False
dft.direct_scf = True
dft.rys = False
dft.scf()
