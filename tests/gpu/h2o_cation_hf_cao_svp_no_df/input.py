"""Water cation: Hartree-Fock energy with def2-SVP in Cartesian AOs (CAO).

Unrestricted Hartree-Fock without density fitting (four-center integrals).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz", charge=1, multiplicity=2)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

dft = DFT(mol, basis, xc="HF", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = False
dft.isDF = False
dft.scf()
