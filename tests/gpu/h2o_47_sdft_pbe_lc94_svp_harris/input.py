"""47 water molecules: subsystem DFT with PBE and LC94, def2-SVP, followed by the Harris energy. The
Kohn-Sham matrix of the whole system is large enough for its occupied eigenvalues to be summed without a
diagonalization, starting from the orbitals of the molecules.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_47.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
sdft.harris_step = True
sdft.scf()
