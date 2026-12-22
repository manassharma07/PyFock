"""Three water molecules: subsystem DFT with PBE and LC94, def2-SVP, followed by the Harris energy: the
Kohn-Sham energy functional of the whole system evaluated once on the subsystem densities.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_trimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
sdft.harris_step = True
sdft.scf()
