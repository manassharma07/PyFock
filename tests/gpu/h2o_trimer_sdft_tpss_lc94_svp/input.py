"""Three water molecules: subsystem DFT with the TPSS meta-GGA for the subsystems, PBE for the non-
additive exchange-correlation, LC94, def2-SVP.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_trimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="TPSS", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
sdft.scf()
