"""Twenty water molecules: subsystem DFT with PBE and LC94, def2-SVP, one subsystem per molecule,
density fitting.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="water_cluster_20.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, ncores=ncores)
sdft.scf()
