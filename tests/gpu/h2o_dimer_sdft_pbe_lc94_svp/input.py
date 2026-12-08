"""Water dimer: subsystem DFT with PBE and the LC94 non-additive kinetic-energy functional, def2-SVP,
one subsystem per water molecule (found automatically), density fitting.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_dimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
sdft.scf()
