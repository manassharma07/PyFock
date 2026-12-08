"""Water dimer: subsystem DFT with PBE and LC94; each subsystem is expanded in the def2-SVP functions
of all atoms (supermolecular basis).
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_dimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(
    mol, basis, basis_expansion="supermolecular", xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores
)
sdft.scf()
