"""Hydroxide next to water (charge -1): subsystem DFT with PBE and LC94, def2-SVP, the two subsystems
and their charges given explicitly.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="oh_h2o.xyz", charge=-1)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(
    mol, basis, subsystems=[[0, 1], [2, 3, 4]], charges=[-1, 0], xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores
)
sdft.scf()
