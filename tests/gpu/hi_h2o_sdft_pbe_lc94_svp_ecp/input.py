"""Hydrogen iodide and water: subsystem DFT with PBE and LC94, def2-SVP; iodine carries the def2
effective core potential.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="hi_h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
sdft.scf()
