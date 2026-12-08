"""Water dimer: frozen-density embedding with PBE and LC94, def2-SVP. Water 1 is the active subsystem;
water 2 keeps the density of the isolated molecule (no freeze-and-thaw).
"""

import os

from pyfock import Basis, FDE, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_dimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

fde = FDE(
    mol, basis, active_atoms=[0, 1, 2], xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores
)
fde.save_embedding_potential = False  # do not write the embdpot files
fde.scf()
