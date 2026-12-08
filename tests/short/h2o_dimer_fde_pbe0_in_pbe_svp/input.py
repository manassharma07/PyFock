"""Water dimer: frozen-density embedding with a hybrid functional for the active water (PBE0, RI exact
exchange) in a PBE environment, LC94 non-additive kinetic energy, def2-SVP.
"""

import os

from pyfock import Basis, FDE, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_dimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc="PBE0", xc_env="PBE", kedf="LC94", conv_crit=1e-9, ncores=ncores)
fde.save_embedding_potential = False  # do not write the embdpot files
fde.scf()
