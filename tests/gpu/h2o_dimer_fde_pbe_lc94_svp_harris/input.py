"""Water dimer: frozen-density embedding with freeze-and-thaw cycles, PBE and LC94, def2-SVP, followed
by the Harris energy: the Kohn-Sham energy functional of the whole dimer evaluated once on the final
subsystem densities.
"""

import os

from pyfock import Basis, FDE, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_dimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

fde = FDE(
    mol, basis, active_atoms=[0, 1, 2], xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores
)
fde.fat_cycles = 20  # freeze-and-thaw: the environment is relaxed as well
fde.fat_conv_crit = 1e-9
fde.harris_step = True
fde.save_embedding_potential = False  # do not write the embdpot files
fde.scf()
