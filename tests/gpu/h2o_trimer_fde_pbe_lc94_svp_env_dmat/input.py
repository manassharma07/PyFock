"""Three water molecules: frozen-density embedding of water 1 (PBE, LC94, def2-SVP) in an environment
density computed beforehand: subsystem DFT of waters 2 and 3 on their own.
"""

import os

from pyfock import Basis, FDE, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_trimer.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

# the environment: waters 2 and 3, subsystem DFT without water 1
mol_env = Mol(atoms=mol.atoms[3:])
basis_env = Basis(mol_env, {"all": Basis.load(mol=mol_env, basis_name="def2-SVP")})
env = sDFT(mol_env, basis_env, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
env.scf()

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
fde.env_dmat = env.total_density_matrix()  # the environment density is given, not computed
fde.save_embedding_potential = False  # do not write the embdpot files
energy, dmat_active = fde.scf()

# the FDE energy lacks the non-additive kinetic energy between the two environment molecules
energy_total = energy + env.energies["kinetic_nonadditive"]
print(f"Total energy with the environment's own non-additive kinetic energy (Ha): {energy_total:.10f}")
