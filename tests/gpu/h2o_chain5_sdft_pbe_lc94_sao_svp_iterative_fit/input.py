"""A chain of five water molecules: subsystem DFT with PBE and LC94, def2-SVP in spherical AOs. The
density-fitting equations are solved iteratively (fit_solver = "iterative", for large systems) and,
for comparison, directly.
"""

import os

from pyfock import Basis, Mol, sDFT

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o_chain5.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})

energies = {}
for fit_solver in ("iterative", "direct"):
    sdft = sDFT(mol, basis, xc="PBE", kedf="LC94", conv_crit=1e-9, use_gpu=True, ncores=ncores)
    sdft.sao = True
    sdft.fit_solver = fit_solver
    energies[fit_solver], density_matrices = sdft.scf()

print(f"Total energy, iterative fit (Ha): {energies['iterative']:.10f}")
print(f"Total energy, direct fit (Ha): {energies['direct']:.10f}")
print(f"Iterative minus direct fit (Ha): {energies['iterative'] - energies['direct']:.3e}")
