"""PySCF reference for short/h2o_trimer_sdft_pbe_lc94_svp_harris.

Three water molecules: the Harris energy (PBE, def2-SVP, Cartesian AOs) of the converged densities of
subsystem DFT. The density matrix comes from PyFock (PySCF has no subsystem DFT with LC94); everything
that the Harris step does with it is repeated here with PySCF's integrals, PySCF's grid and SciPy's
eigenvalue solver: E_KS[D] + 2 sum_occ eps_i - tr(D F[D]), with the density-fitted Coulomb term.
"""
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import dft, gto

from pyfock import Basis, Mol, sDFT

xyz = Path(__file__).resolve().parents[1] / "short" / "h2o_trimer_sdft_pbe_lc94_svp_harris" / "h2o_trimer.xyz"

# ---- the densities of the subsystems
fmol = Mol(coordfile=str(xyz))
fbasis = Basis(fmol, {"all": Basis.load(mol=fmol, basis_name="def2-SVP")})
sdft = sDFT(fmol, fbasis, xc="PBE", kedf="LC94", conv_crit=1e-9, ncores=4)
sdft.verbose = False
sdft.scf()

# ---- the same basis functions in PySCF: the order of the Cartesian components, every function normalized
mol = gto.M(atom=str(xyz), basis="def2-SVP", cart=True, verbose=0)
powers = {0: ["s"], 1: ["x", "y", "z"], 2: ["xx", "xy", "xz", "yy", "yz", "zz"]}
order = []
first = 0
while first < fbasis.bfs_nao:
    l = sum(fbasis.bfs_lmn[first])
    n = (l + 1) * (l + 2) // 2
    position = {tuple(fbasis.bfs_lmn[i]): i for i in range(first, first + n)}
    order += [position[(p.count("x"), p.count("y"), p.count("z"))] for p in powers[l]]
    first += n
S = mol.intor("int1e_ovlp")
norm = 1.0 / np.sqrt(np.diag(S))
D = sdft.total_density_matrix()[np.ix_(order, order)] * np.outer(norm, norm)

# ---- Kohn-Sham matrix and energy of that density
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "PBE"
mf.grids.level = 3
h = mf.get_hcore()
veff = mf.get_veff(mol, D)
F = h + veff
E_functional = mf.energy_tot(D, h, veff)
eps = scipy.linalg.eigh(F, S, eigvals_only=True)
harris = E_functional + 2.0 * eps[: mol.nelectron // 2].sum() - np.sum(D * F)
print(f"Electrons              = {np.sum(D * S):.8f}")
print(f"E_KS[D] (Ha)           = {E_functional:.10f}")
print(f"Harris energy (Ha)     = {harris:.10f}")
