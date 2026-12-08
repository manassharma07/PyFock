"""PySCF reference for short/h2o_dimer_pbe_sao_svp_counterpoise.

Water dimer, counterpoise-corrected PBE/def2-SVP interaction energy, spherical AOs, density fitting with
def2-universal-jfit, grid level 3. X- marks a ghost atom.
"""
from pyscf import dft, gto

WATER1 = ["O -1.551007 0.114520 0.000000", "H -1.934259 0.988994 0.000000", "H -0.599677 0.040712 0.000000"]
WATER2 = ["O 1.350625 -0.111469 0.000000", "H 1.680398 -0.373741 -0.758561", "H 1.680398 -0.373741 0.758561"]


def energy(atoms):
    mol = gto.M(atom="; ".join(atoms), basis="def2-SVP", cart=False, verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
    mf.xc = "101,130"  # PBE
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    return mf.kernel()


dimer = energy(WATER1 + WATER2)
water1 = energy(WATER1 + ["X-" + atom for atom in WATER2])
water2 = energy(["X-" + atom for atom in WATER1] + WATER2)
print(f"Dimer energy (Ha) = {dimer:.10f}")
print(f"Water 1 in the dimer basis (Ha) = {water1:.10f}")
print(f"Water 2 in the dimer basis (Ha) = {water2:.10f}")
print(f"Counterpoise-corrected interaction energy (Ha) = {dimer - water1 - water2:.10f}")
