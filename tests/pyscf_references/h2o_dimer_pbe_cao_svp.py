"""PySCF reference for short/h2o_dimer_fde_pbe_lc94_svp_harris, gpu/h2o_dimer_fde_pbe_lc94_svp_harris.

Water dimer: Kohn-Sham PBE/def2-SVP of the whole dimer in Cartesian AOs, density fitting with
def2-universal-jfit, grid level 3.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   -1.551007   0.114520   0.000000
H   -1.934259   0.988994   0.000000
H   -0.599677   0.040712   0.000000
O    1.350625  -0.111469   0.000000
H    1.680398  -0.373741  -0.758561
H    1.680398  -0.373741   0.758561
""",
    basis="def2-SVP",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
