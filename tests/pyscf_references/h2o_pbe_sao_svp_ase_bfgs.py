"""PySCF reference for short/h2o_pbe_sao_svp_ase_bfgs.

Water at the optimized geometry of the reference output, PBE/def2-SVP, spherical AOs, density fitting
with def2-universal-jfit, grid level 3.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O -0.00000000 0.01765906 0.13165073
H 0.00000000 0.76879810 -0.48940475
H 0.00000000 -0.74646813 -0.47330746
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
print(f"Total energy (Ha) = {mf.kernel():.10f}")
