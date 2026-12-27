"""PySCF reference for short/h2o_hse06_sao_svp_libxc.

Water: HSE06 DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Functional of LibXC (pylibxc) given by its number, 428.
Screened hybrid: exact exchange at short range only.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O    1.5317501103   0.0059220004  -0.1208800087
H    0.5759680415  -0.0052490004   0.0249660018
H    1.9062491372  -0.0375610027   0.7632180549
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "HSE06"  # HSE06
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
