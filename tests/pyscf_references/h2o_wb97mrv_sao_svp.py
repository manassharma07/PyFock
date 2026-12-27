"""PySCF reference for short/h2o_wb97mrv_sao_svp, gpu/h2o_wb97mrv_sao_svp.

Water: WB97M-RV DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Meta-GGA. Range-separated hybrid: RI exact exchange of 1/r
and of erf(omega r)/r. rVV10 nonlocal correlation on a grid of its own. The rVV10 term is the
independent implementation in rvv10.py.
"""
from pyscf import dft, gto

from rvv10 import add_rvv10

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
mf.xc = "HYB_MGGA_XC_WB97M_V"  # WB97M-RV without its nonlocal correlation
mf.nlc = False
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
mf = add_rvv10(mf, b=6.2, C=0.01, level=1)
print(f"Total energy (Ha) = {mf.kernel():.10f}")
