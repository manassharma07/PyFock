"""PySCF reference for short/h2o_camb3lyp_cao_svp, gpu/h2o_camb3lyp_cao_svp.

Water: CAM-B3LYP DFT energy with def2-SVP in Cartesian AOs (CAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Range-separated hybrid: RI exact exchange of 1/r and of
erf(omega r)/r.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O    1.5317501103   0.0059220004  -0.1208800087
H    0.5759680415  -0.0052490004   0.0249660018
H    1.9062491372  -0.0375610027   0.7632180549
""",
    basis="def2-SVP",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "CAMB3LYP"  # CAM-B3LYP
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
