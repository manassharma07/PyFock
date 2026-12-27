"""PySCF reference for short/h2o_wb97mv_cao_svp_no_df, gpu/h2o_wb97mv_cao_svp_no_df.

Water: WB97M-V DFT energy with def2-SVP in Cartesian AOs (CAO).

Meta-GGA. Range-separated hybrid without density fitting (four-center integrals of 1/r and erf(omega
r)/r). VV10 nonlocal correlation on a grid of its own. The nonlocal correlation has a level-3 grid
here and the default level 1 in PyFock; the energies agree within 1e-7 Ha.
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
mf = dft.RKS(mol)
mf.xc = "WB97M_V"  # WB97M-V
mf.grids.level = 3
mf.nlcgrids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
