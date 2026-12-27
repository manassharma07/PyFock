"""PySCF reference for short/h2o_wb97mv_sao_svp_gradient, gpu/h2o_wb97mv_sao_svp_gradient,
short/h2o_wb97mv_sao_svp_libxc.

Water: WB97M-V DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Meta-GGA. Range-separated hybrid: RI exact exchange of 1/r
and of erf(omega r)/r. VV10 nonlocal correlation on a grid of its own. The nonlocal correlation has
a level-3 grid here and the default level 1 in PyFock; the energies agree within 1e-7 Ha.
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
mf.xc = "WB97M_V"  # WB97M-V
mf.grids.level = 3
mf.nlcgrids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
