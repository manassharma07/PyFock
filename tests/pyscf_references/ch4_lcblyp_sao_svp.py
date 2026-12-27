"""PySCF reference for short/ch4_lcblyp_sao_svp_gradient, gpu/ch4_lcblyp_sao_svp_gradient.

Methane: LC-BLYP DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Long-range corrected: RI exact exchange of erf(omega r)/r
only.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C    0.0000000000   0.0000000000   0.0000000000
H    0.6291180000   0.6291180000   0.6291180000
H   -0.6291180000  -0.6291180000   0.6291180000
H   -0.6291180000   0.6291180000  -0.6291180000
H    0.6291180000  -0.6291180000  -0.6291180000
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "HYB_GGA_XC_LC_BLYP"  # LC-BLYP
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
