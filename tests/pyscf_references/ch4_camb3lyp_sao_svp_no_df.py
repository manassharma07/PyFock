"""PySCF reference for short/ch4_camb3lyp_sao_svp_no_df_gradient,
short/ch4_camb3lyp_sao_svp_no_df_rys_gradient, gpu/ch4_camb3lyp_sao_svp_no_df_gradient.

Methane: CAM-B3LYP DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Range-separated hybrid without density fitting (four-center integrals of 1/r and erf(omega r)/r).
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
mf = dft.RKS(mol)
mf.xc = "CAMB3LYP"  # CAM-B3LYP
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
