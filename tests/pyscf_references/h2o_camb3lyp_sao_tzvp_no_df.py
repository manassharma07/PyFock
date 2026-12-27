"""PySCF reference for short/h2o_camb3lyp_sao_tzvp_no_df_direct_gradient.

Water: CAM-B3LYP DFT analytical gradient with def2-TZVP in spherical AOs (SAO).

Range-separated hybrid without density fitting: four-center integrals up to f functions, evaluated in every
iteration (direct SCF).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O    1.5317501103   0.0059220004  -0.1208800087
H    0.5759680415  -0.0052490004   0.0249660018
H    1.9062491372  -0.0375610027   0.7632180549
""",
    basis="def2-TZVP",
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
