"""PySCF reference for short/o2_triplet_pbe_sao_svp_gradient_grid_response, gpu/o2_triplet_pbe_sao_svp_gradient_grid_response.

Oxygen molecule: PBE DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Spin-polarized GGA with the response of the integration grid (grid_response=True).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
O     0.1000000000    0.0000000000    1.2400000000
""",
    basis="def2-SVP",
    spin=2,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")

gradient = mf.nuc_grad_method()
gradient.verbose = 0
gradient.grid_response = True
gradient.auxbasis_response = True
for index, row in enumerate(gradient.kernel(), start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
