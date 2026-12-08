"""PySCF reference for short/hi_pbe_sao_svp_ecp, gpu/hi_pbe_sao_svp_ecp, short/hi_pbe_sao_svp_ecp_gradient, gpu/hi_pbe_sao_svp_ecp_gradient.

Hydrogen iodide: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Iodine carries the def2 effective core potential (28 core electrons).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
H   0.0000000000   0.0000000000   0.0000000000
I   0.0000000000   0.0000000000   1.6090000000
""",
    basis="def2-SVP",
    ecp="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
