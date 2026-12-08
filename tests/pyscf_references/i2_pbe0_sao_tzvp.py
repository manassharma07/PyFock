"""PySCF reference for long/i2_pbe0_sao_tzvp_ecp.

Iodine: PBE0 DFT energy with def2-TZVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Hybrid; both iodine atoms carry the def2 effective core potential.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
I   0.0000000000   0.0000000000   0.0000000000
I   0.0000000000   0.0000000000   2.6660000000
""",
    basis="def2-TZVP",
    ecp="def2-TZVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "PBE0"  # PBE0
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
