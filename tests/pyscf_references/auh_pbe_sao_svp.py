"""PySCF reference for short/auh_pbe_sao_svp_ecp.

Gold hydride: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Gold carries the def2 effective core potential (60 core electrons).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
Au  0.0000000000   0.0000000000   0.0000000000
H   0.0000000000   0.0000000000   1.5240000000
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
