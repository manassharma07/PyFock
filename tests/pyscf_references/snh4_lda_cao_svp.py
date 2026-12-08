"""PySCF reference for short/snh4_lda_cao_svp_ecp, gpu/snh4_lda_cao_svp_ecp.

Stannane: LDA (Slater + VWN5) DFT energy with def2-SVP in Cartesian AOs (CAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Tin carries the def2 effective core potential (28 core electrons).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
Sn  0.0000000000   0.0000000000   0.0000000000
H   0.9878461420   0.9878461420   0.9878461420
H  -0.9878461420  -0.9878461420   0.9878461420
H  -0.9878461420   0.9878461420  -0.9878461420
H   0.9878461420  -0.9878461420  -0.9878461420
""",
    basis="def2-SVP",
    ecp="def2-SVP",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,7"  # LDA
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
