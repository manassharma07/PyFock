"""PySCF reference for short/ch4_r2scan0_sao_svp, gpu/ch4_r2scan0_sao_svp.

Methane: R2SCAN0 DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Meta-GGA. Hybrid: RI exact exchange.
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
mf.xc = "R2SCAN0"  # R2SCAN0
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
