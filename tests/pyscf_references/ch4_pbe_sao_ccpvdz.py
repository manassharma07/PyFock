"""PySCF reference for short/ch4_pbe_sao_ccpvdz.

Methane: PBE DFT energy with cc-pVDZ in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Dunning basis set.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C   0.0000000000   0.0000000000   0.0000000000
H   0.6291180000   0.6291180000   0.6291180000
H  -0.6291180000  -0.6291180000   0.6291180000
H  -0.6291180000   0.6291180000  -0.6291180000
H   0.6291180000  -0.6291180000  -0.6291180000
""",
    basis="cc-pVDZ",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
