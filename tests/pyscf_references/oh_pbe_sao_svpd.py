"""PySCF reference for short/oh_anion_pbe_sao_svpd.

Hydroxide anion: PBE DFT energy with def2-SVPD in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Charge -1, diffuse basis.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   0.0000000000   0.0000000000   0.0000000000
H   0.0000000000   0.0000000000   0.9700000000
""",
    basis="def2-SVPD",
    charge=-1,
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
