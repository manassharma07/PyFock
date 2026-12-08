"""PySCF reference for short/ch4_spzmod_sao_xc2_svp_no_df_os_coul_algo1, short/ch4_spzmod_sao_xc2_svp_no_df_os_direct_coul_algo1.

Methane: LDA (Slater + modified PZ81) DFT energy with def2-SVP in spherical AOs (SAO).

No density fitting: four-center integrals by the Obara-Saika scheme, all stored (coul_algo 1).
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
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol)
mf.xc = "1,10"  # SPZMOD
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
