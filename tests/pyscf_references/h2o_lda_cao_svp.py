"""PySCF reference for gpu/h2o_lda_cao_svp_df_algo_10, gpu/h2o_lda_cao_svp_df_algo_11, gpu/h2o_lda_cao_svp_df_algo_11_mem0, short/h2o_lda_cao_svp, gpu/h2o_lda_cao_svp.

Water: LDA (Slater + VWN5) DFT energy with def2-SVP in Cartesian AOs (CAO).

GPU XC_algo 3 with DF_algo 10.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""",
    basis="def2-SVP",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,7"  # LDA
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
