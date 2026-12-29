"""PySCF reference for short/h2o_pbe_sao_svp, gpu/h2o_pbe_sao_svp, gpu/h2o_pbe_sao_svp_df_algo_10, short/h2o_pbe_sao_svp_df_algo_11, gpu/h2o_pbe_sao_svp_df_algo_11, short/h2o_pbe_sao_svp_direct_df, short/h2o_pbe_sao_svp_gradient, gpu/h2o_pbe_sao_svp_gradient, short/h2o_pbe_sao_svp_core_guess, short/h2o_pbe_sao_svp_save_ao, gpu/h2o_pbe_sao_svp_save_ao, short/h2o_pbe_sao_svp_libxc, short/h2o_pbe_sao_svp_pyscf_grids, short/h2o_pbe_sao_svp_level_shift_damping, gpu/h2o_pbe_sao_svp_level_shift_damping, short/h2o_pbe_sao_svp_spin_polarized, gpu/h2o_pbe_sao_svp_spin_polarized.

Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""",
    basis="def2-SVP",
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
