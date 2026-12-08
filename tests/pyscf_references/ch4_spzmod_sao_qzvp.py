"""PySCF reference for short/ch4_spzmod_sao_xc1_qzvp, short/ch4_spzmod_sao_xc2_qzvp, short/ch4_spzmod_sao_xc2_qzvp_dipole, short/ch4_spzmod_sao_xc2_qzvp_df_algo_1, short/ch4_spzmod_sao_xc2_qzvp_df_algo_2, short/ch4_spzmod_sao_xc2_qzvp_df_algo_3, short/ch4_spzmod_sao_xc2_qzvp_df_algo_10, short/ch4_spzmod_sao_xc2_qzvp_df_algo_11, short/ch4_spzmod_sao_xc2_qzvp_df_algo_11_mem0, short/ch4_spzmod_sao_xc2_qzvp_hcore_guess, short/ch4_spzmod_sao_xc2_qzvp_libxc, short/ch4_spzmod_sao_xc2_qzvp_strict_schwarz, short/ch4_spzmod_sao_xc2_qzvp_strict_schwarz_no_save_ao, gpu/ch4_spzmod_sao_xc3_qzvp_df_algo_11, gpu/ch4_spzmod_sao_xc3_qzvp_df_algo_11_mem0.

Methane: LDA (Slater + modified PZ81) DFT energy with def2-QZVP in spherical AOs (SAO).

XC_algo 1 (older CPU XC algorithm) with DF_algo 12.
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
    basis="def2-QZVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,10"  # SPZMOD
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
dipole = mf.dip_moment(unit="AU", verbose=0)
print(f"Dipole moment (a.u.) = {dipole[0]:.10f} {dipole[1]:.10f} {dipole[2]:.10f}")
