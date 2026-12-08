"""PySCF reference for short/ch4_spzmod_cao_xc1_qzvp, short/ch4_spzmod_cao_xc2_qzvp, short/ch4_spzmod_cao_xc2_qzvp_dipole, gpu/ch4_spzmod_cao_xc3_qzvp_df_algo_11.

Methane: LDA (Slater + modified PZ81) DFT energy with def2-QZVP in Cartesian AOs (CAO).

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
    cart=True,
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
