"""PySCF reference for short/h2o_spzmod_sao_xc2_qzvp_dipole.

Water: LDA (Slater + modified PZ81) DFT dipole moment with def2-QZVP in spherical AOs (SAO).

XC_algo 2; dipole moment from the converged density.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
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
