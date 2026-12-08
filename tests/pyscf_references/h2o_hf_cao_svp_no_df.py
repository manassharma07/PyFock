"""PySCF reference for short/h2o_hf_cao_svp_no_df_direct_os.

Water: Hartree-Fock energy with def2-SVP in Cartesian AOs (CAO).

Hartree-Fock without density fitting: direct SCF with Obara-Saika four-center integrals.
"""
from pyscf import gto, scf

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
mf = scf.RHF(mol)
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
