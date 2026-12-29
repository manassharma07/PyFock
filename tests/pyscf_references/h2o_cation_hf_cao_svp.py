"""PySCF reference for short/h2o_cation_hf_cao_svp, gpu/h2o_cation_hf_cao_svp.

Water cation: Hartree-Fock energy with def2-SVP in Cartesian AOs (CAO).

Unrestricted RI-HF: density-fitted Coulomb and exchange matrices of both spins.
"""
from pyscf import gto, scf

mol = gto.M(
    atom="""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""",
    basis="def2-SVP",
    charge=1,
    spin=1,
    cart=True,
    verbose=0,
)
mf = scf.UHF(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
