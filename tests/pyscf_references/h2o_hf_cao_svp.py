"""PySCF reference for short/h2o_rihf_cao_svp_gradient, gpu/h2o_rihf_cao_svp_gradient.

Water: Hartree-Fock analytical gradient with def2-SVP in Cartesian AOs (CAO).

RI-HF gradient with the default settings.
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
mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
