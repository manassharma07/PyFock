"""PySCF reference for short/o2_triplet_hf_cao_svp_no_df_gradient, gpu/o2_triplet_hf_cao_svp_no_df_gradient.

Oxygen molecule: Hartree-Fock analytical gradient with def2-SVP in Cartesian AOs (CAO).

Unrestricted Hartree-Fock with the derivatives of the four-center integrals.
"""
from pyscf import gto, scf

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
O     0.1000000000    0.0000000000    1.2400000000
""",
    basis="def2-SVP",
    spin=2,
    cart=True,
    verbose=0,
)
mf = scf.UHF(mol)
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")

gradient = mf.nuc_grad_method()
gradient.verbose = 0
for index, row in enumerate(gradient.kernel(), start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
