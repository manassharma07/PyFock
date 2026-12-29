"""PySCF reference for short/oh_radical_b3lyp_sao_svp, gpu/oh_radical_b3lyp_sao_svp.

Hydroxyl radical: B3LYP DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized hybrid functional. An odd number of electrons without a multiplicity is a doublet.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
H     0.0000000000    0.0000000000    0.9700000000
""",
    basis="def2-SVP",
    spin=1,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "b3lypg"  # B3LYP with VWN-RPA
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
