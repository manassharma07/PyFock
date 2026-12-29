"""PySCF reference for short/o2_triplet_lda_cao_svp, gpu/o2_triplet_lda_cao_svp.

Oxygen molecule: LDA DFT energy with def2-SVP in Cartesian AOs (CAO).

Spin-polarized LDA (Slater exchange, PW92 correlation); unpaired_electrons=2 is the same as multiplicity=3.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
O     0.0000000000    0.0000000000    1.2075000000
""",
    basis="def2-SVP",
    spin=2,
    cart=True,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,12"  # LDA
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
