"""PySCF reference for short/ch3_radical_bp86_sao_svp, gpu/ch3_radical_bp86_sao_svp.

Methyl radical: BP86 DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized BP86.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C     0.0000000000    0.0000000000    0.0000000000
H     1.0790000000    0.0000000000    0.0000000000
H    -0.5395000000    0.9344410000    0.0000000000
H    -0.5395000000   -0.9344410000    0.0000000000
""",
    basis="def2-SVP",
    spin=1,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "106,132"  # BP86
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
