"""PySCF reference for short/no_radical_pw91_sao_svp, gpu/no_radical_pw91_sao_svp.

Nitric oxide: PW91 DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized PW91.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
N     0.0000000000    0.0000000000    0.0000000000
O     0.0000000000    0.0000000000    1.1508000000
""",
    basis="def2-SVP",
    spin=1,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "109,134"  # PW91
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
