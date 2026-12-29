"""PySCF reference for short/no_radical_pbe_cao_svp_no_df, gpu/no_radical_pbe_cao_svp_no_df.

Nitric oxide: PBE DFT energy with def2-SVP in Cartesian AOs (CAO).

Spin-polarized PBE without density fitting.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
N     0.0000000000    0.0000000000    0.0000000000
O     0.0000000000    0.0000000000    1.1508000000
""",
    basis="def2-SVP",
    spin=1,
    cart=True,
    verbose=0,
)
mf = dft.UKS(mol)
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
