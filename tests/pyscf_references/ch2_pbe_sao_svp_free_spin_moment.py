"""PySCF reference for short/ch2_pbe_sao_svp_free_spin_moment, gpu/ch2_pbe_sao_svp_free_spin_moment.

Methylene: PBE DFT energy with def2-SVP in spherical AOs (SAO), multiplicity 3, which is the ground state.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C     0.0000000000    0.0000000000    0.0000000000
H     0.0000000000    0.9916000000    0.4227000000
H     0.0000000000   -0.9916000000    0.4227000000
""",
    basis="def2-SVP",
    spin=2,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
