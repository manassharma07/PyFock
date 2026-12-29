"""PySCF reference for short/o2_triplet_pbe_sao_svp, gpu/o2_triplet_pbe_sao_svp, short/o2_triplet_pbe_sao_svp_level_shift_damping, gpu/o2_triplet_pbe_sao_svp_level_shift_damping,
short/o2_pbe_sao_svp_free_spin_moment, gpu/o2_pbe_sao_svp_free_spin_moment, short/o2_pbe_sao_svp_ase_magnetic_moments and
gpu/o2_pbe_sao_svp_ase_magnetic_moments.

Oxygen molecule: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Spin-polarized: the triplet ground state is given with multiplicity=3.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
O     0.0000000000    0.0000000000    1.2075000000
""",
    basis="def2-SVP",
    spin=2,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
