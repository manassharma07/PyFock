"""PySCF reference for short/h2_stretched_pbe_sao_svp_broken_symmetry, gpu/h2_stretched_pbe_sao_svp_broken_symmetry.

Hydrogen molecule stretched to 3 Angstrom: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Singlet with opposite spins on the two atoms (broken symmetry), started from atomic_moments.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
H     0.0000000000    0.0000000000    0.0000000000
H     0.0000000000    0.0000000000    3.0000000000
""",
    basis="def2-SVP",
    spin=0,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
# alpha electron on the first atom, beta electron on the second one
dm_alpha, dm_beta = mf.get_init_guess()
n = mol.nao // 2
dm_alpha[n:, n:] = 0.0
dm_alpha[:n, :n] *= 2.0
dm_beta[:n, :n] = 0.0
dm_beta[n:, n:] *= 2.0
energy = mf.kernel(dm0=(dm_alpha, dm_beta))
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
