"""PySCF reference for short/ch3_radical_pbe_sao_svp_cube, gpu/ch3_radical_pbe_sao_svp_cube.

Methyl radical: spin-polarized PBE DFT with def2-SVP in spherical AOs (SAO); the density, the spin density and the singly
occupied orbital at the points of the cube files, a box of 60 x 54 x 48 points with 5 Bohr of space around the atoms.
"""
import numpy as np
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
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")

low = mol.atom_coords().min(axis=0) - 5.0
high = mol.atom_coords().max(axis=0) + 5.0
axes = [np.linspace(low[c], high[c], n) for c, n in enumerate((60, 54, 48))]
points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
volume = np.prod([axis[1] - axis[0] for axis in axes])
ao = mol.eval_gto("GTOval_sph", points)
alpha, beta = (np.einsum("pi,pi->p", ao @ dm, ao) for dm in mf.make_rdm1())
somo = mf.mo_coeff[0][:, mol.nelec[0] - 1]
print(f"Integral of the density = {(alpha + beta).sum() * volume:.8f}")
print(f"Integral of the spin density = {(alpha - beta).sum() * volume:.8f}")
print(f"Norm of the singly occupied orbital = {((ao @ somo) ** 2).sum() * volume:.8f}")
