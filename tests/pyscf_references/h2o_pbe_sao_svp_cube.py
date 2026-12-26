"""PySCF reference for short/h2o_pbe_sao_svp_cube, gpu/h2o_pbe_sao_svp_cube.

Water: PBE DFT with def2-SVP in spherical AOs (SAO); the density, HOMO and LUMO at the points of the cube files, a box
of 60 x 54 x 48 points with 5 Bohr of space around the atoms.
"""
import numpy as np
from pyscf import dft, gto

mol = gto.M(
    atom="""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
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
density = np.einsum("pi,pi->p", ao @ mf.make_rdm1(), ao)
homo = mol.nelectron // 2 - 1
print(f"Integral of the density = {density.sum() * volume:.8f}")
print(f"Norm of the HOMO = {((ao @ mf.mo_coeff[:, homo]) ** 2).sum() * volume:.8f}")
print(f"Norm of the LUMO = {((ao @ mf.mo_coeff[:, homo + 1]) ** 2).sum() * volume:.8f}")
print(f"Largest density = {density.max():.8f}")
