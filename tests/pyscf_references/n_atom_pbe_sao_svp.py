"""PySCF reference for short/n_atom_pbe_sao_svp, gpu/n_atom_pbe_sao_svp.

Nitrogen atom: PBE DFT energy with def2-SVP in spherical AOs (SAO).

A single atom without a multiplicity gets the one of its ground state, here a quartet.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
N     0.0000000000    0.0000000000    0.0000000000
""",
    basis="def2-SVP",
    spin=3,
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
