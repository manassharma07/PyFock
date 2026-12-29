"""PySCF reference for short/o_atom_blyp_cao_svp, gpu/o_atom_blyp_cao_svp.

Oxygen atom: BLYP DFT energy with def2-SVP in Cartesian AOs (CAO).

A single atom without a multiplicity gets the one of its ground state, here a triplet.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O     0.0000000000    0.0000000000    0.0000000000
""",
    basis="def2-SVP",
    spin=2,
    cart=True,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "106,131"  # BLYP
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")
