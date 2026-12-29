"""PySCF reference for short/hi_pbe_sao_mixed_basis_ecp.

Hydrogen iodide: PBE DFT energy with I def2-TZVP, H def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Iodine carries the def2 effective core potential (28 core electrons).
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
I   0.0000000000   0.0000000000   0.0000000000
H   0.0000000000   0.0000000000   1.6090000000
""",
    basis={"I": "def2-TZVP", "H": "def2-SVP"},
    ecp={"I": "def2-TZVP"},
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Number of Cartesian functions = {mol.nao_cart()}")
print(f"Total energy (Ha) = {mf.kernel():.10f}")
