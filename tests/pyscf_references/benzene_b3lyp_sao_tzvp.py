"""PySCF reference for long/benzene_b3lyp_sao_tzvp_gradient.

Benzene: B3LYP DFT analytical gradient with def2-TZVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults. Hybrid: RI exchange gradient.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C   1.3970000000   0.0000000000   0.0000000000
C   0.6985000000   1.2098371583   0.0000000000
C  -0.6985000000   1.2098371583   0.0000000000
C  -1.3970000000   0.0000000000   0.0000000000
C  -0.6985000000  -1.2098371583   0.0000000000
C   0.6985000000  -1.2098371583   0.0000000000
H   2.4810000000   0.0000000000   0.0000000000
H   1.2405000000   2.1486091197   0.0000000000
H  -1.2405000000   2.1486091197   0.0000000000
H  -2.4810000000   0.0000000000   0.0000000000
H  -1.2405000000  -2.1486091197   0.0000000000
H   1.2405000000  -2.1486091197   0.0000000000
""",
    basis="def2-TZVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "B3LYP"  # B3LYP
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
