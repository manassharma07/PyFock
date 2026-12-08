"""PySCF reference for short/benzene_lda_cao_svp_gradient.

Benzene: LDA (Slater + VWN5) DFT analytical gradient with def2-SVP in Cartesian AOs (CAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12 (11 with exact exchange), all defaults.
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
    basis="def2-SVP",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,7"  # LDA
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
gradient = mf.nuc_grad_method().kernel()
for index, row in enumerate(gradient, start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
