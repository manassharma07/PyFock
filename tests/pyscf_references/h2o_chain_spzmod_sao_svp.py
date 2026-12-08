"""PySCF reference for short/h2o_chain_spzmod_sao_xc2_svp_df_algo_12.

A chain of four water molecules: LDA (Slater + modified PZ81) DFT energy with def2-SVP in spherical AOs (SAO).

Four water molecules 5 A apart: DF_algo 12 treats the distant three-center integrals by multipole expansions.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
O      0.00000000     0.00000000     0.11700000
H      0.00000000     0.75700000    -0.46700000
H      0.00000000    -0.75700000    -0.46700000
O      5.00000000     0.00000000     0.11700000
H      5.00000000     0.75700000    -0.46700000
H      5.00000000    -0.75700000    -0.46700000
O     10.00000000     0.00000000     0.11700000
H     10.00000000     0.75700000    -0.46700000
H     10.00000000    -0.75700000    -0.46700000
O     15.00000000     0.00000000     0.11700000
H     15.00000000     0.75700000    -0.46700000
H     15.00000000    -0.75700000    -0.46700000
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "1,10"  # SPZMOD
mf.grids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
