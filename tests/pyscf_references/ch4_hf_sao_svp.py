"""PySCF reference for short/ch4_rihf_sao_svp_df_algo_11.

Methane: Hartree-Fock energy with def2-SVP in spherical AOs (SAO).

RI-HF: density-fitted Coulomb and exchange with DF_algo 11.
"""
from pyscf import gto, scf

mol = gto.M(
    atom="""
C   0.0000000000   0.0000000000   0.0000000000
H   0.6291180000   0.6291180000   0.6291180000
H  -0.6291180000  -0.6291180000   0.6291180000
H  -0.6291180000   0.6291180000  -0.6291180000
H   0.6291180000  -0.6291180000  -0.6291180000
""",
    basis="def2-SVP",
    cart=False,
    verbose=0,
)
mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
