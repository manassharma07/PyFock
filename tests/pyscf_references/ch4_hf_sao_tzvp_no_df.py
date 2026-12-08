"""PySCF reference for long/ch4_hf_sao_tzvp_no_df.

Methane: Hartree-Fock energy with def2-TZVP in spherical AOs (SAO).

Hartree-Fock without density fitting: Rys four-center integrals, stored (coul_algo 2).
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
    basis="def2-TZVP",
    cart=False,
    verbose=0,
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
