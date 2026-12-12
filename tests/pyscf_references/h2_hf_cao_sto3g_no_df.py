"""PySCF reference for short/h2_hf_cao_sto3g_no_df.

Hydrogen molecule at 0.518 A: Hartree-Fock energy with STO-3G in Cartesian AOs (CAO), without density fitting.
"""
from pyscf import gto, scf

mol = gto.M(
    atom="""
H   0.0000000000000000   0.0000000000000000   0.0000000000000000
H   0.5181818181818182   0.0000000000000000   0.0000000000000000
""",
    basis="sto-3g",
    cart=True,
    verbose=0,
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-11
mf.max_cycle = 100
print(f"Total energy (Ha) = {mf.kernel():.10f}")
