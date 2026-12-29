"""PySCF reference for short/ch3_radical_pbe_sao_svp_ase_bfgs, gpu/ch3_radical_pbe_sao_svp_ase_bfgs.

Methyl radical at the optimized geometry of the reference output, spin-polarized PBE/def2-SVP, spherical AOs, density
fitting with def2-universal-jfit, grid level 3.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C 0.01760868 0.00000000 0.03045321
H 1.11592767 -0.00000000 0.03094895
H -0.53176777 0.95100193 0.02929719
H -0.53176777 -0.95100193 0.02929719
""",
    basis="def2-SVP",
    spin=1,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jfit")
mf.xc = "101,130"  # PBE
mf.grids.level = 3
mf.conv_tol = 1e-11
print(f"Total energy (Ha) = {mf.kernel():.10f}")
