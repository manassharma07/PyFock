"""PySCF reference for short/ch3_radical_wb97mv_sao_svp_gradient, gpu/ch3_radical_wb97mv_sao_svp_gradient.

Methyl radical: wB97M-V DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Spin-polarized range-separated hybrid meta-GGA with the VV10 nonlocal correlation of the total density. It has a level-3 grid
here and the default level 1 in PyFock.
"""
from pyscf import dft, gto

mol = gto.M(
    atom="""
C     0.0000000000    0.0000000000    0.0800000000
H     1.1000000000    0.0000000000    0.0000000000
H    -0.5395000000    0.9344410000    0.0000000000
H    -0.5395000000   -0.9344410000    0.0000000000
""",
    basis="def2-SVP",
    spin=1,
    cart=False,
    verbose=0,
)
mf = dft.UKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "WB97M_V"  # wB97M-V
mf.grids.level = 3
mf.nlcgrids.level = 3
mf.conv_tol = 1e-11
mf.max_cycle = 100
energy = mf.kernel()
print(f"Total energy (Ha) = {energy:.10f}")
print(f"<S^2> = {mf.spin_square()[0]:.7f}")

gradient = mf.nuc_grad_method()
gradient.verbose = 0
gradient.auxbasis_response = True
for index, row in enumerate(gradient.kernel(), start=1):
    print(f"Gradient atom {index} (Ha/Bohr) = {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
