"""Water: B3LYP DFT dipole moment with def2-SVP in Cartesian AOs (CAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. Hybrid.
"""

import os

from pyfock import Basis, DFT, Integrals, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="B3LYP", conv_crit=1.0e-10, ncores=ncores)
dft.sao = False
energy, density_matrix = dft.scf()

dipole = mol.get_dipole_moment(Integrals.dipole_moment_mat_symm(basis), density_matrix)
print(f"Dipole moment (a.u.): {dipole[0]:.10f} {dipole[1]:.10f} {dipole[2]:.10f}")
