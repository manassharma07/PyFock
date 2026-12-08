"""Water: PBE DFT dipole moment with def2-TZVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults.
"""

import os

from pyfock import Basis, DFT, Integrals, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-TZVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
energy, density_matrix = dft.scf()

dipole = mol.get_dipole_moment(Integrals.dipole_moment_mat_symm(basis), density_matrix)
print(f"Dipole moment (a.u.): {dipole[0]:.10f} {dipole[1]:.10f} {dipole[2]:.10f}")
