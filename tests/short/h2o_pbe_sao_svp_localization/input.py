"""Water: PBE DFT with def2-SVP in spherical AOs (SAO); the occupied orbitals localized by Boys, Pipek-Mezey and
Edmiston-Ruedenberg.

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 and DF_algo 12, all defaults.
"""

import os

from pyfock import Basis, DFT, Localization, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
dft.scf()

occupied = dft.mo_coefficients[:, dft.mo_occupations > 0]

Localization.boys(mol, basis, occupied, ncores=ncores)
Localization.pipek_mezey(mol, basis, occupied, ncores=ncores)
Localization.pipek_mezey(mol, basis, occupied, population="lowdin", ncores=ncores)
Localization.edmiston_ruedenberg(mol, basis, occupied, ncores=ncores)
