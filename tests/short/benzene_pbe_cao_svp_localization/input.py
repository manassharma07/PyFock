"""Benzene: PBE DFT with def2-SVP in Cartesian AOs (CAO); the occupied valence orbitals localized by Boys, Pipek-Mezey and
Edmiston-Ruedenberg.

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 and DF_algo 12, all defaults.
"""

import os

from pyfock import Basis, DFT, Localization, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="benzene.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = False
dft.scf()

valence = dft.mo_coefficients[:, 6:21]  # without the 1s orbitals of the carbon atoms

Localization.boys(mol, basis, valence, ncores=ncores)
Localization.pipek_mezey(mol, basis, valence, ncores=ncores)
Localization.pipek_mezey(mol, basis, valence, population="lowdin", ncores=ncores)
Localization.edmiston_ruedenberg(mol, basis, valence, ncores=ncores)
