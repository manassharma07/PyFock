"""Hydrogen molecule stretched to 3 Angstrom: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Singlet with opposite spins on the two atoms (broken symmetry), started from atomic_moments.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2.xyz", multiplicity=1)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, use_gpu=True, ncores=ncores)
dft.sao = True
dft.spin_polarized = True
dft.atomic_moments = [1, -1]
dft.scf()
