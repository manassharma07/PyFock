"""Methyl radical: spin-polarized PBE DFT with def2-SVP in spherical AOs (SAO); Mulliken, Löwdin and Bader charges and spin
populations.
"""

import os

from pyfock import Basis, Charges, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch3.xyz", multiplicity=2)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

Charges.mulliken(mol, basis, (dmat_alpha, dmat_beta))
Charges.lowdin(mol, basis, (dmat_alpha, dmat_beta), ncores=ncores)
Charges.bader(mol, basis, (dmat_alpha, dmat_beta), ncores=ncores)
