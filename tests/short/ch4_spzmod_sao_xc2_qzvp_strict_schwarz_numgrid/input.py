"""Methane: LDA (Slater + modified PZ81) DFT energy with def2-QZVP in spherical AOs (SAO).

Legacy numgrid XC grid (grids_scheme = "numgrid", compact preset); strict Schwarz screening.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-QZVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="SPZMOD", conv_crit=1.0e-9, save_ao_values=True, ncores=ncores)
dft.sao = True
dft.grids_scheme = "numgrid"
dft.XC_algo = 2
dft.strict_schwarz = True
dft.scf()
