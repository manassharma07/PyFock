"""Oxygen molecule: PBE DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Spin-polarized GGA with the response of the integration grid (grid_response=True).
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="o2.xyz", multiplicity=3)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()

gradient = DFT_Grad(dft, grid_response=True).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
