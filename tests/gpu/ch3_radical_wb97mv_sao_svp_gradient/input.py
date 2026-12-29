"""Methyl radical: wB97M-V DFT analytical gradient with def2-SVP in spherical AOs (SAO).

Spin-polarized range-separated hybrid meta-GGA with the VV10 nonlocal correlation of the total density.
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch3.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})

dft = DFT(mol, basis, auxbasis, xc="WB97M-V", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
dft.scf()

gradient = DFT_Grad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
