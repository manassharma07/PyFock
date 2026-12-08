"""Methane: LDA (Slater + modified PZ81) DFT analytical gradient with def2-SVP in Cartesian AOs (CAO).

XC_algo 2 and DF_algo 10 (older algorithms) for the SCF and the gradient.
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="SPZMOD", conv_crit=1.0e-10, save_ao_values=True, ncores=ncores)
dft.sao = False
dft.XC_algo = 2
dft.DF_algo = 10
dft.strict_schwarz = False
dft.scf()

gradient = DFT_Grad(dft).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
