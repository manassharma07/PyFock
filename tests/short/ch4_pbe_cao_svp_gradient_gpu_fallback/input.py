"""Methane: PBE DFT analytical gradient with def2-SVP in Cartesian AOs (CAO), requested on the GPU.

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 and DF_algo 12, all defaults.
The gradient asks for the GPU: without CuPy or a CUDA device it is evaluated on the CPU.
"""

import os

from pyfock import Basis, DFT, DFT_Grad, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, ncores=ncores)
dft.sao = False
dft.scf()

gradient = DFT_Grad(dft, use_gpu=True).calculate()["gradient"]
for index, (symbol, row) in enumerate(zip(mol.atomicSpecies, gradient), start=1):
    print(f"Gradient atom {index} {symbol} (Ha/Bohr): {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}")
