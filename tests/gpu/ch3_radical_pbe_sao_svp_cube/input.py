"""Methyl radical: spin-polarized PBE DFT with def2-SVP in spherical AOs (SAO); cube files of the spin density and of the
singly occupied orbital.
"""

import os

from pyfock import Basis, DFT, Mol, Utils

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch3.xyz", multiplicity=2)
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

grid = dict(nx=60, ny=54, nz=48, use_gpu=True, ncores=ncores)
Utils.write_density_cube(mol, basis, dmat_alpha + dmat_beta, "density.cube", **grid)
Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, "spin.cube", quantity="spin density", **grid)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients_alpha[:, dft.nalpha - 1], "somo.cube", **grid)
