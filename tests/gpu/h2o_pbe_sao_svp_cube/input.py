"""Water: PBE DFT with def2-SVP in spherical AOs (SAO); cube files of the density, HOMO and LUMO.

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a use_gpu=True, ) and DF_algo 12
(11 with exact exchange), all defaults.
"""

import os

import numpy as np

from pyfock import Basis, DFT, Mol, Utils

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-10, use_gpu=True, ncores=ncores)
dft.sao = True
energy, density_matrix = dft.scf()

homo = mol.nelectrons // 2 - 1
grid = dict(nx=60, ny=54, nz=48, use_gpu=True, ncores=ncores)
Utils.write_density_cube(mol, basis, density_matrix, "density.cube", **grid)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo], "homo.cube", **grid)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo + 1], "lumo.cube", **grid)

density = np.loadtxt("density.cube", skiprows=6 + mol.natoms)
print("Largest density in the file:", density.max())
