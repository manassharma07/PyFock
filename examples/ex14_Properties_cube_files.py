# Cube files of the electron density and of the frontier orbitals
#
# Gaussian cube files hold a quantity on a regular grid of points around the molecule, for viewers such
# as VMD, Avogadro or VESTA. nx, ny and nz set the number of points along each axis (the file grows with
# their product). With use_gpu=True the values are evaluated on a GPU, see gpu/ex14_Properties_cube_files_gpu.py.
import numpy as np

from pyfock import Basis, DFT, Mol, Utils

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

# Electron density
Utils.write_density_cube(mol, basis, dmat, 'water_density.cube', nx=60, ny=60, nz=60, ncores=4)

# Highest occupied (HOMO) and lowest unoccupied (LUMO) molecular orbital
homo = np.where(dft.mo_occupations > 1e-8)[0][-1]
lumo = homo + 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo], 'water_HOMO.cube', nx=60, ny=60, nz=60, ncores=4)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, lumo], 'water_LUMO.cube', nx=60, ny=60, nz=60, ncores=4)
print('Written: water_density.cube, water_HOMO.cube, water_LUMO.cube')
