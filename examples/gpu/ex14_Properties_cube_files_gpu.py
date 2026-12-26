"""Cube files of the electron density and of the frontier orbitals on the GPU (the CPU example ex14).

The only change is use_gpu=True, for the SCF and for the cube files. The two are independent: cube files
can be evaluated on the GPU after an SCF on the CPU, and the other way round. Without a GPU both run on
the CPU.
"""
from pyfock import Basis, DFT, Mol, Utils

xyz_file = '../h2o.xyz'
# xyz_file = '../water_cluster_20.xyz'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, use_gpu=True)
energy, dmat = dft.scf()

# Electron density
Utils.write_density_cube(mol, basis, dmat, 'density.cube', nx=100, ny=100, nz=100, ncores=4, use_gpu=True)

# Highest occupied (HOMO) and lowest unoccupied (LUMO) molecular orbital
homo = mol.nelectrons // 2 - 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo], 'HOMO.cube', nx=100, ny=100, nz=100, ncores=4,
                         use_gpu=True)
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients[:, homo + 1], 'LUMO.cube', nx=100, ny=100, nz=100, ncores=4,
                         use_gpu=True)
