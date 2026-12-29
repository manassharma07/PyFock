# Cube files of a radical: spin density and orbitals of each spin
#
# The spin density is the density of the alpha electrons minus that of the beta electrons. It shows where the unpaired
# electron is. The cube files are those of ex14, for viewers such as VMD, Avogadro or VESTA.
from pyfock import Basis, DFT, Mol, Utils

# Methyl radical
mol = Mol(atoms=[['C', 0.0, 0.0, 0.0], ['H', 1.079, 0.0, 0.0], ['H', -0.5395, 0.9344, 0.0], ['H', -0.5395, -0.9344, 0.0]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, 'methyl_spin_density.cube', nx=80, ny=80, nz=80, ncores=4,
                         quantity='spin density')

# Singly occupied orbital: the highest occupied one of the alpha electrons
somo = dft.nalpha - 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients_alpha[:, somo], 'methyl_SOMO.cube', nx=80, ny=80, nz=80, ncores=4)
