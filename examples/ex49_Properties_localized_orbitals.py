# Localized orbitals: the bonds of ethylene
#
# The orbitals of the SCF spread over the whole molecule. Rotations among the occupied ones change neither the density nor the
# energy, and turn them into bonds. Pipek-Mezey gives a sigma and a pi bond between the carbon atoms, Boys and
# Edmiston-Ruedenberg two equal bent bonds.
from pyfock import Basis, DFT, Localization, Mol, Utils

mol = Mol(atoms=[['C', 0.0, 0.0, 0.665], ['C', 0.0, 0.0, -0.665], ['H', 0.0, 0.923, 1.238], ['H', 0.0, -0.923, 1.238],
                 ['H', 0.0, 0.923, -1.238], ['H', 0.0, -0.923, -1.238]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

# The occupied orbitals, one per column. Without the 1s orbitals of the two carbon atoms: dft.mo_coefficients[:, 2:8]
occupied = dft.mo_coefficients[:, dft.mo_occupations > 0]

pipek_mezey = Localization.pipek_mezey(mol, basis, occupied, ncores=4)
# pipek_mezey = Localization.pipek_mezey(mol, basis, occupied, population='lowdin', ncores=4)
boys = Localization.boys(mol, basis, occupied, ncores=4)
edmiston_ruedenberg = Localization.edmiston_ruedenberg(mol, basis, occupied, ncores=4)

# Pictures of the two C-C bonds. The orbitals are sorted by their spread, and these two are the largest
Utils.write_orbital_cube(mol, basis, boys[:, 6], 'ethylene_bond_1.cube', nx=80, ny=80, nz=80, ncores=4)
Utils.write_orbital_cube(mol, basis, boys[:, 7], 'ethylene_bond_2.cube', nx=80, ny=80, nz=80, ncores=4)
