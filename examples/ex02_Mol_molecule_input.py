# Molecules: from an xyz file or from a list of atoms
#
# Coordinates are given in Angstrom. Mol counts the electrons from the nuclear charges and the
# molecular charge.
from pyfock import Mol

xyz_file = 'h2o.xyz'
# xyz_file = 'Ethane.xyz'
# xyz_file = 'Serotonin.xyz'

# From an xyz file
mol = Mol(coordfile=xyz_file)
print('Atoms:', mol.natoms, mol.atomicSpecies)
print('Electrons:', mol.nelectrons)
print('Coordinates (Angstrom):')
print(mol.coords)
print('Coordinates (Bohr):')
print(mol.coordsBohrs)

# From a list of [element, x, y, z], here with a charge: the hydronium cation H3O+
hydronium = Mol(atoms=[['O', 0.000000, 0.000000, 0.000000],
                       ['H', 0.930470, 0.000000, -0.294635],
                       ['H', -0.465235, 0.805811, -0.294635],
                       ['H', -0.465235, -0.805811, -0.294635]], charge=1)
print('\nH3O+: charge', hydronium.charge, 'electrons', hydronium.nelectrons)

# Ghost atoms ('Ghost-O', 'Ghost-H', ...) carry basis functions but no nucleus and no electrons;
# ex30 uses them for the counterpoise correction.

# A 3D viewer window of the molecule (needs PyOpenGL: pip install PyOpenGL)
# from pyfock import Graphics
# Graphics.visualize(mol)
