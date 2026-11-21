# Interaction energy curve of the water dimer: Kohn-Sham DFT, subsystem DFT, and subsystem DFT
# with the Harris step
#
# One water molecule donates a hydrogen bond to the other. The acceptor molecule is moved away from
# the donor along the line that connects the two oxygen atoms; both molecules keep their shape.
# At every O-O distance three energies of the dimer are computed:
#
#   1. Kohn-Sham DFT (the reference),
#   2. subsystem DFT (sDFT): every molecule is a subsystem with its own orbitals, and the
#      non-additive kinetic energy is approximated with the LC94 functional,
#   3. sDFT with the Harris step: the Kohn-Sham energy functional of the whole dimer is evaluated
#      once on the converged subsystem densities. It comes out of the same calculation as 2.
#
# The interaction energy is the energy of the dimer minus the Kohn-Sham energies of the two
# isolated molecules (no counterpoise correction).
import math

import matplotlib.pyplot as plt

from pyfock import Basis, DFT, Mol, sDFT

ncores = 4
basis_name = 'def2-TZVP'
hartree_to_kcal_per_mol = 627.5094740631

# Water dimer at its equilibrium geometry (Angstrom): [element, x, y, z] for every atom
donor = [['O', -1.551007, -0.114520, 0.000000],
         ['H', -1.934259, 0.762503, 0.000000],
         ['H', -0.599677, 0.040712, 0.000000]]
acceptor = [['O', 1.350625, 0.111469, 0.000000],
            ['H', 1.680398, -0.373741, -0.758561],
            ['H', 1.680398, -0.373741, 0.758561]]

# O-O distances of the curve (Angstrom)
distances = [2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.2, 3.5, 4.0, 5.0, 6.0]


def kohn_sham_energy(atoms):
    """Kohn-Sham DFT energy (PBE, Hartree) of the atoms given as a list of [element, x, y, z]."""
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
    dft = DFT(mol, basis, xc='PBE', ncores=ncores)
    energy, dmat = dft.scf()
    return energy


# ---- Direction from the oxygen atom of the donor to the oxygen atom of the acceptor
dx = acceptor[0][1] - donor[0][1]
dy = acceptor[0][2] - donor[0][2]
dz = acceptor[0][3] - donor[0][3]
equilibrium_distance = math.sqrt(dx * dx + dy * dy + dz * dz)
direction_x = dx / equilibrium_distance
direction_y = dy / equilibrium_distance
direction_z = dz / equilibrium_distance

# ---- The two isolated molecules (their geometries are the same at every distance)
energy_donor = kohn_sham_energy(donor)
energy_acceptor = kohn_sham_energy(acceptor)
energy_of_isolated_molecules = energy_donor + energy_acceptor

# ---- The dimer at every distance
interaction_ks = []
interaction_sdft = []
interaction_harris = []

for distance in distances:
    # Move the acceptor molecule along the O-O direction
    shift = distance - equilibrium_distance
    moved_acceptor = []
    for atom in acceptor:
        element = atom[0]
        x = atom[1] + shift * direction_x
        y = atom[2] + shift * direction_y
        z = atom[3] + shift * direction_z
        moved_acceptor.append([element, x, y, z])
    dimer = donor + moved_acceptor

    # 1. Kohn-Sham DFT of the dimer
    energy_ks = kohn_sham_energy(dimer)

    # 2. and 3. Subsystem DFT: atoms 0, 1, 2 are the first subsystem and atoms 3, 4, 5 the second.
    #    With harris_step the same calculation also returns the Harris energy.
    mol = Mol(atoms=dimer)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
    sdft = sDFT(mol, basis, subsystems=[[0, 1, 2], [3, 4, 5]], xc='PBE', kedf='LC94', ncores=ncores)
    sdft.harris_step = True
    energy_sdft, dmats = sdft.scf()
    energy_harris = sdft.Harris_energy

    # Interaction energies in kcal/mol
    interaction_ks.append((energy_ks - energy_of_isolated_molecules) * hartree_to_kcal_per_mol)
    interaction_sdft.append((energy_sdft - energy_of_isolated_molecules) * hartree_to_kcal_per_mol)
    interaction_harris.append((energy_harris - energy_of_isolated_molecules) * hartree_to_kcal_per_mol)

# ---- Table
print('\nInteraction energy of the water dimer in kcal/mol (PBE/' + basis_name + ')')
print('O-O distance (A)      KS-DFT    sDFT (LC94)    sDFT (LC94) + Harris')
for i in range(len(distances)):
    print(f'{distances[i]:12.2f} {interaction_ks[i]:15.3f} {interaction_sdft[i]:12.3f} {interaction_harris[i]:17.3f}')

# ---- Plot
plt.plot(distances, interaction_ks, 'o-', color='black', label='KS-DFT')
plt.plot(distances, interaction_sdft, 's--', color='tab:blue', label='sDFT (LC94)')
plt.plot(distances, interaction_harris, 'x:', color='tab:red', label='sDFT (LC94) + Harris step')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('O-O distance (A)')
plt.ylabel('Interaction energy (kcal/mol)')
plt.title('Water dimer, PBE/' + basis_name)
plt.legend()
plt.tight_layout()
plt.savefig('ex55_water_dimer_interaction_curve.png', dpi=200)
plt.show()
