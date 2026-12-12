# Interaction energy of the water dimer, with and without the counterpoise correction
#
# The interaction energy is E(dimer) - E(water 1) - E(water 2). In the dimer each molecule also uses the
# basis functions of the other one, which lowers its energy artificially (basis-set superposition error,
# BSSE). The counterpoise correction computes the two molecules in the basis of the whole dimer: the
# h2o_dimer_water*_ghost_water*.xyz files list the partner as ghost atoms (Ghost-O, Ghost-H), which carry
# basis functions but no nucleus and no electrons.
from pyfock import Basis, DFT, Mol

hartree_to_kcal_per_mol = 627.5094740631

energies = {}
for name in ['h2o_dimer', 'h2o_dimer_water1', 'h2o_dimer_water2',
             'h2o_dimer_water1_ghost_water2', 'h2o_dimer_water2_ghost_water1']:
    mol = Mol(coordfile=name + '.xyz')
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
    dft = DFT(mol, basis, auxbasis, xc='R2SCAN', ncores=4)
    dft.sao = True
    energies[name], dmat = dft.scf()

interaction = energies['h2o_dimer'] - energies['h2o_dimer_water1'] - energies['h2o_dimer_water2']
interaction_cp = (energies['h2o_dimer'] - energies['h2o_dimer_water1_ghost_water2']
                  - energies['h2o_dimer_water2_ghost_water1'])

print('\nInteraction energy of the water dimer (r2SCAN/def2-SVP)')
print('Without counterpoise correction: %8.3f kcal/mol' % (interaction * hartree_to_kcal_per_mol))
print('With counterpoise correction:    %8.3f kcal/mol' % (interaction_cp * hartree_to_kcal_per_mol))
print('BSSE:                            %8.3f kcal/mol' % ((interaction_cp - interaction) * hartree_to_kcal_per_mol))
