# Radicals and other open shells: spin-polarized Kohn-Sham DFT
#
# The spin state belongs to the molecule, next to its charge: the multiplicity 2S+1 or the number of unpaired electrons.
# Molecular oxygen has a triplet ground state:
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]], multiplicity=3)
# mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]], unpaired_electrons=2)     # the same
# mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['H', 0.0, 0.0, 0.97]])                           # odd number of electrons: doublet
# mol = Mol(atoms=[['N', 0.0, 0.0, 0.0]])                                                  # single atom: its ground state
# mol = Mol(coordfile='h2o.xyz', charge=1)                                                 # water cation: doublet

basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
# dft = DFT(mol, basis, xc='B3LYP', ncores=4)
# dft = DFT(mol, basis, xc='HF', ncores=4)
dft.sao = True
# dft.level_shift = 0.3     # for an SCF that does not converge
# dft.damping = 0.3
energy, dmat_alpha, dmat_beta = dft.scf()

print('Energy (Ha):', energy)
print('Alpha and beta electrons:', dft.nalpha, dft.nbeta)
print('<S^2>:', dft.S2)
print('Mulliken charges:', dft.atomic_charges)
print('Mulliken spin populations:', dft.atomic_spin_populations)
print('Orbital energies (Ha):', dft.mo_energies_alpha[:dft.nalpha], dft.mo_energies_beta[:dft.nbeta])

forces = DFT_Grad(dft).calculate()['forces']
print('Forces (Ha/Bohr):', forces)
