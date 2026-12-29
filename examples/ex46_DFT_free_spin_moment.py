# Spin-polarized DFT that finds the number of unpaired electrons itself
#
# With spin_polarized = True and no multiplicity, the SCF starts from the unpaired electrons of the free atoms and lets the
# electrons change their spin until the moment has settled. CrO has a quintet ground state:
from pyfock import Basis, DFT, Mol

atoms = [['Cr', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.62]]
# atoms = [['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]]                                     # triplet
# atoms = [['C', 0.0, 0.0, 0.0], ['H', 0.0, 0.99, 0.42], ['H', 0.0, -0.99, 0.42]]           # triplet

mol = Mol(atoms=atoms)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.sao = True
dft.spin_polarized = True
# dft.atomic_moments = [4, 0]       # another start: unpaired electrons per atom, negative for beta spin
found, dmat_alpha, dmat_beta = dft.scf()
print('Multiplicity found:', dft.nalpha - dft.nbeta + 1)

# The SCF finds a stable state, not necessarily the lowest one. Fixed multiplicities show whether it is:
for multiplicity in [3, 5, 7]:
    mol = Mol(atoms=atoms, multiplicity=multiplicity)
    dft = DFT(mol, Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')}), xc='PBE', ncores=4)
    dft.sao = True
    energy, dmat_alpha, dmat_beta = dft.scf()
    print('Multiplicity', multiplicity, 'relative energy (eV):', (energy - found) * 27.2114)
