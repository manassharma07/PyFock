# Effective core potentials on the GPU: hydrogen iodide (the CPU example ex11 with use_gpu=True)
#
# The SCF runs on the device; the ECP matrix itself is computed once on the CPU and added to the core
# Hamiltonian.
from pyfock import Basis, DFT, Mol

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'

mol = Mol(atoms=[['H', 0.0, 0.0, 0.0], ['I', 0.0, 0.0, 1.609]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, use_gpu=True)
energy, dmat = dft.scf()

print('Ran on the GPU:', dft.use_gpu)
print('Electrons outside the ECP of iodine:', mol.nelectrons)
print('Total energy (Ha):', energy)
