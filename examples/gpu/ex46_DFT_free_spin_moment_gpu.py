"""Spin-polarized DFT that finds the number of unpaired electrons itself, on the GPU (the CPU example ex46).

The only change is use_gpu=True. CrO has a quintet ground state.
"""
from pyfock import Basis, DFT, Mol

atoms = [['Cr', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.62]]
# atoms = [['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]]                                     # triplet

mol = Mol(atoms=atoms)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4, use_gpu=True)
dft.sao = True
dft.spin_polarized = True
energy, dmat_alpha, dmat_beta = dft.scf()

print('Ran on the GPU:', dft.use_gpu)
print('Energy (Ha):', energy)
print('Multiplicity found:', dft.nalpha - dft.nbeta + 1)
