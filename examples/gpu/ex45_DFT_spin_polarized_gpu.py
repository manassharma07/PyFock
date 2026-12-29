"""Radicals and other open shells on the GPU: spin-polarized Kohn-Sham DFT (the CPU example ex45).

The only change is use_gpu=True. The densities and orbitals of both spins, the functional, the exchange matrices of
hybrids and the forces are then evaluated on the device, and the results are NumPy arrays as on the CPU. Without a GPU
the calculation runs on the CPU.
"""
from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['O', 0.0, 0.0, 1.21]], multiplicity=3)
# mol = Mol(atoms=[['O', 0.0, 0.0, 0.0], ['H', 0.0, 0.0, 0.97]])        # odd number of electrons: doublet
# mol = Mol(coordfile='../h2o.xyz', charge=1)                           # water cation: doublet

basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4, use_gpu=True)
# dft = DFT(mol, basis, xc='B3LYP', ncores=4, use_gpu=True)
# dft = DFT(mol, basis, xc='HF', ncores=4, use_gpu=True)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

print('Ran on the GPU:', dft.use_gpu)
print('Energy (Ha):', energy)
print('Alpha and beta electrons:', dft.nalpha, dft.nbeta)
print('<S^2>:', dft.S2)
print('Mulliken spin populations:', dft.atomic_spin_populations)

# The forces follow the SCF to the device
forces = DFT_Grad(dft).calculate()['forces']
print('Forces (Ha/Bohr):', forces)
