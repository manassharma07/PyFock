"""Cube files of a radical on the GPU: spin density and singly occupied orbital (the CPU example ex47).

The only change is use_gpu=True, for the SCF and for the cube files. The two are independent, as in ex14.
"""
from pyfock import Basis, DFT, Mol, Utils

# Methyl radical
mol = Mol(atoms=[['C', 0.0, 0.0, 0.0], ['H', 1.079, 0.0, 0.0], ['H', -0.5395, 0.9344, 0.0], ['H', -0.5395, -0.9344, 0.0]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4, use_gpu=True)
dft.sao = True
energy, dmat_alpha, dmat_beta = dft.scf()

Utils.write_density_cube(mol, basis, dmat_alpha - dmat_beta, 'methyl_spin_density.cube', nx=80, ny=80, nz=80, ncores=4,
                         use_gpu=True, quantity='spin density')

# Singly occupied orbital: the highest occupied one of the alpha electrons
somo = dft.nalpha - 1
Utils.write_orbital_cube(mol, basis, dft.mo_coefficients_alpha[:, somo], 'methyl_SOMO.cube', nx=80, ny=80, nz=80, ncores=4,
                         use_gpu=True)
