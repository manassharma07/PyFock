"""Skala, the neural exchange-correlation functional, in PyFock.

Skala is a machine-learned functional from Microsoft Research AI for Science. Select it by name, like
any other functional, and everything else works as usual.

Skala is parametrised together with a DFT-D3 correction, which `dispersion=True` adds after the SCF.

On a GPU, `use_gpu=True` runs the whole SCF, Skala included, on the device (gpu/ex20).

Needs:  pip install "pyfock[skala]"
The 2.4 MB checkpoint is downloaded from Hugging Face on first use and cached afterwards.
"""

from pyfock import Basis, DFT, DFT_Grad, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='skala-1.1', dispersion=True, ncores=4)
dft.conv_crit = 1e-8

energy, dmat = dft.scf()
forces = DFT_Grad(dft).calculate()['forces']   # D3 included, like the energy

print('\nEnergy (Skala + D3) = %.8f Ha' % energy)
print('forces (Ha/Bohr):')
print(forces)
