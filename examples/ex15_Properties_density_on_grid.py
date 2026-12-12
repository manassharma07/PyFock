# Basis functions, their gradients and the electron density on the integration grid
#
# These are the ingredients of the exchange-correlation term, for your own analysis: the values of the
# basis functions (AOs) and of their gradients at the grid points, and the density
# rho(r) = sum_ij D_ij phi_i(r) phi_j(r) of the converged density matrix D.
import numpy as np

from pyfock import Basis, DFT, Grids, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

grids = Grids(mol, basis=basis, level=3, ncores=4)

ao_values = Integrals.bf_val_helpers.eval_bfs(basis, grids.coords, parallel=True)
ao_values, ao_gradients = Integrals.bf_val_helpers.eval_bfs_and_grad(basis, grids.coords, parallel=True)
rho = Integrals.bf_val_helpers.eval_rho(ao_values, dmat)

print('Grid points:', grids.coords.shape[0])
print('AO values (points, basis functions):', ao_values.shape)
print('AO gradients (x/y/z, points, basis functions):', ao_gradients.shape)
print('Integrated density: %.6f electrons (of %d)' % (np.dot(rho, grids.weights), mol.nelectrons))
