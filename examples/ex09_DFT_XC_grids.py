# XC integration grids: schemes, levels and options
#
# The exchange-correlation energy is integrated numerically on atom-centered grids. PyFock offers two
# grid schemes:
#
#   'treutler' (default): Treutler-Ahlrichs radial grids + Lebedev angular grids,
#                         angular pruning by radial regions, Becke partitioning
#   'numgrid'           : grids from the numgrid library (LMG radial grids)
#
# The grid level goes from 0 (coarsest) to 9 (finest); level 3 is the default. See docs/developers/xc_grids.md.
# Building the grid on the GPU is in gpu/ex09.
from pyfock import Basis, DFT, Grids, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})


# ---------------------------------------------------------------
# 1. Standalone grids with the Grids class
# ---------------------------------------------------------------

# Default scheme, level 3
grids = Grids(mol, level=3, ncores=4)
print('Number of grid points:', grids.size)
print('Coordinates (Bohr):', grids.coords.shape)      # (N, 3) array
print('Weights:', grids.weights.shape)                # (N,) array
print('Atom index of each point:', grids.atom_idx)    # which atom a point belongs to
print('Radial and angular points per element:', grids.element_points)

# A coarser and a finer grid
grids_coarse = Grids(mol, level=1, ncores=4)
grids_fine = Grids(mol, level=5, ncores=4)

# Options of the default scheme
# pruning: 'regions' (default) uses fewer angular points close to the nucleus and far away,
#          None keeps the full angular grid on every radial shell
grids_unpruned = Grids(mol, level=3, ncores=4, pruning=None)

# size_adjustment: how the Becke partitioning shifts the cell boundary between atoms of
#                  different size: 'treutler' (default), 'becke' or None
grids_becke = Grids(mol, level=3, ncores=4, size_adjustment='becke')

# points_per_element: set the number of radial points and the largest angular grid yourself
grids_custom = Grids(mol, level=3, ncores=4, points_per_element={'O': (75, 302), 'H': (50, 194)})

# numgrid scheme
# preset 'compact' (default) gives grids of a similar size to the default scheme,
# preset 'dense' gives the previous (denser) PyFock grids
grids_numgrid = Grids(mol, level=3, ncores=4, scheme='numgrid')
grids_numgrid_dense = Grids(mol, level=3, ncores=4, scheme='numgrid', preset='dense')

# numgrid parameters can also be set directly: radial precision and (min, max) angular points
grids_numgrid_custom = Grids(mol, level=3, ncores=4, scheme='numgrid', radial_precision=1e-10, angular_points=(86, 434))


# ---------------------------------------------------------------
# 2. DFT calculations with the different grids
# ---------------------------------------------------------------

# Default: 'treutler' scheme at gridsLevel=3
dft = DFT(mol, basis, auxbasis, xc='PBE', gridsLevel=3, ncores=4)
energy, dmat = dft.scf()
print('Energy with the default grid (level 3):', energy)

# Finer grid
dft = DFT(mol, basis, auxbasis, xc='PBE', gridsLevel=5, ncores=4)
energy, dmat = dft.scf()
print('Energy with level 5:', energy)

# Options of the default scheme are passed through grids_options
dft = DFT(mol, basis, auxbasis, xc='PBE', gridsLevel=3, ncores=4)
dft.grids_options = {'pruning': None, 'size_adjustment': 'becke'}
energy, dmat = dft.scf()
print('Energy without pruning and with Becke size adjustment:', energy)

# numgrid scheme
dft = DFT(mol, basis, auxbasis, xc='PBE', gridsLevel=3, ncores=4)
dft.grids_scheme = 'numgrid'
dft.grids_preset = 'dense'     # or 'compact'
energy, dmat = dft.scf()
print('Energy with the numgrid dense grid:', energy)

# A grid generated beforehand can be passed directly
dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, grids=grids_fine)
energy, dmat = dft.scf()
print('Energy with a precomputed level-5 grid:', energy)

# Number of grid points actually used in the last calculation (after pruning points with negligible density)
print('Grid points used:', dft.grids.coords.shape[0])
