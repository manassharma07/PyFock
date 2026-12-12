# Subsystem DFT of large systems: the fit of the total density without the dense Coulomb metric
#
# The Coulomb term of sDFT fits the total density in the auxiliary functions of the whole system. With the
# dense metric that takes 8 naux^2 bytes and a Cholesky factorization (58 GB for 1000 water molecules);
# fit_solver = 'iterative' keeps the metric as a sparse near field plus multipoles and solves the fitting
# equations iteratively: the same energy, memory proportional to the size of the system.
#   'auto' (default)  dense fit up to fit_direct_max auxiliary functions (10000), iterative beyond
#   'direct'          always the dense metric
#   'iterative'       always the iterative fit (for compact fitting sets such as def2-universal-jfit)
# For thousands of atoms the grid can be partitioned among the atoms within a radius of every point
# (grids_options), which makes its construction linear in the size of the system.
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

energies = {}
for solver in ('direct', 'iterative'):
    sdft = sDFT(mol, basis, auxbasis=auxbasis, xc='PBE', kedf='LC94', ncores=4)
    sdft.sao = True                        # spherical functions: the better conditioned fit
    sdft.fit_solver = solver
    # sdft.fit_options = {'tol': 1e-6}                      # options of the iterative fit (see sDFT.fit_options)
    # sdft.grids_options = {'partition_radius': 18.0}       # large systems: local partitioning of the grid (bohr)
    energies[solver], dmats = sdft.scf()

print('\nEnergy with the dense fit (Ha):    ', energies['direct'])
print('Energy with the iterative fit (Ha):', energies['iterative'])
print('Difference (Ha):                   ', energies['iterative'] - energies['direct'])
