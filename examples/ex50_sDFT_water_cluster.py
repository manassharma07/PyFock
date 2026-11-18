# Subsystem DFT (sDFT)
#
# Every molecule of the cluster is a subsystem with its own orbitals, expanded in its own basis
# functions and embedded in the density of all the others. There is no active subsystem: all
# subsystems are relaxed together, in parallel, until the energy is stationary. The cost per cycle
# grows linearly with the number of molecules (no diagonalization of the whole system, three-center
# integrals only within molecules), which makes it a fast surrogate for Kohn-Sham DFT of clusters.
from pyfock import Basis, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# The subsystems are the molecules found in the geometry; pass subsystems=[[0, 1, 2], [3, 4, 5], ...]
# (lists of atom indices) to choose them yourself. xc may also be a meta-GGA ('TPSS', 'R2SCAN') or a
# global hybrid ('PBE0', 'B3LYP'), whose exact exchange is then that of every molecule on its own.
sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=4)
energy, dmats = sdft.scf()

print('\nNumber of subsystems:', sdft.nsub)
print('Total energy (Ha):', energy)
print('Non-additive kinetic energy (Ha):', sdft.energies['kinetic_nonadditive'])
print('Cycles:', sdft.niter)
# Kohn-Sham DFT of the same cluster for comparison: DFT(mol, basis, xc='PBE', ncores=4).scf()
