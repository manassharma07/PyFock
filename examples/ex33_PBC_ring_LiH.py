# A periodic chain approximated by a ring: LiH
#
# PBC_ring.ring repeats a unit cell N times around a circle whose circumference is N times the period.
# A molecular calculation of the ring then approaches the infinite periodic chain as N grows: the energy
# per unit cell converges to the periodic limit. The ring is also written to pbc_ring_10.xyz.
from pyfock import Basis, DFT, Mol, PBC_ring

N = 10

basis_name = 'sto-3g'
# basis_name = 'def2-SVP'

unit_cell = Mol(coordfile='LiH.xyz')
ring = PBC_ring.ring(unit_cell, N=N, periodicity=3.2, periodic_dir='x', output_xyz=True, xyz_filename=f'pbc_ring_{N}')

basis = Basis(ring, {'all': Basis.load(mol=ring, basis_name=basis_name)})
auxbasis = Basis(ring, {'all': Basis.load(mol=ring, basis_name='def2-universal-jfit')})

dft = DFT(ring, basis, auxbasis, xc='LDA', ncores=4)
energy, dmat = dft.scf()

print('Energy of the ring (Ha):', energy)
print('Energy per LiH unit (Ha):', energy / N)
