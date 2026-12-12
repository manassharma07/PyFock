# Rotation barrier of ethane with the climbing-image nudged elastic band method (CI-NEB, ASE)
#
# The path leads from a staggered conformation through the eclipsed one to the next staggered one
# (a rotation by 120 degrees about the C-C bond). The barrier is about 3 kcal/mol (0.13 eV) in
# experiment and 2.7-3.0 kcal/mol with PBE. Every image runs its calculations in its own folder.
# Needs: pip install "pyfock[ase]"
from ase.io import read, write
from ase.mep.neb import NEB
from ase.optimize import BFGS

from pyfock import PyFockCalculator

options = dict(functional='PBE', basis='def2-SVP', auxbasis='def2-universal-jfit', ncores=4, sao=True)

# 1. Optimize the two staggered end points
reactant = read('ethane_staggered_reactant.xyz')
product = read('ethane_staggered_product.xyz')
reactant.calc = PyFockCalculator(**options, directory='calculations/reactant')
product.calc = PyFockCalculator(**options, directory='calculations/product')
BFGS(reactant).run(fmax=0.05)
BFGS(product).run(fmax=0.05)

# 2. Seven images between them, interpolated with IDPP (better than linear for rotations)
images = [reactant] + [reactant.copy() for _ in range(7)] + [product]
neb = NEB(images, climb=True, k=0.5)
neb.interpolate(method='idpp')
for i, image in enumerate(images[1:-1], start=1):
    image.calc = PyFockCalculator(**options, directory=f'calculations/neb_image_{i:02d}')

# 3. Relax the band; the highest image climbs to the transition state
BFGS(neb, trajectory='calculations/neb.traj').run(fmax=0.05)

energies = [image.get_potential_energy() for image in images]
print('\nImage   Energy relative to the reactant (kcal/mol)   H-C-C-H dihedral (deg)')
for i, (image, energy) in enumerate(zip(images, energies)):
    print('%5d   %12.3f   %38.1f' % (i, (energy - energies[0]) * 23.0609, image.get_dihedral(2, 0, 1, 5)))

barrier = max(energies) - energies[0]
print('\nRotation barrier: %.4f eV (%.2f kcal/mol), experiment about 0.13 eV (3.0 kcal/mol)' % (barrier, barrier * 23.0609))
write('calculations/ethane_neb_path.xyz', images)
