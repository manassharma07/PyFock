# Charges of the atoms: Mulliken, Löwdin and Bader
#
# Mulliken and Löwdin divide the electrons by the basis functions, and change with the basis set. Bader divides the space at the
# surfaces where the density between two atoms is lowest, and hardly depends on the basis set: compare def2-SVP and def2-TZVP.
from pyfock import Basis, Charges, DFT, Mol

xyz_file = 'h2o.xyz'
# xyz_file = 'LiH.xyz'
# xyz_file = 'Serotonin.xyz'

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})

dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

# Every function prints a table and returns the charges as an array
mulliken = Charges.mulliken(mol, basis, dmat)
lowdin = Charges.lowdin(mol, basis, dmat, ncores=4)
bader = Charges.bader(mol, basis, dmat, ncores=4)

# A radical: pass the densities of both spins to get the spin populations as well
# energy, dmat_alpha, dmat_beta = dft.scf()
# charges, spin_populations = Charges.bader(mol, basis, (dmat_alpha, dmat_beta), ncores=4)
