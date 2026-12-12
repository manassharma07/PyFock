# Effective core potentials (ECPs) for heavy elements: hydrogen iodide
#
# The def2 basis sets come with the def2 ECPs for the elements from rubidium on. Basis.load() includes
# them, the core electrons they replace are removed from mol.nelectrons, and the DFT calculation adds the
# ECP matrix to the core Hamiltonian.
from pyfock import Basis, DFT, Integrals, Mol

basis_name = 'def2-SVP'
# basis_name = 'def2-TZVP'

mol = Mol(atoms=[['H', 0.0, 0.0, 0.0], ['I', 0.0, 0.0, 1.609]])
print('Electrons of H and I:', mol.nelectrons)

basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
print('Electrons outside the ECP of iodine:', mol.nelectrons)
print('Atoms with an ECP:', len(basis.ecps))

# The ECP matrix in the Cartesian basis functions, and in the spherical ones
Vecp = Integrals.ecp_mat_symm(basis)
Vecp_spherical = basis.cart2sph_operator_blockwise(Vecp)
print('ECP matrix:', Vecp.shape, 'Cartesian,', Vecp_spherical.shape, 'spherical')

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
energy, dmat = dft.scf()
print('Total energy (Ha):', energy)
