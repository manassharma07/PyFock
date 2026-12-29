# Initial guess of the SCF: SANO (the default) or the core Hamiltonian
#
# The SANO guess (superposition of atomic natural-orbital densities) builds the starting density from
# spherically averaged free-atom densities. No atomic SCF is run: the contracted functions of the
# ANO-RCC-MB minimal basis shipped with PyFock are the natural orbitals of the free atoms, so each atomic
# density is a diagonal matrix in that basis. The superposition is projected onto the basis set of the
# calculation. Compared with the core-Hamiltonian guess ('core') it typically halves the number of SCF
# iterations. The SCF output lists the references to cite for the guess (docs/developers/sano_guess.md).
import numpy as np

from pyfock import Basis, DFT, Guess, Integrals, Mol

mol = Mol(coordfile='Serotonin.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

# 1. The guess density itself, e.g. to inspect it or to reuse it
dmat_guess, info = Guess.sano_dmat(mol, basis)
S = Integrals.overlap_mat_symm(basis)
print('Electrons in the SANO guess density:', round(float(np.einsum('ij,ji->', dmat_guess, S)), 4), 'of', mol.nelectrons)
print('Atoms described by ANO-RCC-MB natural orbitals:', info['species'])
print('Fraction of the atomic natural orbitals representable in def2-SVP: %.2f %%' % (100 * info['nelectrons_projected'] / info['nelectrons']))
print(Guess.sano_citation_text(info['nuclear_charges']))

# 2. The SCF from the SANO guess and from the core-Hamiltonian guess
for guess in ('core', 'sano'):
    dft = DFT(mol, basis, auxbasis, xc='PBE', dmat_guess_method=guess, ncores=4)
    energy, dmat = dft.scf()
    print('\nGuess %-4s : E = %.8f Hartree, converged in %d SCF iterations\n' % (guess, energy, dft.niter))
