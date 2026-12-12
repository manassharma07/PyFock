# Excitation energies from Hartree-Fock orbitals: TDHF in the Tamm-Dancoff approximation (CIS)
#
# A small method built from PyFock's pieces: the orbitals of a Hartree-Fock calculation and the
# four-center integrals transformed to them give the matrix
#     A_ia,jb = (e_a - e_i) delta_ij delta_ab + 2 (ia|jb) - (ij|ab)
# for singlet excitations from occupied orbitals i, j to virtual orbitals a, b. Its eigenvalues are the
# excitation energies; the oscillator strengths follow from the transition dipole moments.
import numpy as np

from pyfock import Basis, DFT, Integrals, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

hf = DFT(mol, basis, xc='HF', ncores=4)
hf.isDF = False
hf.scf()

nocc = mol.nelectrons // 2
C_occ = hf.mo_coefficients[:, :nocc]
C_vir = hf.mo_coefficients[:, nocc:]
e_occ = hf.mo_energies[:nocc]
e_vir = hf.mo_energies[nocc:]
nvir = len(e_vir)

# (ia|jb) and (ij|ab) from the four-center integrals over basis functions (uv|ls)
eri = Integrals.rys_4c2e_symm(basis)
eri_iajb = np.einsum('uvls,ui,va,lj,sb->iajb', eri, C_occ, C_vir, C_occ, C_vir, optimize=True)
eri_ijab = np.einsum('uvls,ui,vj,la,sb->ijab', eri, C_occ, C_occ, C_vir, C_vir, optimize=True)

A = 2 * eri_iajb - eri_ijab.transpose(0, 2, 1, 3)
A = A.reshape(nocc * nvir, nocc * nvir) + np.diag((e_vir[None, :] - e_occ[:, None]).ravel())
excitation_energies, X = np.linalg.eigh(A)

# Oscillator strengths f = 2/3 * omega * |<0|r|n>|^2
dipole = Integrals.dipole_moment_mat_symm(basis)
dipole_ia = np.einsum('xuv,ui,va->xia', dipole, C_occ, C_vir).reshape(3, nocc * nvir)

hartree_to_ev = 27.211386
print('\nState   Energy (eV)   Oscillator strength')
for n in range(10):
    transition_dipole = np.sqrt(2) * dipole_ia @ X[:, n]
    f = 2 / 3 * excitation_energies[n] * transition_dipole @ transition_dipole
    print(f'{n + 1:5d}   {excitation_energies[n] * hartree_to_ev:11.4f}   {f:19.6f}')
