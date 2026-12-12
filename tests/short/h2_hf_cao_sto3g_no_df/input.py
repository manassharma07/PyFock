"""Hydrogen molecule at 0.518 A: Hartree-Fock energy with STO-3G in Cartesian AOs (CAO).

Hartree-Fock without density fitting. In a minimal basis the orbitals are fixed by symmetry, so the SCF
converges in its first step and the DIIS error vectors vanish; DIIS must not fail on them.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="sto-3g")})

dft = DFT(mol, basis, xc="HF", conv_crit=1.0e-9, ncores=ncores)
dft.isDF = False
dft.scf()
