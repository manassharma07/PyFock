"""
Initial density-matrix guesses for the SCF.

SANO: Superposition of Atomic Natural-Orbital densities
--------------------------------------------------------
The SANO guess is PyFock's analogue of the ``minao`` guess of PySCF. The density of every
atom is written as a *diagonal* matrix in the ANO-RCC-MB minimal basis of Roos and
co-workers: the contracted functions of that basis are the natural orbitals of the free
atom, so two electrons go into every closed shell and the electrons of the open shell are
spread evenly over its 2l+1 orbitals. That is the spherically averaged, spin-averaged
atomic density, and no atomic SCF is required to obtain it. Every atomic natural orbital
``a`` is then projected onto the basis of the calculation and the guess density is the
superposition of the occupied projected orbitals::

    c_a = S^{-1} S_cross a,    D = sum_a occ_a f_a^2 c_a c_a^T

with ``S`` the overlap of the calculation basis, ``S_cross`` its overlap with the minimal
basis and ``f_a`` a renormalization factor. Without it (``renormalize=False``) this is
exactly the projected density ``P D_min P^T``. With it (default)
the 2l+1 components of every atomic shell share one factor that restores the norm of the
shell, ``f^2 = (2l+1) / sum_m c_m^T S c_m``, so the guess keeps the electron count of every
atom and stays rotationally invariant. The renormalization matters for atoms carrying an
effective core potential, whose nodeless valence functions can only represent about 93-97 %
of the all-electron valence natural orbitals, and is a no-op (0.1 %) for all-electron atoms.
For ECP atoms the core shells replaced by the potential are left empty.

The guess density is returned in the Cartesian (CAO) representation used inside the SCF.
It is symmetric and positive semidefinite, but not idempotent.

For a spin-polarized calculation (``moments``) the same orbitals are occupied differently for the two spins: the
moment of an atom is made in its open shell first, and what does not fit there takes electrons from the outermost
closed shell or puts them into the next empty one (:func:`spin_shell_occupations`), so chromium with six unpaired
electrons starts as 3d5 4s1.
"""
import time

import numpy as np
import scipy.linalg

from pyfock.Data import Data
from pyfock.Basis import Basis
import pyfock.Integrals as Integrals


SANO_MINIMAL_BASIS = 'ano-rcc-mb'
"""Name of the shipped minimal atomic-natural-orbital basis used by the SANO guess."""

SANO_MAX_Z = 96
"""ANO-RCC(-MB) is available from H to Cm."""


# ---------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------
_REF_SAD_ALMLOF = ('J. Almlöf, K. Faegri Jr., K. Korsell, "Principles for a direct SCF approach to LCAO-MO '
                   'ab-initio calculations", J. Comput. Chem. 3, 385 (1982). doi:10.1002/jcc.540030314')
_REF_SAD_VANLENTHE = ('J. H. Van Lenthe, R. Zwaans, H. J. J. Van Dam, M. F. Guest, "Starting SCF calculations by '
                      'superposition of atomic densities", J. Comput. Chem. 27, 926 (2006). doi:10.1002/jcc.20393')
_REF_ANO_WIDMARK = ('P.-O. Widmark, P.-Å. Malmqvist, B. O. Roos, "Density matrix averaged atomic natural orbital (ANO) '
                    'basis sets for correlated molecular wave functions", Theor. Chim. Acta 77, 291 (1990). '
                    'doi:10.1007/BF01120130')
_REF_ANORCC_ALKALI = ('V. Veryazov, P.-O. Widmark, B. O. Roos, "Relativistic atomic natural orbital type basis sets for the '
                      'alkaline and alkaline-earth atoms ...", Theor. Chem. Acc. 111, 345 (2004). doi:10.1007/s00214-003-0537-0')
_REF_ANORCC_MAIN = ('B. O. Roos, R. Lindh, P.-Å. Malmqvist, V. Veryazov, P.-O. Widmark, "Main group atoms and dimers studied '
                    'with a new relativistic ANO basis set", J. Phys. Chem. A 108, 2851 (2004). doi:10.1021/jp031064+')
_REF_ANORCC_TM = ('B. O. Roos, R. Lindh, P.-Å. Malmqvist, V. Veryazov, P.-O. Widmark, "New relativistic ANO basis sets for '
                  'transition metal atoms", J. Phys. Chem. A 109, 6575 (2005). doi:10.1021/jp0581126')
_REF_ANORCC_LN = ('B. O. Roos, R. Lindh, P.-Å. Malmqvist, V. Veryazov, P.-O. Widmark, A. C. Borin, "New relativistic atomic '
                  'natural orbital basis sets for lanthanide atoms ...", J. Phys. Chem. A 112, 11431 (2008). doi:10.1021/jp803213j')
_REF_ANORCC_AN = ('B. O. Roos, R. Lindh, P.-Å. Malmqvist, V. Veryazov, P.-O. Widmark, "New relativistic ANO basis sets for '
                  'actinide atoms", Chem. Phys. Lett. 409, 295 (2005). doi:10.1016/j.cplett.2005.05.011')
_REF_BSE = ('B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson, T. L. Windus, "A new Basis Set Exchange: an open, '
            'up-to-date resource for the molecular sciences community", J. Chem. Inf. Model. 59, 4814 (2019). '
            'doi:10.1021/acs.jcim.9b00725')
_REF_PYSCF = ('Q. Sun et al., "Recent developments in the PySCF program package", J. Chem. Phys. 153, 024109 (2020). '
              'doi:10.1063/5.0006074 (the ANO projection scheme of its "minao" guess is followed here)')

# Element ranges of the individual ANO-RCC papers (from the Basis Set Exchange reference file).
_ANORCC_PAPER_RANGES = (
    (_REF_ANORCC_ALKALI, {3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88}),
    (_REF_ANORCC_MAIN, set(range(5, 11)) | set(range(13, 19)) | set(range(31, 37)) | set(range(49, 55)) | set(range(81, 87))),
    (_REF_ANORCC_TM, set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))),
    (_REF_ANORCC_LN, set(range(57, 72))),
    (_REF_ANORCC_AN, set(range(89, 97))),
)


def sano_references(nuclear_charges=None):
    """
    References for the SANO guess.

    Parameters
    ----------
    nuclear_charges : iterable of int, optional
        Nuclear charges of the atoms in the calculation. When given, only the ANO-RCC
        papers covering those elements are listed; otherwise all of them are.

    Returns
    -------
    list of str
    """
    refs = [_REF_SAD_ALMLOF, _REF_SAD_VANLENTHE, _REF_ANO_WIDMARK]
    if nuclear_charges is None:
        refs += [ref for ref, _ in _ANORCC_PAPER_RANGES]
    else:
        present = set(int(z) for z in nuclear_charges)
        refs += [ref for ref, elements in _ANORCC_PAPER_RANGES if present & elements]
    return refs


def sano_citation_text(nuclear_charges=None, indent='  '):
    """Human-readable, numbered citation block for the SANO guess."""
    lines = [indent + 'References for the SANO initial guess (please cite):']
    for i, ref in enumerate(sano_references(nuclear_charges), start=1):
        lines.append(indent + ' [%d] %s' % (i, ref))
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------
# Occupations
# ---------------------------------------------------------------------------------------
def shell_occupations(Z, ncore=0, configuration=None):
    """
    Spherically averaged shell occupations of a free atom.

    Parameters
    ----------
    Z : int
        Nuclear charge of the (all-electron) atom.
    ncore : int, optional
        Number of core electrons replaced by an ECP; the corresponding innermost shells get
        occupation zero.
    configuration : sequence, optional
        Electrons per angular momentum ``[s, p, d, f]`` indexed by Z; defaults to
        ``Data.ATOMIC_CONFIGURATION_NRSRHF``.

    Returns
    -------
    dict
        ``{l: [occupation per orbital of the 1st shell of that l, 2nd shell, ...]}`` in
        order of increasing principal quantum number. Closed shells have occupation 2,
        the open shell ``n_open / (2l+1)``, ECP core shells 0.

    Raises
    ------
    ValueError
        For elements beyond Cm or an ECP core size without a tabulated shell structure.
    """
    if configuration is None:
        configuration = Data.ATOMIC_CONFIGURATION_NRSRHF
    if Z < 1 or Z > SANO_MAX_Z:
        raise ValueError('SANO guess: no atomic natural orbitals for Z = %d (available for Z = 1..%d).' % (Z, SANO_MAX_Z))
    if ncore not in Data.ECP_CORE_SHELLS:
        raise ValueError('SANO guess: no core-shell structure tabulated for an ECP with %d core electrons.' % ncore)
    conf = configuration[Z]
    core = Data.ECP_CORE_SHELLS[ncore]
    occ = {}
    for l in range(4):
        nelec = conf[l]
        degen = 2 * l + 1
        ndocc = nelec // (2 * degen)
        nopen = nelec - 2 * degen * ndocc
        shells = [2.0] * ndocc + ([nopen / degen] if nopen > 0 else [])
        if core[l] > len(shells):
            # The ECP swallows a partially occupied shell (does not occur for standard ECPs).
            shells = [0.0] * len(shells)
        else:
            for j in range(core[l]):
                shells[j] = 0.0
        occ[l] = shells
    return occ


def spin_shell_occupations(occ, moment, core_shells=(0, 0, 0, 0), nshells=None):
    """
    Split spherically averaged occupations into alpha and beta ones with a given number of unpaired electrons.

    Half of the ``moment`` electrons change from beta to alpha. They leave the partly filled shells first and then the
    outermost filled one (highest n, then highest l), and they go into the partly filled shells first and then into the
    lowest empty one (n + l, then n). The number of electrons does not change.

    Parameters
    ----------
    occ : dict
        ``{l: [occupation per orbital, ...]}`` of :func:`shell_occupations`.
    moment : float
        Unpaired electrons; a negative one puts the majority into the beta orbitals.
    core_shells : sequence of int, optional
        Shells per angular momentum that an ECP replaces; they are left alone.
    nshells : dict, optional
        ``{l: number of shells}`` the minimal basis has; without it only the shells in ``occ`` are used.

    Returns
    -------
    occ_alpha, occ_beta : dict
        In the format of ``occ``, with entries between 0 and 1.
    moment : float
        The moment that was reached, smaller than the requested one when the shells do not have room for it.
    """
    half = {l: [0.5 * o for o in shells] + [0.0] * max(0, (nshells or {}).get(l, 0) - len(shells))
            for l, shells in occ.items()}
    major = {l: list(v) for l, v in half.items()}
    minor = {l: list(v) for l, v in half.items()}
    shells = [(l + 1 + j, l, j, half[l][j]) for l in half for j in range(core_shells[l], len(half[l]))]
    is_open = [0.0 < f < 1.0 - 1e-12 for _, _, _, f in shells]
    give = [s for s, o in zip(shells, is_open) if o] + sorted([s for s in shells if s[3] >= 1.0 - 1e-12], reverse=True)
    take = [s for s, o in zip(shells, is_open) if o] + sorted([s for s in shells if s[3] == 0.0],
                                                              key=lambda s: (s[0] + s[1], s[0]))
    moved = min(0.5 * abs(moment), sum((2 * l + 1) * f for _, l, _, f in give),
                sum((2 * l + 1) * (1.0 - f) for _, l, _, f in take))
    for chain, target, sign in ((give, minor, -1.0), (take, major, 1.0)):
        left = moved
        for _, l, j, f in chain:
            step = min(left, (2 * l + 1) * (f if sign < 0 else 1.0 - f))
            target[l][j] = min(1.0, max(0.0, f + sign * step / (2 * l + 1)))
            left -= step
    reached = 2.0 * moved
    return (major, minor, reached) if moment >= 0 else (minor, major, -reached)


def free_atom_moments(mol):
    """Unpaired electrons of every atom of ``mol`` as a free, neutral atom (``Data.GROUND_STATE_MULTIPLICITY``); 0 for
    ghost atoms and for elements that are not tabulated."""
    charges = getattr(mol, 'Zcharges_all_electron', mol.Zcharges)
    ghost = mol.ghost_mask()
    return np.array([0.0 if ghost[i] else Data.GROUND_STATE_MULTIPLICITY.get(Data.elementSymbols[int(charges[i])], 1) - 1.0
                     for i in range(mol.natoms)])


def _shell_atoms(basis):
    """Atom index of every shell of ``basis``."""
    return np.asarray([basis.bfs_atoms[o] for o in basis.shell_bfs_offset], dtype=np.int64)


def _atom_shells_by_l(basis, iatom, shell_atoms=None):
    """``{l: [shell indices]}`` of atom ``iatom`` in the order of the basis-set file."""
    if shell_atoms is None:
        shell_atoms = _shell_atoms(basis)
    out = {}
    for k in np.nonzero(shell_atoms == iatom)[0]:
        out.setdefault(int(basis.shells[k]) - 1, []).append(int(k))
    return out


def _shell_occupation_vector(basis, occ_by_atom, shell_atoms=None):
    """Occupation of every shell of ``basis`` (per orbital) from ``{iatom: {l: [...]}}``.

    Within each angular momentum the shells of an atom are filled in file order: the first
    shell gets the occupation of the innermost (most tightly bound) atomic orbital of that l.
    Shells beyond the tabulated ones stay unoccupied."""
    if shell_atoms is None:
        shell_atoms = _shell_atoms(basis)
    occ_shell = np.zeros(basis.nshells)
    for iatom, occ_l in occ_by_atom.items():
        for l, shells in _atom_shells_by_l(basis, iatom, shell_atoms).items():
            occs = occ_l.get(l, [])
            for j, k in enumerate(shells[:len(occs)]):
                occ_shell[k] = occs[j]
    return occ_shell


def _spherical_occupations(basis, occ_shell):
    """Expand per-shell occupations to one entry per real spherical function."""
    degen = 2 * (np.asarray(basis.shells, dtype=np.int64) - 1) + 1
    return np.repeat(occ_shell, degen)


def _solve_spd(S, B):
    """Solve S X = B for a symmetric positive (semi)definite overlap matrix."""
    try:
        c = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
        return scipy.linalg.cho_solve(c, B, check_finite=False)
    except scipy.linalg.LinAlgError:
        # (Nearly) linearly dependent basis: pseudo-inverse with an eigenvalue cutoff.
        w, V = np.linalg.eigh(S)
        keep = w > 1e-10 * w.max()
        return (V[:, keep] / w[keep]) @ (V[:, keep].T @ B)


def _cartesian_to_spherical_columns(P, basis):
    """
    Given coefficients ``P`` (n x ncart) of the Cartesian functions of ``basis``, return the
    coefficients (n x nsph) of its real spherical functions, shell by shell:
    ``Q[:, sph_k] = P[:, cart_k] @ T_l^T`` with ``T_l`` the Cartesian -> spherical transform.
    """
    shells_l = np.asarray(basis.shells, dtype=np.int64) - 1
    nsph = int(np.sum(2 * shells_l + 1))
    Q = np.empty((P.shape[0], nsph))
    isph = 0
    for k in range(basis.nshells):
        l = int(shells_l[k])
        o = int(basis.shell_bfs_offset[k])
        n = int(basis.bfs_nbfshell[k])
        if l <= 1:
            Q[:, isph:isph + n] = P[:, o:o + n]     # s and p: identical in both representations
        else:
            Q[:, isph:isph + 2 * l + 1] = P[:, o:o + n] @ Basis.cart2sph(l).T
        isph += 2 * l + 1
    return Q


# ---------------------------------------------------------------------------------------
# SANO guess
# ---------------------------------------------------------------------------------------
def load_minimal_basis(mol, basis_name=SANO_MINIMAL_BASIS):
    """Minimal atomic-natural-orbital basis of ``mol`` (one block per basis species)."""
    species = []
    for i in range(mol.natoms):
        if mol.basisSpecies[i] not in species:
            species.append(mol.basisSpecies[i])
    text = ''.join(Basis.load(atom=sp, basis_name=basis_name, quiet=True) for sp in species)
    return Basis(mol, {'all': text})


def sano_dmat(mol, basis, S=None, configuration=None, renormalize=True, moments=None):
    """
    Superposition of atomic natural-orbital densities (SANO) guess density matrix.

    Parameters
    ----------
    mol : Mol
        Molecule. Ghost atoms contribute no density; ECP atoms have their core shells empty.
    basis : Basis
        Basis of the calculation (Cartesian representation).
    S : ndarray, optional
        Overlap matrix of ``basis`` in the CAO representation; computed when not given. A CuPy
        array moves the solve and the matrix products to the GPU (the result is still a NumPy array).
    configuration : sequence, optional
        Atomic configurations, see :func:`shell_occupations`.
    renormalize : bool, optional
        Renormalize the projected atomic natural orbitals shell by shell in the calculation
        basis (default), which gives exactly the electron count of the molecule. With
        ``False`` the plain projected density of PySCF's ``minao`` guess is returned.
    moments : sequence of float, optional
        Unpaired electrons of every atom (negative: majority of beta electrons), for a spin-polarized
        calculation (:func:`spin_shell_occupations`).

    Returns
    -------
    dmat : ndarray, shape (nbf, nbf)
        Guess density matrix in the CAO representation; with ``moments`` a pair of them, alpha and beta.
    info : dict
        ``nelectrons`` (electrons of the molecule), ``nelectrons_guess`` (trace of DS),
        ``nelectrons_projected`` (trace of DS before the renormalization, i.e. the part of
        the atomic orbitals the calculation basis can represent), ``species``,
        ``nuclear_charges``, ``minimal_basis``, ``renormalized``, ``time`` in seconds, and with
        ``moments`` the ones the atomic shells have room for (``moments``).

    Raises
    ------
    ValueError
        For elements beyond Cm or an ECP core size that is not tabulated.
    """
    t_start = time.perf_counter()
    natoms = mol.natoms
    Z_all = list(getattr(mol, 'Zcharges_all_electron', mol.Zcharges))
    ncore = list(getattr(mol, 'ecp_core_electrons', [0] * natoms))

    occ_by_atom = {}
    species, nuclear_charges = [], []
    for i in range(natoms):
        if mol.atomicSpecies[i] == 'Ghost' or Z_all[i] == 0:
            continue
        if Z_all[i] > SANO_MAX_Z:
            raise ValueError('SANO guess: element %s (Z = %d) is beyond Cm, no atomic natural orbitals available.'
                             % (mol.atomicSpecies[i], Z_all[i]))
        occ_by_atom[i] = shell_occupations(int(Z_all[i]), int(ncore[i]), configuration)
        nuclear_charges.append(int(Z_all[i]))
        if mol.atomicSpecies[i] not in species:
            species.append(mol.atomicSpecies[i])

    nbf = basis.bfs_nao
    if moments is not None and _is_cupy(S):
        raise NotImplementedError('The spin-polarized SANO guess is evaluated on the CPU.')
    if _is_cupy(S):
        # GPU calculation: the overlap matrix is on the device already, and so is the dense algebra
        return _sano_dmat_cupy(mol, basis, S, occ_by_atom, species, nuclear_charges, renormalize, t_start)
    if S is None:
        S = Integrals.overlap_mat_symm(basis)
    S = np.asarray(S, dtype=np.float64)

    mb = load_minimal_basis(mol)
    shell_atoms = _shell_atoms(mb)
    spin_occ = None
    if moments is None:
        occ = _spherical_occupations(mb, _shell_occupation_vector(mb, occ_by_atom, shell_atoms))
    else:
        moments = np.array(moments, dtype=np.float64)
        spin_by_atom = ({}, {})
        for i, occ_l in occ_by_atom.items():
            nshells = {l: len(shells) for l, shells in _atom_shells_by_l(mb, i, shell_atoms).items()}
            spin_by_atom[0][i], spin_by_atom[1][i], moments[i] = spin_shell_occupations(
                occ_l, moments[i], Data.ECP_CORE_SHELLS[int(ncore[i])], nshells)
        spin_occ = [_spherical_occupations(mb, _shell_occupation_vector(mb, o, shell_atoms)) for o in spin_by_atom]
        occ = spin_occ[0] + spin_occ[1]
    occupied = occ > 0
    degen = 2 * (np.asarray(mb.shells, dtype=np.int64) - 1) + 1
    shell_of_function = np.repeat(np.arange(mb.nshells), degen)[occupied]

    dmat = np.zeros((nbf, nbf))
    dmats_spin = None if spin_occ is None else (np.zeros((nbf, nbf)), np.zeros((nbf, nbf)))
    nelec_projected = 0.0
    if np.any(occupied):
        # Atomic natural orbitals as orbitals of the calculation basis: c = S^{-1} S_cross a
        S_cross = Integrals.cross_overlap_mat_symm(basis, mb)
        P = _solve_spd(S, S_cross)
        Q = _cartesian_to_spherical_columns(P, mb)[:, occupied]
        occ_q = occ[occupied]
        norms2 = np.einsum('ij,ij->j', Q, S @ Q)
        nelec_projected = float(np.dot(occ_q, norms2))
        if renormalize:
            # one factor per shell: the norm summed over its 2l+1 components is rotationally
            # invariant, the norms of the individual components are not
            shell_norm2 = np.zeros(mb.nshells)
            shell_count = np.zeros(mb.nshells)
            np.add.at(shell_norm2, shell_of_function, norms2)
            np.add.at(shell_count, shell_of_function, 1.0)
            Q = Q * np.sqrt(shell_count[shell_of_function] / shell_norm2[shell_of_function])
        if spin_occ is None:
            dmat = (Q * occ_q) @ Q.T
            dmat = 0.5 * (dmat + dmat.T)
        else:
            dmats_spin = tuple((Q * o[occupied]) @ Q.T for o in spin_occ)
            dmats_spin = tuple(0.5 * (d + d.T) for d in dmats_spin)
            dmat = dmats_spin[0] + dmats_spin[1]

    info = {
        'nelectrons': int(mol.nelectrons),
        'nelectrons_guess': float(np.einsum('ij,ji->', dmat, S)),
        'nelectrons_projected': nelec_projected,
        'species': species,
        'nuclear_charges': nuclear_charges,
        'minimal_basis': SANO_MINIMAL_BASIS.upper(),
        'renormalized': bool(renormalize),
        'time': time.perf_counter() - t_start,
    }
    if dmats_spin is not None:
        info['moments'] = moments
        return dmats_spin, info
    return dmat, info


def _is_cupy(array):
    try:
        import cupy as cp
    except ImportError:
        return False
    return isinstance(array, cp.ndarray)


def _cartesian_to_spherical_matrix(basis):
    """``T`` (ncart x nsph) with ``_cartesian_to_spherical_columns(P, basis) == P @ T``."""
    shells_l = np.asarray(basis.shells, dtype=np.int64) - 1
    nsph = int(np.sum(2 * shells_l + 1))
    T = np.zeros((basis.bfs_nao, nsph))
    isph = 0
    for k in range(basis.nshells):
        l = int(shells_l[k])
        o = int(basis.shell_bfs_offset[k])
        n = int(basis.bfs_nbfshell[k])
        T[o:o + n, isph:isph + 2 * l + 1] = np.eye(n) if l <= 1 else Basis.cart2sph(l).T
        isph += 2 * l + 1
    return T


def _sano_dmat_cupy(mol, basis, S, occ_by_atom, species, nuclear_charges, renormalize, t_start):
    """
    :func:`sano_dmat` with the overlap matrix ``S`` on the device: the solve with ``S`` (Cholesky,
    eigenvalue cutoff for a (nearly) singular ``S`` as on the host) and the products run on the GPU,
    which on the host cost seconds for a few thousand basis functions.  The cross overlap with the
    minimal basis stays a host integral.  Returns the density matrix as a NumPy array, like the host
    function, and equal to it up to rounding.
    """
    import cupy as cp
    import cupyx
    from cupyx.scipy.linalg import solve_triangular
    nbf = basis.bfs_nao
    S = cp.asarray(S, dtype=cp.float64)
    mb = load_minimal_basis(mol)
    occ = _spherical_occupations(mb, _shell_occupation_vector(mb, occ_by_atom, _shell_atoms(mb)))
    occupied = occ > 0
    degen = 2 * (np.asarray(mb.shells, dtype=np.int64) - 1) + 1
    shell_of_function = np.repeat(np.arange(mb.nshells), degen)[occupied]

    dmat = np.zeros((nbf, nbf))
    nelec_projected = 0.0
    nelec_guess = 0.0
    if np.any(occupied):
        B = cp.asarray(Integrals.cross_overlap_mat_symm(basis, mb))
        try:
            with cupyx.errstate(linalg='raise'):
                L = cp.linalg.cholesky(S)
            if not bool(cp.isfinite(L.diagonal()).all()):
                raise np.linalg.LinAlgError('non-finite Cholesky factor')
            U = L.T                      # column-major upper factor: the layout cuBLAS trsm reads
            L = None
            P = solve_triangular(U, solve_triangular(U, B, trans='T', lower=False), trans='N', lower=False)
            U = None
        except np.linalg.LinAlgError:
            # (Nearly) linearly dependent basis: pseudo-inverse with an eigenvalue cutoff.
            w, V = cp.linalg.eigh(S)
            keep = w > 1e-10 * w.max()
            P = (V[:, keep] / w[keep]) @ (V[:, keep].T @ B)
            w = V = None
        Q = (P @ cp.asarray(_cartesian_to_spherical_matrix(mb)))[:, cp.asarray(np.flatnonzero(occupied))]
        P = B = None
        occ_q = occ[occupied]
        norms2 = cp.asnumpy((Q * (S @ Q)).sum(axis=0))
        nelec_projected = float(np.dot(occ_q, norms2))
        if renormalize:
            shell_norm2 = np.zeros(mb.nshells)
            shell_count = np.zeros(mb.nshells)
            np.add.at(shell_norm2, shell_of_function, norms2)
            np.add.at(shell_count, shell_of_function, 1.0)
            Q = Q * cp.asarray(np.sqrt(shell_count[shell_of_function] / shell_norm2[shell_of_function]))
        D = (Q * cp.asarray(occ_q)) @ Q.T
        D = 0.5 * (D + D.T)
        nelec_guess = float((D * S.T).sum())
        dmat = cp.asnumpy(D)
        D = Q = None

    info = {
        'nelectrons': int(mol.nelectrons),
        'nelectrons_guess': nelec_guess,
        'nelectrons_projected': nelec_projected,
        'species': species,
        'nuclear_charges': nuclear_charges,
        'minimal_basis': SANO_MINIMAL_BASIS.upper(),
        'renormalized': bool(renormalize),
        'time': time.perf_counter() - t_start,
    }
    return dmat, info


def project_dmat(dmat, basis_from, basis_to, S_to=None):
    """
    Project a density matrix from one basis onto another (both CAO):
    ``D_to = P D_from P^T`` with ``P = S_to^{-1} <to|from>``.

    Useful for starting a calculation from the converged density of a smaller basis or of a
    slightly different geometry. The projected density keeps its electron count only to the
    extent that the source functions lie in the span of the target basis.
    """
    if S_to is None:
        S_to = Integrals.overlap_mat_symm(basis_to)
    S_cross = Integrals.cross_overlap_mat_symm(basis_to, basis_from)
    P = _solve_spd(np.asarray(S_to, dtype=np.float64), S_cross)
    D = (P @ np.asarray(dmat, dtype=np.float64)) @ P.T
    return 0.5 * (D + D.T)
