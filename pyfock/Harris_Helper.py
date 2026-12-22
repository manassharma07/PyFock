"""
The Harris step of subsystem DFT, built from what the converged subsystem calculation already knows.

:func:`pyfock.Embedding_Helper.harris_energy` evaluates the Harris energy of any density matrix. For
the monomolecular expansion of :class:`pyfock.sDFT` most of its work is redundant:

* The density matrix is block-diagonal, so the fit of the density is that of the last cycle: with
  the coefficients known, the Coulomb matrix and the nuclear attraction between the subsystems are
  the matrix of one known potential (:mod:`pyfock.Integrals.intersubsystem_matrix`).
* The blocks within the subsystems (one-electron and Coulomb) are those of the last cycle.
* The exchange-correlation matrix needs one pass over the existing grid partition, with the density
  from the subsystem blocks (:mod:`pyfock.Integrals.eval_xc_whole`).
* The occupied orbitals of the subsystems span nearly the occupied space of the whole system.
  :func:`occupied_eigenvalue_sum` relaxes that space with a few matrix products instead of
  diagonalizing the matrix.

Nothing three-center is stored, and the largest arrays are a few matrices of the size of the basis.
"""
from timeit import default_timer as timer

import numba
import numpy as np
import scipy.linalg
from numba import njit, prange
from threadpoolctl import threadpool_limits

from . import Integrals
from .Integrals.eval_xc_whole import add_whole_system_xc
from .Integrals.intersubsystem_matrix import FittedPotential, add_intersubsystem_matrices
from .Integrals.parallel_helpers import fetch_increment

__all__ = ['harris_energy_of_subsystems', 'occupied_eigenvalue_sum']

_NB = dict(cache=True, nogil=True, error_model='numpy')


# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------
@njit(parallel=True, fastmath=True, **_NB)
def _set_blocks(A, flat, b0, ptr, add):
    """Lower triangles of the diagonal blocks of ``A`` from the flat blocks (set, or added)."""
    for I in prange(b0.shape[0] - 1):
        a = b0[I]
        n = b0[I + 1] - a
        for i in range(n):
            for j in range(i + 1):
                v = flat[ptr[I] + i * n + j]
                A[a + i, a + j] = A[a + i, a + j] + v if add else v


@njit(parallel=True, fastmath=True, **_NB)
def _trace_blocks(A, flat, b0, ptr):
    """``sum_I tr(D_I A_II)`` from the lower triangle of ``A``."""
    out = np.zeros(b0.shape[0] - 1)
    for I in prange(b0.shape[0] - 1):
        a = b0[I]
        n = b0[I + 1] - a
        s = 0.0
        for i in range(n):
            for j in range(i):
                s += 2.0 * flat[ptr[I] + i * n + j] * A[a + i, a + j]
            s += flat[ptr[I] + i * n + i] * A[a + i, a + i]
        out[I] = s
    return out.sum()


@njit(parallel=True, **_NB)
def _add_between_blocks(A, B, block_start):
    """``A[i, j] += B[i, j]`` for ``j`` before the block of ``i``."""
    for i in prange(A.shape[0]):
        for j in range(block_start[i]):
            A[i, j] += B[i, j]


@njit(parallel=True, **_NB)
def _mirror_lower(A):
    """Copy the lower triangle to the upper one, in tiles."""
    n = A.shape[0]
    t = 64
    nt = (n + t - 1) // t
    for bi in prange(nt):
        for bj in range(bi + 1):
            for i in range(bi * t, min(n, (bi + 1) * t)):
                for j in range(bj * t, min(i, (bj + 1) * t)):
                    A[j, i] = A[i, j]


@njit(parallel=True, **_NB)
def _to_orbitals(A, b0, c_flat, c_ptr, nmo, nocc, o0, v0, Aoo, Aov, Avv, max_n, nthreads):
    """
    ``C^T A C`` for the block-diagonal orbital coefficients ``C`` of the subsystems (block ``I``:
    ``nmo[I]`` columns, the first ``nocc[I]`` occupied), sorted into the occupied-occupied,
    occupied-virtual and virtual-virtual parts. ``A`` is given by its lower triangle.
    """
    nsub = nmo.shape[0]
    counter = np.zeros(1, dtype=np.int64)
    for t_ in prange(nthreads):
        b1 = np.empty(max_n * max_n)
        b2 = np.empty(max_n * max_n)
        b3 = np.empty(max_n * max_n)
        while True:
            I = nsub - 1 - fetch_increment(counter)
            if I < 0:
                break
            ni = b0[I + 1] - b0[I]
            mi = nmo[I]
            oi = nocc[I]
            CI = c_flat[c_ptr[I]:c_ptr[I + 1]].reshape(ni, mi)
            for J in range(I + 1):
                nj = b0[J + 1] - b0[J]
                mj = nmo[J]
                oj = nocc[J]
                X = b1[:ni * nj].reshape(ni, nj)
                big = 0.0
                for i in range(ni):
                    for j in range(nj):
                        if I == J and j > i:
                            v = A[b0[I] + j, b0[I] + i]
                        else:
                            v = A[b0[I] + i, b0[J] + j]
                        X[i, j] = v
                        big = max(big, abs(v))
                T = b3[:mi * mj].reshape(mi, mj)
                if big > 0.0:
                    Y = b2[:mi * nj].reshape(mi, nj)
                    np.dot(CI.T, X, Y)
                    np.dot(Y, c_flat[c_ptr[J]:c_ptr[J + 1]].reshape(nj, mj), T)
                else:
                    T[:] = 0.0
                for i in range(oi):
                    for j in range(oj):
                        Aoo[o0[I] + i, o0[J] + j] = T[i, j]
                        Aoo[o0[J] + j, o0[I] + i] = T[i, j]
                    for j in range(oj, mj):
                        Aov[o0[I] + i, v0[J] + j - oj] = T[i, j]
                for i in range(oi, mi):
                    for j in range(oj):
                        Aov[o0[J] + j, v0[I] + i - oi] = T[i, j]
                    for j in range(oj, mj):
                        Avv[v0[I] + i - oi, v0[J] + j - oj] = T[i, j]


@njit(parallel=True, fastmath=True, **_NB)
def _shifted(H, M, shift, out):
    """``out = H - shift M`` (lower triangle; ``out`` in single precision)."""
    for i in prange(H.shape[0]):
        for j in range(i + 1):
            out[i, j] = H[i, j] - shift * M[i, j]


@njit(parallel=True, fastmath=True, **_NB)
def _row_dots(A, B):
    out = np.empty(A.shape[0])
    for i in prange(A.shape[0]):
        s = 0.0
        for j in range(A.shape[1]):
            s += A[i, j] * B[i, j]
        out[i] = s
    return out


@njit(parallel=True, fastmath=True, **_NB)
def _curvature(P, HP, MP, e):
    """``p (H - e M) p`` of every row."""
    out = np.empty(P.shape[0])
    for i in prange(P.shape[0]):
        s = 0.0
        for j in range(P.shape[1]):
            s += P[i, j] * (HP[i, j] - e[i] * MP[i, j])
        out[i] = s
    return out


@njit(parallel=True, fastmath=True, **_NB)
def _add_rows(A, rows, B, x):
    """``A[rows[k]] += x[k] B[k]``."""
    for k in prange(rows.shape[0]):
        Ai = A[rows[k]]
        for j in range(A.shape[1]):
            Ai[j] += x[k] * B[k, j]


@njit(parallel=True, fastmath=True, **_NB)
def _next_direction(P, D, b):
    """``P[i] = D[i] + b[i] P[i]``."""
    for i in prange(P.shape[0]):
        for j in range(P.shape[1]):
            P[i, j] = D[i, j] + b[i] * P[i, j]


# ---------------------------------------------------------------------------------------
# Sum of the occupied eigenvalues
# ---------------------------------------------------------------------------------------
class _NotApplicable(Exception):
    """The occupied orbitals of the subsystems are no usable start (the matrix is diagonalized instead)."""


def _energy_groups(e, widest=0.3, most=6):
    """Split the ascending orbital energies ``e`` into runs of similar ones: at every gap above 1.5 Ha
    first (the core levels that lie closest in relative terms are merged when these are too many), then the
    widest run at its largest gap near the middle, until no run is wider than ``widest`` or there are
    ``most`` of them."""
    cuts = [0] + [int(i) + 1 for i in np.flatnonzero(np.diff(e) > 1.5)] + [len(e)]
    while len(cuts) - 1 > most - 2:
        gaps = [(e[c] - e[c - 1]) / abs(e[c - 1]) for c in cuts[1:-1]]
        del cuts[1 + int(np.argmin(gaps))]
    runs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    while len(runs) < most:
        k = max(range(len(runs)), key=lambda r: e[runs[r][1] - 1] - e[runs[r][0]])
        a, b = runs[k]
        if e[b - 1] - e[a] <= widest:
            break
        d = np.diff(e[a:b])
        mid = 0.5 * (e[a:b - 1] + e[a + 1:b])
        weight = d * (mid - e[a]) * (e[b - 1] - mid)
        c = a + int(np.argmax(weight)) + 1 if d.max() > 0.1 else a + int(np.searchsorted(e[a:b], 0.5 * (e[a] + e[b - 1])))
        c = min(max(c, a + 1), b - 1)
        runs[k:k + 1] = [(a, c), (c, b)]
    return runs


def _lowest_unoccupied(H, M, hov, e0, MZ, factor, tol=1e-7, most=80):
    """
    Lowest eigenvalue in the complement of the relaxed occupied space (Davidson's method with one
    vector; the preconditioner is the Cholesky factor of ``H - s M`` with ``s`` below it).
    """
    potrs = scipy.linalg.lapack.spotrs
    nv = H.shape[0]

    def apply(y):
        a = MZ @ y
        b = hov @ y
        return H @ y - MZ.T @ b - hov.T @ a + MZ.T @ (e0 * a), M @ y + MZ.T @ a

    d = np.diag(H) / np.diag(M)
    y = np.zeros(nv)
    low = np.argsort(d)[:max(1, min(nv, 16))]
    y[low] = 1.0
    y = np.asarray(potrs(factor, (M @ y).astype(np.float32), lower=0)[0], dtype=np.float64)
    V, HV, MV = [], [], []
    e = None
    for _ in range(min(most, nv)):
        for _ in range(2):
            for v, mv in zip(V, MV):
                y -= v * float(mv @ y)
        hy, my = apply(y)
        norm = float(np.sqrt(max(float(y @ my), 1e-300)))
        V.append(y / norm)
        HV.append(hy / norm)
        MV.append(my / norm)
        G = np.array([[float(a @ b) for b in HV] for a in V])
        w, c = np.linalg.eigh(0.5 * (G + G.T))
        e_old, e = e, float(w[0])
        r = sum(x * a for x, a in zip(c[:, 0], HV)) - e * sum(x * a for x, a in zip(c[:, 0], MV))
        y = np.asarray(potrs(factor, r.astype(np.float32), lower=0)[0], dtype=np.float64)
        # the change of the eigenvalue by the next vector is about r . y
        if e_old is not None and abs(e - e_old) < tol and abs(float(r @ y)) < tol:
            break
    return e


def occupied_eigenvalue_sum(matrices, b0, coefficients, nocc, ncores=1, tol_per_orbital=1e-10, direct_below=1000,
                            max_iterations=40, info=None):
    """
    Twice the sum of the lowest ``sum(nocc)`` eigenvalues of ``F C = S C e``.

    The occupied orbitals ``O`` of the subsystems are orthonormalized, their virtual orbitals are
    projected onto the complement (``V``), and the occupied space of ``F`` is written as
    ``O + V Z``. Its energy ``tr[(1 + Z^T M Z)^-1 (O + V Z)^T F (O + V Z)]``, with ``M`` the overlap
    of ``V``, is minimized with conjugate gradients, with a step length of its own for every
    orbital and with ``(F - s M)^-1`` as preconditioner, ``s`` the mean energy of the occupied
    orbitals in a group of similar ones (one Cholesky factor in single precision per group). The
    energy is variational: its error is of second order in that of ``Z``, and the preconditioned
    residual gives an estimate of what is missing, which is added. The overlap between
    neighbouring molecules is small, so three to six iterations suffice; every one consists of matrix
    products, which run at the full speed of all cores, unlike the reduction of a matrix to
    tridiagonal form.

    Matrices below ``direct_below`` functions, and those for which the assumptions fail (the lowest
    unoccupied level is not above the occupied ones), are diagonalized.

    Parameters
    ----------
    matrices : list
        ``[F, S]``, the Kohn-Sham and the overlap matrix ``(n, n)`` (their lower triangles are used). The
        list is emptied and the matrices are destroyed, so that their memory is free again when it is
        not needed any more.
    b0 : (nsub + 1,) int array
        First function of every subsystem.
    coefficients : list of ndarray
        Orbitals of every subsystem ``(n_I, m_I)``, orthonormal, the occupied ones first.
    nocc : (nsub,) int array
        Number of doubly occupied orbitals of every subsystem.
    tol_per_orbital : float
        Accuracy (Hartree) of the result per occupied orbital.

    Returns
    -------
    (float, float or None)
        The sum and the gap between the highest occupied and the lowest unoccupied eigenvalue.
    """
    info = {} if info is None else info
    n = int(matrices[0].shape[0])
    nocc = np.asarray(nocc, dtype=np.int64)
    no = int(nocc.sum())
    if n < no:
        raise ValueError('The basis has fewer functions than occupied orbitals.')
    nmo = np.array([c.shape[1] for c in coefficients], dtype=np.int64)
    if n < int(direct_below) or np.any(nmo < nocc) or int(nmo.sum()) != n or nocc.shape[0] < 2:
        S = matrices.pop()
        return _diagonalize(matrices.pop(), S, no, info)
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    t0 = timer()
    # ---- to the orbitals of the subsystems
    b0 = np.asarray(b0, dtype=np.int64)
    c_ptr = np.zeros(nmo.shape[0] + 1, dtype=np.int64)
    c_ptr[1:] = np.cumsum([c.size for c in coefficients])
    c_flat = np.concatenate([np.ascontiguousarray(c, dtype=np.float64).ravel() for c in coefficients])
    o0 = np.concatenate(([0], np.cumsum(nocc)[:-1])).astype(np.int64)
    v0 = np.concatenate(([0], np.cumsum(nmo - nocc)[:-1])).astype(np.int64)
    nv = int(nmo.sum()) - no
    max_n = int(np.diff(b0).max())

    def split(A):
        oo, ov, vv = np.empty((no, no)), np.empty((no, nv)), np.empty((nv, nv))
        with threadpool_limits(limits=1, user_api='blas'):
            _to_orbitals(A, b0, c_flat, c_ptr, nmo, nocc, o0, v0, oo, ov, vv, max_n, nthreads)
        return oo, ov, vv

    Soo, sov, M = split(matrices.pop())
    Hoo, hov, H = split(matrices.pop())
    # ---- orthonormal occupied orbitals that diagonalize F among themselves, virtual ones projected
    e0, U = scipy.linalg.eigh(Hoo, Soo, driver='gvd')
    hov = U.T @ hov
    sov = U.T @ sov
    es = e0[:, None] * sov
    hov -= es
    es *= 0.5
    es += hov
    syrk, syr2k = scipy.linalg.blas.dsyrk, scipy.linalg.blas.dsyr2k
    # (the row-major matrices are column-major when transposed; the upper triangle there is the lower one here)
    syr2k(-1.0, es.T, sov.T, beta=1.0, c=H.T, overwrite_c=1, lower=0)
    syrk(-1.0, sov.T, beta=1.0, c=M.T, overwrite_c=1, lower=0)
    _mirror_lower(H)
    _mirror_lower(M)
    del es, sov
    info['t_transform'] = timer() - t0
    try:
        return _relax(H, M, hov, e0, no * float(tol_per_orbital), int(max_iterations), info)
    except _NotApplicable as reason:
        info['fallback'] = str(reason)
    A = np.zeros((n, n))
    B = np.zeros((n, n))
    A[np.arange(no), np.arange(no)] = e0
    B[np.arange(no), np.arange(no)] = 1.0
    A[no:, :no] = hov.T
    A[no:, no:] = H
    del H
    B[no:, no:] = M
    del M
    return _diagonalize(A, B, no, info)


def _diagonalize(F, S, no, info, lindep=1e-7):
    """Lowest eigenvalues with LAPACK: with the Cholesky factor of ``S``, or, when the basis is nearly
    linearly dependent, in the space of its eigenvectors with eigenvalues above ``lindep``."""
    t0 = timer()
    n = int(F.shape[0])
    last = min(no, n - 1)
    L, fail = scipy.linalg.lapack.dpotrf(S, lower=1, clean=1)
    if fail == 0:
        # 1 / |S^-1|_1 is a lower bound of the smallest eigenvalue
        norm = float((np.abs(np.tril(S)).sum(axis=0) + np.abs(np.tril(S, -1)).sum(axis=1)).max())
        rcond, _ = scipy.linalg.lapack.dpocon(L, norm, uplo='L')
        fail = int(rcond * norm < lindep)
    del L
    if fail == 0:
        eps = scipy.linalg.eigh(F, S, lower=True, eigvals_only=True, subset_by_index=[0, last], check_finite=False)
    else:
        w, v = scipy.linalg.eigh(S, lower=True)
        keep = w > lindep
        X = v[:, keep] / np.sqrt(w[keep])
        if X.shape[1] < no:
            raise ValueError('The basis has fewer independent functions than occupied orbitals.')
        _mirror_lower(F)
        eps = scipy.linalg.eigh(X.T @ F @ X, eigvals_only=True, subset_by_index=[0, min(no, X.shape[1] - 1)],
                                check_finite=False)
    info['solver'] = 'LAPACK'
    info['t_diagonalize'] = timer() - t0
    return 2.0 * float(np.sum(eps[:no])), (float(eps[no] - eps[no - 1]) if eps.shape[0] > no else None)


def _relax(H, M, hov, e0, tol, max_iterations, info):
    """The minimization of :func:`occupied_eigenvalue_sum`; the arrays with one row per occupied orbital
    (``Z``, its products, the residual, the directions) are stored by rows."""
    potrf, potrs = scipy.linalg.lapack.spotrf, scipy.linalg.lapack.spotrs
    no, nv = hov.shape
    t0 = timer()
    groups = _energy_groups(e0)
    factors = []
    for a, b in groups:
        K = np.empty((nv, nv), dtype=np.float32)
        _shifted(H, M, 0.5 * (e0[a] + e0[b - 1]), K)
        _, fail = potrf(K.T, lower=0, overwrite_a=1, clean=0)
        if fail != 0:
            raise _NotApplicable('an unoccupied level lies below the occupied ones')
        factors.append(K)
    info['t_factor'] = timer() - t0
    t0 = timer()

    def precondition(R):
        D = np.empty_like(R)
        for (a, b), K in zip(groups, factors):
            x = potrs(K.T, np.asfortranarray(R[a:b].T, dtype=np.float32), lower=0, overwrite_b=1)[0]
            D[a:b] = -x.T
        return D

    Z = np.zeros((no, nv))
    HZ = np.zeros((no, nv))
    MZ = np.zeros((no, nv))
    P = None
    R_old = rd_old = None
    products = 0
    for it in range(int(max_iterations) + 1):
        A = Z @ hov.T
        A += A.T + Z @ HZ.T
        A[np.arange(no), np.arange(no)] += e0
        B = Z @ MZ.T
        B[np.arange(no), np.arange(no)] += 1.0
        A = 0.5 * (A + A.T)
        B = 0.5 * (B + B.T)
        E = scipy.linalg.cho_solve(scipy.linalg.cho_factor(B, lower=True), A)
        band = 2.0 * float(np.trace(E))
        R = hov + HZ
        R -= E.T @ MZ
        D = precondition(R)
        rd = _row_dots(R, D)
        missing = 2.0 * float(rd.sum())
        info.setdefault('history', []).append((band, missing))
        if abs(missing) < tol:
            break
        if it == int(max_iterations) or not np.isfinite(band):
            raise _NotApplicable('the iterations did not converge')
        if P is None:
            P = D.copy()
        else:
            change = rd - _row_dots(R_old, D)
            _next_direction(P, D, np.maximum(0.0, change / np.where(rd_old == 0.0, 1.0, rd_old)))
        # orbitals that contribute less than their share of the tolerance keep their coefficients
        rows = np.flatnonzero(np.abs(rd) > 0.05 * tol / no)
        Pa = P if rows.size == no else P[rows]
        HP = Pa @ H
        MP = Pa @ M
        products += int(rows.size)
        curv = _curvature(Pa, HP, MP, np.diag(E)[rows].copy())
        if np.any(curv <= 0.0):
            raise _NotApplicable('an unoccupied level lies below the occupied ones')
        step = -_row_dots(R if rows.size == no else R[rows], Pa) / curv
        _add_rows(Z, rows, Pa, step)
        _add_rows(HZ, rows, HP, step)
        _add_rows(MZ, rows, MP, step)
        R_old, rd_old = R, rd
    info['t_iterations'] = timer() - t0
    t0 = timer()
    homo = float(scipy.linalg.eigh(A, B, eigvals_only=True, subset_by_index=[no - 1, no - 1])[0])
    lumo = _lowest_unoccupied(H, M, hov, e0, MZ, factors[-1].T) if nv > 0 else None
    info['t_gap'] = timer() - t0
    if lumo is not None and lumo <= homo:
        raise _NotApplicable('an unoccupied level lies below the occupied ones')
    info.update(solver='occupied space', iterations=it, matrix_products=products / no, groups=len(groups))
    return band + missing, (None if lumo is None else lumo - homo)


# ---------------------------------------------------------------------------------------
# The Harris energy
# ---------------------------------------------------------------------------------------
def harris_energy_of_subsystems(mol, basis, b0, shell_groups, funcs, sgrid, D_flat, S_flat, H_flat, J_flat, coeff,
                                fit_mol, auxbasis, E_fixed, coefficients, nocc, sao=False, exchange=None, ncores=1,
                                verbose=False):
    """
    Harris energy of the sum of the densities of converged subsystems (see
    :func:`pyfock.Embedding_Helper.harris_energy` for the expression).

    Parameters
    ----------
    mol, basis : Mol, Basis
        The whole system with the atoms and functions of every subsystem consecutive.
    b0, shell_groups : int arrays
        First function of every subsystem and the subsystem of every shell.
    funcs, sgrid : EmbeddingFunctionals, SubsystemGrid
        Functionals (the one of the subsystems is that of the whole system) and grid partition.
    D_flat, S_flat, H_flat, J_flat : ndarray
        Density, overlap, one-electron and Coulomb matrices of the subsystems (flat blocks, all nuclei
        and the total density).
    coeff : ndarray
        Fit coefficients of the total density in ``auxbasis``, the auxiliary basis of ``fit_mol`` (the
        same atoms, in any order).
    E_fixed : float
        Energy terms of the density that do not depend on the functional: one-electron, nuclear
        repulsion and Coulomb energy.
    coefficients, nocc : list of ndarray, int array
        Orbitals of the subsystems (in spherical functions when ``sao``) and their occupied numbers.
    exchange : callable, optional
        For a hybrid functional: returns the exchange matrix of the density in ``basis``.

    Returns
    -------
    dict
        As :func:`pyfock.Embedding_Helper.harris_energy`, with ``info`` (counts of the solver and of the
        integrals).
    """
    tm = {}
    info = {}
    n = int(basis.bfs_nao)
    b0 = np.asarray(b0, dtype=np.int64)
    ptr = np.zeros(b0.shape[0], dtype=np.int64)
    ptr[1:] = np.cumsum(np.diff(b0) ** 2)
    numba.set_num_threads(max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS))))
    # ---- overlap and all terms but exchange-correlation
    t0 = timer()
    S = np.zeros((n, n))
    F = np.zeros((n, n))
    potential = FittedPotential(auxbasis, coeff, fit_mol.coordsBohrs, fit_mol.Zcharges, sao=sao)
    add_intersubsystem_matrices(basis, shell_groups, potential, S, F, ncores=ncores, info=info)
    if getattr(basis, 'has_ecp', False):
        _add_between_blocks(F, Integrals.ecp_mat_symm(basis), np.repeat(b0[:-1], np.diff(b0)))
    _set_blocks(S, S_flat, b0, ptr, False)
    _set_blocks(F, H_flat + J_flat, b0, ptr, False)
    tm['integrals'] = timer() - t0
    # ---- exchange-correlation
    t0 = timer()
    _, Exc = add_whole_system_xc(sgrid, D_flat, funcs, F, ncores=ncores)
    tm['xc'] = timer() - t0
    if exchange is not None:
        t0 = timer()
        K = exchange()
        idx = np.concatenate([(np.arange(b0[I], b0[I + 1])[:, None] * n + np.arange(b0[I], b0[I + 1])).ravel()
                              for I in range(b0.shape[0] - 1)])
        Exc += -0.25 * funcs.exx * float(np.dot(D_flat, np.take(K, idx)))
        F -= 0.5 * funcs.exx * K
        del K
        tm['exchange'] = timer() - t0
    # ---- occupied eigenvalues
    t0 = timer()
    trace = _trace_blocks(F, D_flat, b0, ptr)
    bw = b0
    if sao:
        _mirror_lower(F)
        _mirror_lower(S)
        F = np.ascontiguousarray(basis.cart2sph_operator_blockwise(F))
        S = np.ascontiguousarray(basis.cart2sph_operator_blockwise(S))
        bw = np.concatenate(([0], np.cumsum([c.shape[0] for c in coefficients]))).astype(np.int64)
    matrices = [F, S]
    del F, S
    band, gap = occupied_eigenvalue_sum(matrices, bw, coefficients, nocc, ncores=ncores, info=info)
    tm['eigenvalues'] = timer() - t0
    functional = float(E_fixed) + Exc
    if verbose:
        print('Harris energy: Kohn-Sham matrix of the whole system (' + str(n) + ' basis functions) in '
              + format(sum(tm.values()), '.2f') + ' s (integrals between the subsystems '
              + format(tm['integrals'], '.2f') + ', exchange-correlation ' + format(tm['xc'], '.2f')
              + (', exact exchange ' + format(tm['exchange'], '.2f') if 'exchange' in tm else '')
              + ', eigenvalues ' + format(tm['eigenvalues'], '.2f') + ').', flush=True)
    return {'harris': functional + band - trace, 'functional': functional, 'band': band, 'gap': gap, 'timings': tm,
            'info': info}
