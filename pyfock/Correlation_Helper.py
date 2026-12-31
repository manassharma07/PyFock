"""
What the correlated methods (:mod:`pyfock.MP2`, :mod:`pyfock.CCSD`) share: the orbitals of the Hartree-Fock calculation, the
frozen core, the auxiliary basis set and the density-fitted integrals over the orbitals.

All methods start from vectors ``B_pq`` with ``B_pq . B_rs = (pq|rs)`` in the density-fitting approximation,
``B_pq = L^-1 (Q|pq)`` with the Cholesky factor ``L`` of the metric ``(P|Q)`` of the auxiliary functions. The three-center
integrals over the basis functions are evaluated for a group of shells at a time, into a buffer of fixed size, and transformed to
the orbitals (:func:`half_transform`).

O. Vahtras, J. Almlöf and M. W. Feyereisen, Chem. Phys. Lett. 213, 514 (1993);
F. Weigend and M. Häser, Theor. Chem. Acc. 97, 331 (1997).
"""
import numba
import numpy as np
import scipy.linalg
from numba import njit, prange
from threadpoolctl import threadpool_limits

from .Integrals.df_algo10_helpers import MAX_RYS_ROOTS
from .Integrals.df_algo11_helpers import _compute_pair_rows
from .Integrals.parallel_helpers import fetch_increment

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')

LINE = '-' * 54

SCHWARZ_CUTOFF = 1e-10
"""Threshold of the three-center integrals over the basis functions."""
ROW_BUFFER = 5e8
"""Size (bytes) of the buffer for the three-center integrals over the basis functions."""
CORE_ORBITALS = ((2, 0), (10, 1), (18, 5), (30, 9), (36, 14), (48, 18), (54, 23), (80, 34), (86, 39))
"""``(Z, n)``: elements up to the atomic number ``Z`` have ``n`` core orbitals: the noble gas before them and, from gallium,
indium and thallium on, the filled d (and f) shells below the valence shell."""


class Threads:
    """Context with ``n`` threads for Numba and ``blas`` threads (default: ``n``) for BLAS."""

    def __init__(self, n, blas=None):
        self.n = max(1, min(int(n), int(numba.config.NUMBA_NUM_THREADS)))
        self.nblas = self.n if blas is None else blas

    def __enter__(self):
        self.before = numba.get_num_threads()
        numba.set_num_threads(self.n)
        self.blas = threadpool_limits(limits=self.nblas, user_api='blas')
        return self

    def __exit__(self, *exc):
        self.blas.restore_original_limits()
        numba.set_num_threads(self.before)


# ---------------------------------------------------------------------------------------
# The Hartree-Fock reference
# ---------------------------------------------------------------------------------------
def number_of_core_orbitals(mol):
    """Core orbitals of the molecule that the calculation has (those inside an effective core potential do not count)."""
    ghost = mol.ghost_mask()
    in_ecp = getattr(mol, 'ecp_core_electrons', None)
    total = 0
    for atom, Z in enumerate(mol.element_numbers()):
        if ghost[atom]:
            continue
        ncore = next((n for largest, n in CORE_ORBITALS if Z <= largest), 39)
        total += max(0, ncore - (0 if in_ecp is None else int(in_ecp[atom]) // 2))
    return total


class Orbitals:
    """Coefficients (Cartesian basis functions), energies and numbers of the orbitals of one spin, without the frozen core."""

    def __init__(self, basis, coefficients, energies, occupations, nfrozen):
        occupied = np.asarray(occupations) > 0
        order = np.argsort(~occupied, kind='stable')
        C = np.asarray(coefficients, dtype=np.float64)[:, order]
        if C.shape[0] != basis.bfs_nao:
            C = basis.sph2cart_vector_blockwise(C)
        nocc = int(np.count_nonzero(occupied))
        if nfrozen > nocc:
            raise ValueError(f'{nfrozen} frozen orbitals, but only {nocc} are occupied.')
        self.C = np.ascontiguousarray(C[:, nfrozen:])
        self.energies = np.array(energies, dtype=np.float64)[order][nfrozen:]
        self.nfrozen = nfrozen
        self.nocc = nocc - nfrozen
        self.nvir = C.shape[1] - nocc

    @property
    def e_occ(self):
        return self.energies[:self.nocc]

    @property
    def e_vir(self):
        return self.energies[self.nocc:]

    @property
    def C_occ(self):
        return np.ascontiguousarray(self.C[:, :self.nocc])

    @property
    def C_vir(self):
        return np.ascontiguousarray(self.C[:, self.nocc:])


def reference_orbitals(hf, frozen_core, method):
    """
    The orbitals of the Hartree-Fock calculation ``hf`` (a :class:`~pyfock.DFT` object with ``xc='HF'``), a list with one
    entry for a closed shell and two (alpha, beta) for a spin-polarized calculation. Runs the SCF if that has not been done.
    """
    if not (isinstance(hf.xc, str) and hf.xc == 'HF'):
        raise ValueError(f"{method} needs the orbitals of a Hartree-Fock calculation: DFT(mol, basis, xc='HF').")
    if hf.Total_energy is None:
        hf.scf()
    if not hf.converged:
        raise ValueError(f'The Hartree-Fock calculation has not converged, so {method} cannot start from it.')
    if frozen_core is True:
        nfrozen = number_of_core_orbitals(hf.mol)
    else:
        nfrozen = int(frozen_core)
        if nfrozen < 0:
            raise ValueError('frozen_core is True, False or the number of frozen orbitals.')
    if hf.mo_coefficients is not None:
        spins = [(hf.mo_coefficients, hf.mo_energies, hf.mo_occupations)]
    else:
        spins = [(hf.mo_coefficients_alpha, hf.mo_energies_alpha, hf.mo_occupations_alpha),
                 (hf.mo_coefficients_beta, hf.mo_energies_beta, hf.mo_occupations_beta)]
    arrays = [[x.get() if hasattr(x, 'get') else x for x in spin] for spin in spins]
    if frozen_core is True:
        # an ion can have fewer occupied orbitals than its atoms have core orbitals
        nfrozen = min([nfrozen] + [int(np.count_nonzero(np.asarray(spin[2]) > 0)) for spin in arrays])
    return [Orbitals(hf.basis, *spin, nfrozen) for spin in arrays]


def default_auxbasis(mol, basis):
    """The def2 auxiliary basis set for correlation that belongs to orbitals of this angular momentum: def2-SVP-rifit up to d
    functions, def2-TZVPP-rifit up to f, def2-QZVPP-rifit beyond. Returns ``(Basis, name)``."""
    from .Basis import Basis
    largest = max(basis.shells) - 1
    name = 'def2-SVP-rifit' if largest <= 2 else 'def2-TZVPP-rifit' if largest == 3 else 'def2-QZVPP-rifit'
    return Basis(mol, {'all': Basis.load(mol=mol, basis_name=name)}), name


# ---------------------------------------------------------------------------------------
# Three-center integrals over the orbitals
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _flush(rows, functions, count, nA, C, naux, first, work, X):
    """``X[i, first + ia, Q] += sum_nu C[nu, i] rows[ia, nu, Q]`` for the ``count`` functions nu collected so far."""
    n = C.shape[1]
    if count == 0:
        return
    W = work[:n * count].reshape((n, count))
    part = work[n * count:n * (count + naux)].reshape((n, naux))
    for q in range(count):
        for i in range(n):
            W[i, q] = C[functions[q], i]
    for ia in range(nA):
        np.dot(W, rows[ia, :count], part)
        for i in range(n):
            X[i, first + ia] += part[i]


@njit(parallel=True, **_NB)
def three_center_rows(nthreads, pairs, pair_I, pair_J, offsets, kernel, dims, c2s_flat, c2s_off, sph_off, aux_nsph, rows):
    """
    ``rows[offsets[p] + m n_J + n, Q] = (mu nu|Q)`` with spherical auxiliary functions ``Q``, for the pairs ``p`` of shells in
    ``pairs``: ``mu`` is function m of the shell ``I`` and ``nu`` function n of the shell ``J <= I``.

    ``kernel`` and ``dims`` are the arguments of :func:`_compute_pair_rows`.
    """
    (bfs_coords, bfs_lmn, bfs_nprim, bfs_expnts, bf_coef, shell_off, shell_nbf, shell_l, aux_coords, aux_lmn, aux_nprim,
     aux_expnts, aux_coef, aux_off, aux_nbf, aux_l, Q_pair, Q_aux, threshold, sao, projectors, omega2) = kernel
    maxA, maxC, lmaxA, lmaxC, maxpp = dims[0], dims[1], dims[2], dims[3], dims[4]
    counter = np.zeros(1, np.int64)
    for t in prange(nthreads):
        roots = np.zeros(MAX_RYS_ROOTS)
        weights = np.zeros(MAX_RYS_ROOTS)
        g = np.zeros((3, 2 * lmaxA + 1, lmaxC + 1))
        S = np.zeros((3, lmaxA + 1, lmaxA + 1, lmaxC + 1))
        blk = np.zeros((3, maxA, maxA, maxC))
        ppf = np.zeros((6, maxpp))
        ppi = np.zeros((2, maxpp), np.int64)
        comp = np.zeros((9, max(maxA, maxC)), np.int64)
        part = np.zeros((maxA * maxA, aux_coords.shape[0]))
        while True:
            k = fetch_increment(counter)
            if k >= pairs.shape[0]:
                break
            p = pairs[k]
            I, J = pair_I[p], pair_J[p]
            nJ = shell_nbf[J]
            _compute_pair_rows(I, J, part, bfs_coords, bfs_lmn, bfs_nprim, bfs_expnts, bf_coef, shell_off, shell_nbf,
                               shell_l, aux_coords, aux_lmn, aux_nprim, aux_expnts, aux_coef, aux_off, aux_nbf, aux_l,
                               Q_pair[p], Q_aux, threshold, sao, projectors, omega2, roots, weights,
                               g[0], g[1], g[2], S[0], S[1], S[2], blk[0], blk[1], blk[2],
                               ppf[0], ppf[1], ppf[2], ppf[3], ppf[4], ppf[5], ppi[0], ppi[1],
                               comp[0], comp[1], comp[2], comp[3], comp[4], comp[5], comp[6], comp[7], comp[8])
            for m in range(shell_nbf[I]):
                for n in range(nJ):
                    line = rows[offsets[p] + m * nJ + n]
                    # the kernel returns the lower triangle if both shells are the same
                    r = m * nJ + n if I != J else max(m, n) * (max(m, n) + 1) // 2 + min(m, n)
                    col = 0
                    for K in range(aux_off.shape[0]):
                        nC, nS, s0 = aux_nbf[K], aux_nsph[K], sph_off[K]
                        if Q_pair[p] * Q_aux[K] <= threshold:
                            for s in range(nS):
                                line[s0 + s] = 0.0
                            continue
                        for s in range(nS):
                            acc = 0.0
                            for c in range(nC):
                                acc += c2s_flat[c2s_off[K] + s * nC + c] * part[r, col + c]
                            line[s0 + s] = acc
                        col += nC


@njit(parallel=True, **_NB)
def half_transform(nthreads, shells, first, last, alive, offsets, shell_off, shell_nbf, C, rows, X, collect=48):
    """
    ``X[i, mu, Q] += sum_nu (mu nu|Q) C[nu, i]`` for the integrals ``rows`` of :func:`three_center_rows` with the shells
    ``first <= I < last`` and all ``J <= I``, each of which contributes to the ``mu`` of both shells.

    The threads take the shells of ``mu`` one at a time in the order ``shells`` and transform ``collect`` functions ``nu`` with one
    matrix product. ``X`` is set to zero before the first shells.
    """
    naux = X.shape[2]
    nshells = shell_off.shape[0]
    maxA = shell_nbf.max()
    counter = np.zeros(1, np.int64)
    for t in prange(nthreads):
        collected = np.empty((maxA, collect + maxA, naux))
        functions = np.empty(collect + maxA, np.int64)
        work = np.empty(C.shape[1] * (collect + maxA + naux))
        while True:
            k = fetch_increment(counter)
            if k >= nshells:
                break
            M = shells[k]
            nM = shell_nbf[M]
            if first == 0:
                X[:, shell_off[M]:shell_off[M] + nM] = 0.0
            count = 0
            for N in range(0 if first <= M < last else max(first, M + 1), max(last, M + 1) if first <= M < last else last):
                p = max(M, N) * (max(M, N) + 1) // 2 + min(M, N)
                if not alive[p]:
                    continue
                nN = shell_nbf[N]
                for n in range(nN):
                    functions[count + n] = shell_off[N] + n
                    for m in range(nM):
                        r = m * nN + n if M >= N else n * nM + m
                        collected[m, count + n] = rows[offsets[p] + r]
                count += nN
                if count >= collect:
                    _flush(collected, functions, count, nM, C, naux, shell_off[M], work, X)
                    count = 0
            _flush(collected, functions, count, nM, C, naux, shell_off[M], work, X)


@njit(parallel=True, **_NB)
def second_transform(nthreads, X, Ct, Linv_t, B):
    """``B[i, a, Q] = sum_{mu P} C[mu, a] X[i, mu, P] L^-1[Q, P]``; ``Ct`` and ``Linv_t`` are the transposed matrices. ``B`` can
    be in single precision."""
    n, _, naux = X.shape
    m = Ct.shape[0]
    counter = np.zeros(1, np.int64)
    for t in prange(nthreads):
        half = np.empty((m, naux))
        full = np.empty((m, naux))
        while True:
            i = fetch_increment(counter)
            if i >= n:
                break
            np.dot(Ct, X[i], half)
            np.dot(half, Linv_t, full)
            B[i] = full


class FittedIntegrals:
    """
    The three-center integrals of a basis set and an auxiliary basis set over the orbitals.

    ``naux`` is the number of (spherical) auxiliary functions. Use within :class:`Threads`.
    """

    def __init__(self, basis, auxbasis, nthreads):
        from . import Integrals
        from .Integrals import df_algo11_exchange, df_algo11_helpers
        self.nthreads = nthreads
        self.nbf = basis.bfs_nao
        metric = Integrals.rys_2c2e_symm(auxbasis)
        diagonal = np.sqrt(np.abs(auxbasis.spherical_projection_diagonal(metric)))
        L = df_algo11_exchange.metric_cholesky(auxbasis.cart2sph_operator_blockwise(metric), 'spherical')
        self.Linv_t = np.ascontiguousarray(
            scipy.linalg.solve_triangular(L, np.eye(L.shape[0]), lower=True, check_finite=False).T)
        Q = np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis)))
        # sao=False: the kernel returns Cartesian auxiliary functions, transformed in half_transform
        plan = df_algo11_helpers._plan_metadata(basis, auxbasis, Q, diagonal, SCHWARZ_CUTOFF, False, sao=False,
                                                max_memory_gb=0.0)
        self.kernel = df_algo11_helpers._kernel_args(plan)
        self.dims = plan.dims
        self.spherical_aux = df_algo11_exchange._cart2sph_tables(auxbasis)
        self.naux = self.spherical_aux[-1]
        self.pairs = plan.pair_I, plan.pair_J
        self.alive = np.zeros(len(plan.pair_I), dtype=np.bool_)
        self.alive[plan.work_iter] = True
        cost = np.bincount(plan.work_iter, weights=plan.iter_cost, minlength=len(plan.pair_I))
        self.shell_off, self.shell_nbf = plan.shell_off, plan.shell_nbf
        nshells = len(plan.shell_off)
        work = np.bincount(plan.pair_I[self.alive], weights=self.shell_nbf[plan.pair_J[self.alive]], minlength=nshells)
        work += np.bincount(plan.pair_J[self.alive], weights=self.shell_nbf[plan.pair_I[self.alive]], minlength=nshells)
        self.shells = np.ascontiguousarray(np.argsort(-work * self.shell_nbf, kind='stable').astype(np.int64))
        # groups of shells I whose integrals with all J <= I fit into the buffer
        size = self.shell_nbf[plan.pair_I] * self.shell_nbf[plan.pair_J] * self.alive
        size_of_shell = np.bincount(plan.pair_I, weights=size, minlength=nshells).astype(np.int64)
        limit = max(int(ROW_BUFFER // (8 * self.naux)), int(size_of_shell.max()))
        self.groups = []
        self.offsets = np.zeros(len(plan.pair_I), dtype=np.int64)
        first = 0
        while first < nshells:
            last = first + 1
            while last < nshells and size_of_shell[first:last + 1].sum() <= limit:
                last += 1
            inside = np.flatnonzero((plan.pair_I >= first) & (plan.pair_I < last) & self.alive)
            self.offsets[inside] = np.cumsum(size[inside]) - size[inside]
            self.groups.append((first, last, inside[np.argsort(-cost[inside], kind='stable')].astype(np.int64)))
            first = last
        self.buffer_rows = max(int(size_of_shell[g[0]:g[1]].sum()) for g in self.groups)

    def _half_transform(self, C, X):
        """``X[i, mu, Q] = sum_nu (mu nu|Q) C[nu, i]``; every integral is evaluated once."""
        rows = np.empty((self.buffer_rows, self.naux))
        C = np.ascontiguousarray(C)
        for first, last, pairs in self.groups:
            three_center_rows(self.nthreads, pairs, *self.pairs, self.offsets, self.kernel, self.dims, *self.spherical_aux[:-1],
                              rows)
            half_transform(self.nthreads, self.shells, first, last, self.alive, self.offsets, self.shell_off, self.shell_nbf, C,
                           rows, X)

    def over_orbitals(self, C_left, C_right, dtype=np.float64, max_memory=None):
        """
        ``B[p, q, Q]`` for the orbitals ``C_left`` (p) and ``C_right`` (q).

        The orbitals ``p`` are done in batches whose half-transformed integrals fit into ``max_memory`` bytes; every batch
        evaluates the integrals over the basis functions again.
        """
        n, m = C_left.shape[1], C_right.shape[1]
        B = np.empty((n, m, self.naux), dtype=dtype)
        size = 8 * self.nbf * self.naux
        batch = n if max_memory is None else max(1, min(n, int(max_memory // size)))
        batch = -(-n // max(1, -(-n // batch))) if n else 1
        X = np.empty((batch, self.nbf, self.naux))
        Ct = np.ascontiguousarray(C_right.T)
        with threadpool_limits(limits=1, user_api='blas'):
            for p0 in range(0, n, batch):
                p1 = min(n, p0 + batch)
                self._half_transform(C_left[:, p0:p1], X[:p1 - p0])
                second_transform(self.nthreads, X[:p1 - p0], Ct, self.Linv_t, B[p0:p1])
        return B

    def over_all_orbitals(self, orbitals, dtype):
        """``B[i, q, Q]`` for the occupied orbitals i with all orbitals q, and ``B[a, b, Q]`` for the virtual orbitals in the
        precision ``dtype``, from one evaluation of the integrals over the basis functions."""
        no, nv = orbitals.nocc, orbitals.nvir
        X = np.empty((no + nv, self.nbf, self.naux))
        Bo, Bvv = np.empty((no, no + nv, self.naux)), np.empty((nv, nv, self.naux), dtype=dtype)
        with threadpool_limits(limits=1, user_api='blas'):
            self._half_transform(orbitals.C, X)
            second_transform(self.nthreads, X[:no], np.ascontiguousarray(orbitals.C.T), self.Linv_t, Bo)
            second_transform(self.nthreads, X[no:], np.ascontiguousarray(orbitals.C_vir.T), self.Linv_t, Bvv)
        return Bo, Bvv
