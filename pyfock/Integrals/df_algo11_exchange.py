"""
RI Hartree-Fock exchange (and Coulomb) from the ``DF_algo=11`` shell-pair blocks.

:mod:`~pyfock.Integrals.df_algo11_helpers` stores the screened three-center
integrals ``(ij|P)`` as one row block per significant shell pair.  For exact
exchange the metric has to be applied to the auxiliary index once, because a
per-iteration solve would cost ``naux^2 * nao * nocc``.  After the integral build
this module therefore converts the blocks into

    ``B[r, Q] = sum_P (ij|P) [L^-T]_PQ``,   ``(P|Q) = L L^T``,

one row ``r`` per stored (and strict-Schwarz-active) function pair ``i >= j``.
In SAO mode the fit space is the *true spherical* auxiliary basis: the stored
pseudo-Cartesian shells are contracted with the Cartesian-to-spherical matrices
while the rows are filled and the metric is the spherical one, so no ``1e-12``
regularization is needed and the aux dimension is the spherical count.

Row order.  The rows are sorted by ``(i, j)``, so the rows of one function ``i``
(its *own* rows, partners ``j <= i``) form one contiguous block of ``B`` that BLAS
can read in place.  The rows in which ``i`` is the smaller index (``(k, i)``,
``k > i``; its *partner* rows) are scattered over the blocks of the ``k``; they are
either copied once into a second, partner-ordered array ``P`` (one extra copy of
``B``, used when memory allows) or gathered on the fly in every iteration.

Per SCF iteration:

* Coulomb: ``gamma_Q = sum_r w_r D_r B[r, Q]`` (``w = 1`` for ``i == j``, else ``2``),
  ``J_r = sum_Q B[r, Q] gamma_Q`` (no metric solve: the rows are orthonormalized),
  and the DF Coulomb energy term ``gamma . gamma``.  Identical to the algorithm-11
  ``gamma -> Cholesky solve -> J`` path up to rounding.
* Exchange with the occupied density factor ``D = F F^T`` (``nocc`` columns):
  ``K_ij = sum_{Q,o} X[i, Q, o] X[j, Q, o]``, ``X[i, Q, o] = sum_k B[(ik), Q] F[k, o]``.
  The auxiliary index is processed in blocks.  Within a block the half transform is
  one DGEMM per function ``i`` over its own rows (a contiguous row range of ``B``)
  plus one over its partner rows (``P`` or a gathered slab), ``U^T @ F[partners]``,
  with the pair sparsity built in.  The threads of a Numba loop take the functions one
  at a time, the largest first, and call single-threaded BLAS:
  the many medium-sized DGEMMs thread far better this way than through the threading of
  the BLAS library, and unlike Python threads they do not wait for the interpreter
  between the calls.  The block is finished with ``K += X X^T`` split over the threads
  along the contracted ``(Q, o)`` axis (every thread computes one partial ``K`` by
  ``dsyrk``; the partial matrices are summed at the end).

Memory: ``B`` holds every active pair (``nrows * naux * 8`` bytes, comparable to
the algorithm-11 blocks it replaces) and ``P``, when stored, the same again minus
the diagonal rows; the per-block work buffers are bounded by
``DFAlgo11Exchange.block_memory_bytes`` (512 MB default).

Nuclear gradient (:class:`~pyfock.DFT_Grad`).  The same rows, kept raw
(``build_exchange(..., orthonormalize=False)``), give the occupied blocks of the
fitted pair densities, ``Y_P = F^T c^P F`` with ``c^P = (P|Q)^-1 (Q|ij)``, by the
half transform above, one more DGEMM per auxiliary function and one Cholesky solve
of the small ``(naux, nocc^2)`` block (:func:`occupied_fit_blocks`).  The rows are
then overwritten with the three-center weights ``Gamma^P_ij = (F Y_P F^T)_ij`` of
their own function pairs (:func:`gradient_rows`), which the derivative kernel of
:func:`~pyfock.Integrals.df_algo12_grad.grad_contract_rows` contracts; the gradient
needs no memory beyond that of the rows.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numba
from numba import njit, prange
import scipy.linalg

from .df_algo10_helpers import STRICT_PAIR_CUTOFF
from .parallel_helpers import fetch_increment

__all__ = ['DFAlgo11Exchange', 'build_exchange', 'gamma_from_exchange', 'J_from_exchange', 'K_from_exchange',
           'metric_cholesky', 'occupied_fit_blocks', 'gradient_rows']


class DFAlgo11Exchange:
    """
    Orthonormalized three-center rows and the bookkeeping for the exchange build.

    Attributes of general interest
    ------------------------------
    nao, naux, nrows : int
        Orbital functions, fit functions (Cartesian aux for CAO, spherical for SAO),
        stored function pairs.
    B : (nrows, naux) ndarray    rows sorted by ``(row_mu, row_nu)``
    row_mu, row_nu : (nrows,) int64   function indices of each row, ``mu >= nu``
    own_ptr : (nao + 1,) int64   rows ``own_ptr[i]:own_ptr[i+1]`` are the own rows of ``i``
    partner_ptr, partner_row, partner_idx : int64 arrays
        CSR over ``i`` of its partner rows (row index into ``B`` and the partner ``k > i``).
    P : (n_partner_rows, naux) ndarray or None
        The partner rows copied in partner order (``P[partner_ptr[i]:partner_ptr[i+1]]``
        belongs to ``i``); ``None`` when they are gathered on the fly.
    memory_gb : float
    block_memory_bytes : int          budget for the per-aux-block work buffers
    store_partner_slabs : bool or None
        Class-level default for :func:`build_exchange`: ``None`` decides from the
        available memory, ``True``/``False`` force the choice.
    """
    block_memory_bytes = 512 * 1024 * 1024
    store_partner_slabs = None

    def __init__(self):
        self.B = None
        self.P = None

    @property
    def memory_gb(self):
        total = 0.0 if self.B is None else self.B.nbytes
        if self.P is not None:
            total += self.P.nbytes
        return total / 1e9

    def summary(self):
        extra = (', partner rows stored (%.3f GB)' % (self.P.nbytes / 1e9) if self.P is not None
                 else ', partner rows gathered per iteration')
        return ('RI-HF (DF_algo=11): %d function pairs x %d %s fit functions, orthonormalized rows %.3f GB'
                % (self.nrows, self.naux, self.fit_space, 0.0 if self.B is None else self.B.nbytes / 1e9) + extra)

    def aux_block_size(self, nocc, block_memory_bytes=None, nthreads=None):
        """Auxiliary functions per block so that the half-transformed block and the per-thread buffers fit the budget."""
        budget = self.block_memory_bytes if block_memory_bytes is None else int(block_memory_bytes)
        nthreads = max(1, int(numba.get_num_threads() if nthreads is None else nthreads))
        nocc = max(int(nocc), 1)
        longest = int(max(np.diff(self.own_ptr).max(initial=0), self.max_partner_rows))
        # rows of all fit functions are read in place, those of a block are copied by every thread
        for block, rows in ((self.naux, 0 if self.P is not None else longest), (self.naux - 1, longest)):
            per_function = 8 * (self.nao * nocc + nthreads * (nocc + rows))
            if budget // per_function >= block:
                break
        return int(max(1, min(self.naux, budget // per_function)))


# ----------------------------------------------------------------------------
# Numba kernels
# ----------------------------------------------------------------------------
@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _count_active_rows(work, pair_I, pair_J, shell_off, shell_nbf, sqrt4, strict):
    counts = np.zeros(work.shape[0], dtype=np.int64)
    for w in prange(work.shape[0]):
        p = work[w]
        I = pair_I[p]
        J = pair_J[p]
        a0 = shell_off[I]
        b0 = shell_off[J]
        nA = shell_nbf[I]
        nB = shell_nbf[J]
        diag = I == J
        c = 0
        for ia in range(nA):
            ibmax = ia + 1 if diag else nB
            for ib in range(ibmax):
                if strict:
                    s = sqrt4[a0 + ia, b0 + ib]
                    if s * s < STRICT_PAIR_CUTOFF:
                        continue
                c += 1
        counts[w] = c
    return counts


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _active_pairs(work, row_start, pair_I, pair_J, shell_off, shell_nbf, sqrt4, strict, mu, nu):
    """Function indices ``(i >= j)`` of every active row, in work-item order."""
    for w in prange(work.shape[0]):
        p = work[w]
        I = pair_I[p]
        J = pair_J[p]
        a0 = shell_off[I]
        b0 = shell_off[J]
        nA = shell_nbf[I]
        nB = shell_nbf[J]
        diag = I == J
        r = row_start[w]
        for ia in range(nA):
            ibmax = ia + 1 if diag else nB
            for ib in range(ibmax):
                if strict:
                    s = sqrt4[a0 + ia, b0 + ib]
                    if s * s < STRICT_PAIR_CUTOFF:
                        continue
                mu[r] = a0 + ia
                nu[r] = b0 + ib
                r += 1


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _fill_rows(work, pair_I, pair_J, pair_offset, pair_nrows, pair_ncols, values,
               shell_off, shell_nbf, sqrt4, strict, Q_pair, Q_aux, aux_off, aux_nbf, threshold,
               sao, c2s_flat, c2s_off, sph_off, aux_nsph, row_of, R):
    """Expand the block columns of every active row ``(i, j)`` into row ``row_of[i, j]`` of the (pre-zeroed) ``R``."""
    nsh_aux = aux_off.shape[0]
    for w in prange(work.shape[0]):
        p = work[w]
        I = pair_I[p]
        J = pair_J[p]
        a0 = shell_off[I]
        b0 = shell_off[J]
        nA = shell_nbf[I]
        nB = shell_nbf[J]
        diag = I == J
        nr = pair_nrows[p]
        nc = pair_ncols[p]
        o = pair_offset[p]
        rows = values[o:o + nr * nc].reshape((nr, nc))
        Qp = Q_pair[p]
        for ia in range(nA):
            ibmax = ia + 1 if diag else nB
            for ib in range(ibmax):
                i = a0 + ia
                j = b0 + ib
                if strict:
                    s = sqrt4[i, j]
                    if s * s < STRICT_PAIR_CUTOFF:
                        continue
                rloc = (ia * (ia + 1)) // 2 + ib if diag else ia * nB + ib
                r = row_of[i, j]
                col = 0
                for K in range(nsh_aux):
                    if Qp * Q_aux[K] > threshold:
                        nC = aux_nbf[K]
                        if sao:
                            nS = aux_nsph[K]
                            c0 = c2s_off[K]
                            s0 = sph_off[K]
                            for s in range(nS):
                                acc = 0.0
                                for c in range(nC):
                                    acc += c2s_flat[c0 + s * nC + c] * rows[rloc, col + c]
                                R[r, s0 + s] = acc
                        else:
                            k0 = aux_off[K]
                            for c in range(nC):
                                R[r, k0 + c] = rows[rloc, col + c]
                        col += nC


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _row_density(dmat, row_mu, row_nu):
    """d_r = D_ij (i == j) or D_ij + D_ji (i != j): the weights of the double sum over i, j."""
    d = np.empty(row_mu.shape[0])
    for r in prange(row_mu.shape[0]):
        i = row_mu[r]
        j = row_nu[r]
        d[r] = dmat[i, j] if i == j else dmat[i, j] + dmat[j, i]
    return d


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _scatter_symmetric(jrows, row_mu, row_nu, nao):
    J = np.zeros((nao, nao))
    for r in prange(row_mu.shape[0]):
        i = row_mu[r]
        j = row_nu[r]
        J[i, j] = jrows[r]
        J[j, i] = jrows[r]
    return J


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _copy_rows(B, rows, out):
    """``out[k, :] = B[rows[k], :]`` (the stored partner rows)."""
    for k in prange(rows.shape[0]):
        out[k, :] = B[rows[k], :]


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _select_columns(R, columns):
    out = np.empty((R.shape[0], columns.shape[0]))
    for r in prange(R.shape[0]):
        for c in range(columns.shape[0]):
            out[r, c] = R[r, columns[c]]
    return out


@njit(cache=True, nogil=True, boundscheck=False, inline='always')
def _fit_rows(B, rows, r0, r1, Q0, nb, slab):
    """Rows ``rows[r0:r1]`` (``r0:r1`` with an empty ``rows``) of ``B`` for the fit functions ``Q0:Q0 + nb``, copied."""
    U = slab[:r1 - r0]
    for r in range(r0, r1):
        U[r - r0, :] = B[rows[r] if rows.shape[0] else r, Q0:Q0 + nb]
    return U


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _half_transform(B, P, own_ptr, partner_ptr, partner_row, F_own, F_partner, order, counter, nthreads, longest, Q0, nb,
                    X):
    """
    ``X[i, q, o] = sum_k B[(ik), Q0 + q] F[k, o]`` over the own and the partner rows of every function ``i``;
    ``F_own`` and ``F_partner`` are the rows of ``F`` in the order of these. An empty ``P``: the partner rows are
    gathered from ``B``. The threads take the functions one at a time from the shared ``counter`` in the order
    ``order``.
    """
    nocc = X.shape[2]
    whole = nb == B.shape[1]
    in_place = np.empty(0, dtype=np.int64)
    for _ in prange(nthreads):
        part = np.empty((nb, nocc))
        slab = np.empty((0 if whole and P.shape[0] else longest, nb))
        while True:
            w = fetch_increment(counter)
            if w >= order.shape[0]:
                break
            i = order[w]
            r0, r1 = own_ptr[i], own_ptr[i + 1]
            if r1 == r0:
                X[i] = 0.0
            elif whole:
                np.dot(B[r0:r1].T, F_own[r0:r1], X[i])
            else:
                np.dot(_fit_rows(B, in_place, r0, r1, Q0, nb, slab).T, F_own[r0:r1], X[i])
            r0, r1 = partner_ptr[i], partner_ptr[i + 1]
            if r1 == r0:
                continue
            if not P.shape[0]:
                np.dot(_fit_rows(B, partner_row, r0, r1, Q0, nb, slab).T, F_partner[r0:r1], part)
            elif whole:
                np.dot(P[r0:r1].T, F_partner[r0:r1], part)
            else:
                np.dot(_fit_rows(P, in_place, r0, r1, Q0, nb, slab).T, F_partner[r0:r1], part)
            X[i] += part


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _sum_symmetric(parts):
    """The sum of the symmetric matrices ``parts[t]``."""
    nparts, nao, _ = parts.shape
    total = np.empty((nao, nao))
    for b in prange(nparts):
        for i in range(b, nao, nparts):
            row = np.zeros(i + 1)
            for t in range(nparts):
                for j in range(i + 1):
                    row[j] += parts[t, i, j]
            for j in range(i + 1):
                total[i, j] = total[j, i] = row[j]
    return total


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _occupied_blocks(Ft, X, Q0, Y, nthreads):
    """``Y[Q0 + q] = F^T X[:, q, :]``."""
    nao, nb, nocc = X.shape
    for b in prange(nthreads):
        Xq = np.empty((nao, nocc))
        for q in range(b * nb // nthreads, (b + 1) * nb // nthreads):
            for i in range(nao):
                Xq[i, :] = X[i, q, :]
            np.dot(Ft, Xq, Y[Q0 + q])


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _fold_left(factor, Yt, U, nthreads):
    """``U = F Y``, split over the rows of ``F``."""
    nao = factor.shape[0]
    for b in prange(nthreads):
        i0, i1 = b * nao // nthreads, (b + 1) * nao // nthreads
        if i1 > i0:
            np.dot(factor[i0:i1], Yt, U[i0:i1])


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _write_weights(B, own_ptr, F_own, U, scale, d_rows, coeff, order, counter, nthreads, Q0):
    """``B[(ij), Q0 + q] = scale sum_b F[j, b] U[i, q, b] + D_ij c[Q0 + q]`` for the own rows of every function ``i``
    (no second term with an empty ``coeff``); functions as in :func:`_half_transform`."""
    nb = U.shape[1]
    for _ in prange(nthreads):
        while True:
            w = fetch_increment(counter)
            if w >= order.shape[0]:
                break
            i = order[w]
            r0, r1 = own_ptr[i], own_ptr[i + 1]
            if r1 == r0:
                continue
            weights = np.dot(F_own[r0:r1], U[i].T)
            for r in range(r0, r1):
                for q in range(nb):
                    B[r, Q0 + q] = scale * weights[r - r0, q]
                if coeff.shape[0]:
                    for q in range(nb):
                        B[r, Q0 + q] += d_rows[r] * coeff[Q0 + q]


# ----------------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------------
def _cart2sph_tables(auxbasis):
    """Packed per-shell Cartesian->spherical matrices of the auxiliary basis."""
    from ..Basis import Basis  # local import: Basis imports Numba kernels of its own
    nsh = auxbasis.nshells
    mats = [np.ascontiguousarray(Basis.cart2sph(int(auxbasis.shells[K]) - 1), dtype=np.float64) for K in range(nsh)]
    aux_nsph = np.array([m.shape[0] for m in mats], dtype=np.int64)
    ncart = np.array([m.shape[1] for m in mats], dtype=np.int64)
    if not np.array_equal(ncart, np.asarray(auxbasis.bfs_nbfshell, dtype=np.int64)):
        raise ValueError('cart2sph tables do not match the auxiliary shell sizes')
    c2s_off = np.zeros(nsh + 1, dtype=np.int64)
    c2s_off[1:] = np.cumsum(aux_nsph * ncart)
    c2s_flat = np.concatenate([m.ravel() for m in mats]) if nsh else np.zeros(0)
    sph_off = np.zeros(nsh + 1, dtype=np.int64)
    sph_off[1:] = np.cumsum(aux_nsph)
    return c2s_flat, c2s_off[:-1], sph_off[:-1], aux_nsph, int(sph_off[-1])


def _partner_structures(ex, store_partner_slabs):
    """
    CSR of the own rows (by ``row_mu``, already contiguous in the sorted row order) and of the
    partner rows (rows ``(k, i)`` with ``k > i`` listed under ``i``, sorted by ``k``); the
    partner rows are copied into ``ex.P`` when requested (``None``: when they fit comfortably
    into the available memory).
    """
    nao = ex.nao
    row_mu, row_nu = ex.row_mu, ex.row_nu
    ex.own_ptr = np.searchsorted(row_mu, np.arange(nao + 1, dtype=np.int64)).astype(np.int64)
    off = np.nonzero(row_mu != row_nu)[0].astype(np.int64)
    order = np.lexsort((row_mu[off], row_nu[off]))
    prow = np.ascontiguousarray(off[order], dtype=np.int64)
    ex.partner_row = prow
    ex.partner_idx = np.ascontiguousarray(row_mu[prow], dtype=np.int64)
    ex.partner_ptr = np.searchsorted(row_nu[prow], np.arange(nao + 1, dtype=np.int64)).astype(np.int64)
    counts = np.diff(ex.partner_ptr)
    ex.max_partner_rows = int(counts.max()) if counts.size else 0
    need = prow.shape[0] * ex.naux * 8
    store = store_partner_slabs
    if store is None:
        try:
            import psutil
            available = psutil.virtual_memory().available
        except Exception:
            available = None
        # B is already allocated; keep the copy well below what is left for the work buffers
        store = available is not None and need < 0.35 * available
    ex.P = None
    if store and prow.shape[0]:
        ex.P = np.empty((prow.shape[0], ex.naux))
        _copy_rows(ex.B, prow, ex.P)


def metric_cholesky(metric, fit_space='Cartesian'):
    """
    Lower Cholesky factor ``L`` of the fit metric, ``(P|Q) = L L^T``.  A metric that is not
    numerically positive definite gets ``1e-12 max(diag)`` added to its diagonal (and a message):
    the RI-HF energy and its gradient use the same factor.
    """
    metric = np.ascontiguousarray(metric, dtype=np.float64)
    try:
        return scipy.linalg.cholesky(metric, lower=True, check_finite=False)
    except scipy.linalg.LinAlgError:
        eps = 1e-12 * float(np.max(np.diag(metric)))
        print('RI-HF: the %s auxiliary metric is not numerically positive definite; adding %.1e to its diagonal.'
              % (fit_space, eps), flush=True)
        return scipy.linalg.cholesky(metric + eps * np.eye(metric.shape[0]), lower=True, check_finite=False)


def build_exchange(plan, basis, auxbasis, metric, sao=False, release_plan_values=False, store_partner_slabs=None,
                   orthonormalize=True, fit=None):
    """
    Convert a fully cached :class:`~pyfock.Integrals.df_algo11_helpers.DFAlgo11Plan`
    into orthonormalized fit-space rows for RI-HF.

    Parameters
    ----------
    plan : DFAlgo11Plan        every significant shell pair must be cached
    basis, auxbasis : Basis
    metric : (naux, naux) ndarray
        Positive-definite auxiliary metric in the fit space: the Cartesian
        ``(P|Q)`` for ``sao=False``, the spherical one for ``sao=True``.
    sao : bool                 must match the plan
    release_plan_values : bool
        Set ``plan.values = None`` as soon as the rows are copied (the plan can then
        no longer serve ``gamma_from_plan`` / ``J_from_plan``); bounds the peak memory.
    store_partner_slabs : bool or None
        Keep a partner-ordered copy of the off-diagonal rows for the exchange build
        (see the module docstring).  ``None`` uses ``DFAlgo11Exchange.store_partner_slabs``
        (by default decided from the available memory).
    orthonormalize : bool
        ``False`` keeps the raw integrals ``(ij|P)`` in ``B`` (``metric`` may then be ``None``): the
        exchange gradient applies the inverse metric to its much smaller occupied blocks instead
        (:func:`occupied_fit_blocks`).
    fit : LongRangeFit, optional
        Fit with the selected functions ``fit.functions`` and their metric ``fit.L fit.L^T`` instead of all
        auxiliary functions (:mod:`~pyfock.Integrals.long_range_exchange`); ``metric`` is then not used, and the
        plan holds the integrals of the shells ``fit.shells`` only.

    Returns
    -------
    DFAlgo11Exchange
    """
    if plan.n_pairs_cached != plan.n_pairs_significant:
        raise ValueError('RI-HF with DF_algo=11 needs every significant shell-pair block in memory '
                         '(max_memory_ints3c2e must be None); the plan caches %d of %d pairs.'
                         % (plan.n_pairs_cached, plan.n_pairs_significant))
    if bool(sao) != bool(plan.sao):
        raise ValueError('sao flag does not match the plan')
    ex = DFAlgo11Exchange()
    ex.nao = int(plan.nao)
    ex.shell_off = np.ascontiguousarray(plan.shell_off, dtype=np.int64)
    ex.shell_nbf = np.ascontiguousarray(plan.shell_nbf, dtype=np.int64)
    ex.nshells = int(ex.shell_off.shape[0])
    ex.sao = bool(sao)
    ex.fit_space = 'spherical' if sao else 'Cartesian'

    if sao:
        c2s_flat, c2s_off, sph_off, aux_nsph, naux = _cart2sph_tables(auxbasis)
    else:
        naux = int(plan.naux)
        c2s_flat = np.zeros(1)
        c2s_off = np.zeros(plan.aux_off.shape[0], dtype=np.int64)
        sph_off = np.ascontiguousarray(plan.aux_off, dtype=np.int64)
        aux_nsph = np.ascontiguousarray(plan.aux_nbf, dtype=np.int64)
    col_off = np.ascontiguousarray(plan.aux_off, dtype=np.int64)
    if fit is not None:
        # columns of the selected shells only, in the order of the shells
        sph_off = col_off = fit.shell_columns
        naux = fit.ncolumns
    ex.naux = naux
    ex.fit = fit
    if fit is not None:
        pass
    elif metric is not None:
        metric = np.ascontiguousarray(metric, dtype=np.float64)
        if metric.shape != (naux, naux):
            raise ValueError('metric has shape %s, expected (%d, %d) for the %s fit space'
                             % (metric.shape, naux, naux, ex.fit_space))
    elif orthonormalize:
        raise ValueError('orthonormalized rows need the fit metric')

    work = np.ascontiguousarray(plan.work_iter, dtype=np.int64)
    counts = _count_active_rows(work, plan.pair_I, plan.pair_J, ex.shell_off, ex.shell_nbf,
                                plan.sqrt_ints4c2e_diag, plan.strict_schwarz)
    row_start = np.zeros(work.shape[0] + 1, dtype=np.int64)
    row_start[1:] = np.cumsum(counts)
    nrows = int(row_start[-1])
    ex.nrows = nrows

    need = nrows * naux * 8
    try:
        import psutil
        available = psutil.virtual_memory().available
    except Exception:
        available = None
    if available is not None and need > 0.9 * available:
        raise MemoryError('RI-HF with DF_algo=11 needs %.2f GB for the orthonormalized three-center rows '
                          'but only %.2f GB are available.' % (need / 1e9, available / 1e9))

    # rows sorted by (i, j): the own rows of every function are contiguous
    mu = np.zeros(nrows, dtype=np.int64)
    nu = np.zeros(nrows, dtype=np.int64)
    if nrows:
        _active_pairs(work, row_start[:-1], plan.pair_I, plan.pair_J, ex.shell_off, ex.shell_nbf,
                      plan.sqrt_ints4c2e_diag, plan.strict_schwarz, mu, nu)
    order = np.lexsort((nu, mu))
    row_mu = np.ascontiguousarray(mu[order])
    row_nu = np.ascontiguousarray(nu[order])
    row_of = np.full((ex.nao, ex.nao), -1, dtype=np.int64)
    row_of[row_mu, row_nu] = np.arange(nrows, dtype=np.int64)

    R = np.zeros((nrows, naux), dtype=np.float64)
    if nrows:
        _fill_rows(work, plan.pair_I, plan.pair_J, plan.pair_offset, plan.pair_nrows, plan.pair_ncols,
                   plan.values, ex.shell_off, ex.shell_nbf, plan.sqrt_ints4c2e_diag, plan.strict_schwarz,
                   plan.Q_pair, plan.Q_aux, col_off, plan.aux_nbf, plan.threshold,
                   ex.sao, c2s_flat, c2s_off, sph_off, aux_nsph, row_of, R)
    if release_plan_values:
        plan.values = None
    if fit is not None:
        # the selected functions, in the order of the pivots of their Cholesky factor
        R = _select_columns(R, fit.columns)
        ex.naux = fit.nfit
        ex.fit_space = 'selected ' + ex.fit_space

    ex.orthonormal = bool(orthonormalize)
    if nrows and orthonormalize:
        L = metric_cholesky(metric, ex.fit_space) if fit is None else fit.L
        # B = R L^-T, i.e. L Y = R^T with Y = B^T.  R^T is the Fortran-ordered view of R, so
        # LAPACK can solve in place; copy back only if scipy had to make a copy.
        Y = scipy.linalg.solve_triangular(L, R.T, lower=True, overwrite_b=True, check_finite=False)
        if not np.shares_memory(Y, R):
            R[...] = Y.T
    ex.B = R
    ex.row_mu = row_mu
    ex.row_nu = row_nu
    if store_partner_slabs is None:
        store_partner_slabs = DFAlgo11Exchange.store_partner_slabs
    _partner_structures(ex, store_partner_slabs)
    return ex


# ----------------------------------------------------------------------------
# Per-iteration contractions
# ----------------------------------------------------------------------------
def gamma_from_exchange(ex, dmat):
    """``gamma_Q = sum_ij D_ij B[(ij), Q]`` (full double sum) in the orthonormal fit space."""
    dmat = np.ascontiguousarray(dmat, dtype=np.float64)
    if ex.nrows == 0:
        return np.zeros(ex.naux)
    return _row_density(dmat, ex.row_mu, ex.row_nu) @ ex.B


def J_from_exchange(ex, gamma):
    """Symmetric Coulomb matrix ``J_ij = sum_Q B[(ij), Q] gamma_Q`` over the stored pairs."""
    gamma = np.ascontiguousarray(gamma, dtype=np.float64)
    if ex.nrows == 0:
        return np.zeros((ex.nao, ex.nao))
    return _scatter_symmetric(ex.B @ gamma, ex.row_mu, ex.row_nu, ex.nao)


_BLAS_CONTROLLER = None
_POOLS = {}


def _blas_threads(n):
    """Context manager limiting the BLAS libraries to ``n`` threads (the controller is scanned once)."""
    global _BLAS_CONTROLLER
    if _BLAS_CONTROLLER is None:
        from threadpoolctl import ThreadpoolController
        _BLAS_CONTROLLER = ThreadpoolController()
    return _BLAS_CONTROLLER.limit(limits=n, user_api='blas')


def _pool(nthreads):
    pool = _POOLS.get(nthreads)
    if pool is None:
        pool = _POOLS[nthreads] = ThreadPoolExecutor(max_workers=nthreads, thread_name_prefix='pyfock-rik')
    return pool


def _half_transform_blocks(ex, factor, consume, block_memory_bytes=None):
    """
    Half transform of the stored rows with the columns of ``factor`` (``F``), one auxiliary block
    at a time: ``X[i, q, o] = sum_k B[(ik), Q0 + q] F[k, o]`` for every function ``i`` (its own rows
    and its partner rows), then ``consume(Q0, X)``.  Runs with single-threaded BLAS.
    """
    nthreads = max(1, int(numba.get_num_threads()))
    nocc = factor.shape[1]
    bq = ex.aux_block_size(nocc, block_memory_bytes, nthreads)
    n_own, n_partner = np.diff(ex.own_ptr), np.diff(ex.partner_ptr)
    order = np.argsort(-(n_own + n_partner), kind='stable')      # the functions with the most rows first
    longest = int(max(n_own.max(), n_partner.max()))
    F_own, F_partner = factor[ex.row_nu], factor[ex.partner_idx]
    P = ex.P if ex.P is not None else np.empty((0, ex.naux))
    work = np.empty(ex.nao * bq * nocc)
    with _blas_threads(1):
        for Q0 in range(0, ex.naux, bq):
            nb = min(bq, ex.naux - Q0)
            X = work[:ex.nao * nb * nocc].reshape(ex.nao, nb, nocc)
            _half_transform(ex.B, P, ex.own_ptr, ex.partner_ptr, ex.partner_row, F_own, F_partner, order,
                            np.zeros(1, dtype=np.int64), nthreads, longest, Q0, nb, X)
            consume(Q0, X)


def K_from_exchange(ex, factor, block_memory_bytes=None):
    """
    Exchange matrix ``K_ij = sum_kl D_kl (ik|jl)`` in the RI approximation for
    ``D = factor @ factor.T`` (``factor``: ``(nao, nocc)``).
    """
    factor = np.ascontiguousarray(factor, dtype=np.float64)
    nao = ex.nao
    if factor.ndim != 2 or factor.shape[0] != nao:
        raise ValueError('factor must have shape (nao, nocc)')
    if factor.shape[1] == 0 or ex.nrows == 0:
        return np.zeros((nao, nao))
    nthreads = max(1, int(numba.get_num_threads()))
    parts = np.zeros((nthreads, nao, nao))

    def consume(Q0, X):
        X = X.reshape(nao, -1)
        bounds = np.linspace(0, X.shape[1], nthreads + 1).astype(np.int64)

        def rank_update(t):
            Xt = X[:, bounds[t]:bounds[t + 1]]
            parts[t] += Xt @ Xt.T   # numpy dispatches A @ A.T to dsyrk

        list(_pool(nthreads).map(rank_update, range(nthreads)))

    _half_transform_blocks(ex, factor, consume, block_memory_bytes)
    return _sum_symmetric(parts)


# ----------------------------------------------------------------------------
# Exchange gradient
# ----------------------------------------------------------------------------
def occupied_fit_blocks(ex, factor, metric=None, block_memory_bytes=None):
    """
    Occupied blocks of the fitted exchange distributions for ``D = factor @ factor.T``:

        Y[P, a, b] = sum_Q [M]_PQ sum_ij F_ia (ij|Q) F_jb ,

    with ``M`` the inverse fit metric, so that ``Y_P = F^T c^P F`` for the fitting coefficients
    ``c^P_ij`` of the pair densities.  With orthonormalized rows (``B = R L^-T``) the row
    contraction gives ``L^T Y`` and one triangular solve remains; with raw rows
    (``build_exchange(..., orthonormalize=False)``) it gives ``(P|Q) Y``, and ``metric`` (the fit
    metric the rows were built for) is required.  Returns ``(naux, nocc, nocc)``, symmetric in
    ``(a, b)``. Rows of a long-range fit (``ex.fit``) bring the factor of their metric with them.
    """
    factor = np.ascontiguousarray(factor, dtype=np.float64)
    nao = ex.nao
    if factor.ndim != 2 or factor.shape[0] != nao:
        raise ValueError('factor must have shape (nao, nocc)')
    nocc = factor.shape[1]
    naux = ex.naux
    Y = np.zeros((naux, nocc, nocc))
    if nocc == 0 or ex.nrows == 0:
        return Y
    Ft = np.ascontiguousarray(factor.T)
    nthreads = max(1, int(numba.get_num_threads()))
    _half_transform_blocks(ex, factor, lambda Q0, X: _occupied_blocks(Ft, X, Q0, Y, nthreads), block_memory_bytes)
    if getattr(ex, 'fit', None) is not None:
        L = ex.fit.L
    elif metric is None:
        raise ValueError('occupied_fit_blocks needs the fit metric the rows were built for.')
    else:
        L = metric_cholesky(metric, ex.fit_space)
    Y = Y.reshape(naux, nocc * nocc)
    if getattr(ex, 'orthonormal', True):
        # rows B = R L^-T: the contraction gave L^-1 (P|Q) Y
        Y = scipy.linalg.solve_triangular(L, Y, lower=True, trans='T', overwrite_b=True, check_finite=False)
    else:
        Y = scipy.linalg.cho_solve((L, True), Y, overwrite_b=True, check_finite=False)
    Y = Y.reshape(naux, nocc, nocc)
    return 0.5 * (Y + Y.transpose(0, 2, 1))


def gradient_rows(ex, factor, Y, scale=1.0, dmat=None, coeff=None, block_memory_bytes=None):
    """
    Overwrite the stored rows with the weights of the three-center exchange gradient,

        B[r, P] <- scale * Gamma^P_ij + D_ij c_P      for row r = (i, j),

    where ``Gamma^P = F Y_P F^T`` is the fitted exchange distribution of ``P`` folded with the
    density on both sides (``Gamma^P = D c^P D``) and the optional ``D_ij c_P`` (``dmat``, ``coeff``
    in the fit space) adds the weights of the DF Coulomb gradient, so that one derivative pass
    serves both terms.  Only the own rows of every function are written, each once; the partner
    copy ``P`` is dropped.  With lists of factors and of their ``Y`` (the two spins)
    ``Gamma^P = sum_s F_s Y_s,P F_s^T``.
    """
    factors, Ys = (factor, Y) if isinstance(factor, (list, tuple)) else ([factor], [Y])
    factors = [np.ascontiguousarray(f, dtype=np.float64) for f in factors]
    factor = factors[0] if len(factors) == 1 else np.hstack(factors)
    nao = ex.nao
    nocc = factor.shape[1]
    naux = ex.naux
    B = ex.B
    ex.P = None
    if ex.nrows == 0:
        return ex
    if nocc == 0:
        B[...] = 0.0
        return ex
    budget = ex.block_memory_bytes if block_memory_bytes is None else int(block_memory_bytes)
    bq = int(max(1, min(naux, budget // max(8 * nocc * (nao + nocc), 1))))
    F_own = factor[ex.row_nu]
    nthreads = max(1, int(numba.get_num_threads()))
    order = np.argsort(-np.diff(ex.own_ptr), kind='stable')
    d_rows = np.zeros(0)
    if coeff is None:
        coeff = np.zeros(0)
    else:
        d_rows = np.ascontiguousarray(dmat, dtype=np.float64)[ex.row_mu, ex.row_nu]
        coeff = np.ascontiguousarray(coeff, dtype=np.float64)
    work = np.empty(nao * bq * nocc)
    with _blas_threads(1):
        for Q0 in range(0, naux, bq):
            nb = min(bq, naux - Q0)
            # U[i, q, b] = sum_a F[i, a] Y[Q0 + q, a, b], for several factors one after the other in b
            U = work[:nao * nb * nocc].reshape(nao, nb, nocc)
            first = 0
            for F, Y in zip(factors, Ys):
                n = F.shape[1]
                Yt = np.ascontiguousarray(Y[Q0:Q0 + nb].transpose(1, 0, 2)).reshape(n, nb * n)
                if n == nocc:
                    _fold_left(F, Yt, U.reshape(nao, nb * n), nthreads)
                elif n:
                    part = np.empty((nao, nb * n))
                    _fold_left(F, Yt, part, nthreads)
                    U[:, :, first:first + n] = part.reshape(nao, nb, n)
                first += n
            _write_weights(B, ex.own_ptr, F_own, U, float(scale), d_rows, coeff, order,
                           np.zeros(1, dtype=np.int64), nthreads, Q0)
    return ex
