"""
Numba kernels of :mod:`pyfock.CCSD`: matrix products, the particle-particle ladder, the reordering of the four-index arrays, the
extrapolation of the amplitudes and the triples.

The matrix products are split into tiles, one single-threaded BLAS call per tile, which the threads take from a shared counter
(:func:`product`). This scales further than the threads of the BLAS libraries, and the threads of BLAS and Numba do not compete.

Order of the indices: occupied orbitals i, j, k, l, virtual orbitals a, b, c, d, fitted integrals ``B[p, q, Q]``, amplitudes
``t1[i, a]`` and ``t2[i, j, a, b]``. The matrices of the ring terms are ``[(ia), (jb)]``.
"""
import math

import numpy as np
from numba import njit, prange

from .Integrals.parallel_helpers import fetch_increment

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')

BLOCK = 32
"""Edge of the square blocks in which a matrix and its transpose are read together."""
TILE_EDGE = 384
"""Smallest edge of the tiles of a matrix product. A smaller tile spends too much time on copying its factors."""


# ---------------------------------------------------------------------------------------
# Matrix products
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _grid(m, n, nthreads):
    """Numbers of rows and columns of tiles for an ``m x n`` result: nearly square tiles, one to three per thread."""
    if nthreads == 1:
        return 1, 1
    tiles = nthreads * min(3, max(1, int(m * n / (nthreads * TILE_EDGE ** 2))))
    edge = math.sqrt(m * n / tiles)
    if n <= m:
        columns = max(1, min(tiles, int(n / edge + 0.5)))
        rows = -(-tiles // columns)
    else:
        rows = max(1, min(tiles, int(m / edge + 0.5)))
        columns = -(-tiles // rows)
    return max(1, min(rows, m)), max(1, min(columns, n))


@njit(parallel=True, **_NB)
def product(nthreads, A, B, C):
    """``C = A B^T``."""
    m, n = C.shape
    rows, columns = _grid(m, n, nthreads)
    counter = np.zeros(1, np.int64)
    for t in prange(min(nthreads, rows * columns)):
        buffer = np.empty((m // rows + 1) * (n // columns + 1) if columns > 1 else 0, dtype=C.dtype)
        while True:
            k = fetch_increment(counter)
            if k >= rows * columns:
                break
            r, c = k // columns, k % columns
            i0, i1 = r * m // rows, (r + 1) * m // rows
            j0, j1 = c * n // columns, (c + 1) * n // columns
            if columns == 1:
                np.dot(A[i0:i1], B.T, C[i0:i1])
                continue
            part = buffer[:(i1 - i0) * (j1 - j0)].reshape((i1 - i0, j1 - j0))
            np.dot(A[i0:i1], B[j0:j1].T, part)
            for i in range(i0, i1):
                C[i, j0:j1] = part[i - i0]


@njit(parallel=True, **_NB)
def product_over_rows(nthreads, A, B, C):
    """``C = A B``."""
    m = A.shape[0]
    n = min(m, nthreads)
    for t in prange(n):
        r0, r1 = t * m // n, (t + 1) * m // n
        np.dot(A[r0:r1], B, C[r0:r1])


@njit(parallel=True, **_NB)
def sum_of_products(nthreads, A, B, C):
    """``C = sum_l A[l] B[l]^T``."""
    m = C.shape[0]
    n = max(1, min(nthreads, m // 4))
    for t in prange(n):
        r0, r1 = t * m // n, (t + 1) * m // n
        part = np.empty((r1 - r0, C.shape[1]), dtype=C.dtype)
        C[r0:r1] = 0.0
        for l in range(A.shape[0]):
            np.dot(A[l, r0:r1], B[l].T, part)
            C[r0:r1] += part


@njit(parallel=True, **_NB)
def convert(x, y):
    """``y = x`` in the precision of ``y``."""
    a, b = x.reshape(x.size), y.reshape(y.size)
    for i in prange(a.size):
        b[i] = a[i]


@njit(parallel=True, **_NB)
def scaled_sum(f, x, g, y, out):
    """``out = f x + g y`` for arrays of any shape."""
    a, b, c = x.reshape(x.size), y.reshape(y.size), out.reshape(out.size)
    for i in prange(a.size):
        c[i] = f * a[i] + g * b[i]


# ---------------------------------------------------------------------------------------
# Fitted integrals dressed with the singles
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def dress_occupied(t, B, A):
    """``A[l, p, Q] = sum_c B[p, c, Q] t[l, c]``."""
    for p in prange(B.shape[0]):
        part = np.dot(t, B[p])
        for l in range(t.shape[0]):
            A[l, p] = part[l]


@njit(parallel=True, **_NB)
def dress_virtual(tt, Bov, Bvv, D):
    """``D[a, c, Q] = B[a, c, Q] - sum_k t[k, a] B[k, c, Q]`` with ``tt[a, k] = t[k, a]``."""
    no, nv, naux = Bov.shape
    step = 8
    for block in prange(-(-nv // step)):
        a0, a1 = block * step, min(nv, (block + 1) * step)
        part = np.dot(tt[a0:a1], Bov.reshape((no, nv * naux)))
        for a in range(a0, a1):
            x, y, z = D[a].reshape(nv * naux), Bvv[a].reshape(nv * naux), part[a - a0]
            for q in range(nv * naux):
                x[q] = y[q] - z[q]


@njit(parallel=True, **_NB)
def dress_pairs(tt, Aov, Doo, Dov):
    """``Dov[i, a, Q] = A[i, a, Q] - sum_k t[k, a] D[k, i, Q]``."""
    no, nv, naux = Aov.shape
    for i in prange(no):
        occupied = np.empty((no, naux), dtype=Dov.dtype)
        for k in range(no):
            occupied[k] = Doo[k, i]
        np.dot(tt, occupied, Dov[i])
        for a in range(nv):
            for Q in range(naux):
                Dov[i, a, Q] = Aov[i, a, Q] - Dov[i, a, Q]


# ---------------------------------------------------------------------------------------
# Particle-particle ladder
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def ladder_row(a, q, nocc):
    """Row of the pair ``(a, q)`` in the ladder matrices: ``q`` counts the occupied orbitals and then the virtual ones up to
    ``a``."""
    return a * nocc + a * (a + 1) // 2 + q


@njit(parallel=True, **_NB)
def ladder_integrals(nthreads, a0, a1, Bvv, Bov, Wp, Wm):
    """
    ``W+-[(a q), (c d)] = (ac|qd) +- (ad|qc)`` for the virtual orbitals ``a0 <= a < a1`` and all ``q`` (:func:`ladder_row`,
    counted from the first row of ``a0``); ``c >= d`` in ``W+`` and ``c > d`` in ``W-``.

    ``Bvv[a, c, Q]`` and ``Bov[k, c, Q]`` are the fitted integrals. For one ``a`` the integrals ``(ac|qd)`` are one matrix
    product; the pairs ``(b d)`` are ordered by the smaller index, so the pairs that are needed come first.
    """
    nv, _, naux = Bvv.shape
    no = Bov.shape[0]
    dtype = Bvv.dtype
    # partners: (k d), then (m M) with M >= m in the order of m
    start = np.empty(nv + 1, np.int64)
    start[0] = no * nv
    for m in range(nv):
        start[m + 1] = start[m] + nv - m
    partners = np.empty((start[a1], naux), dtype=dtype)
    for m in prange(no + a1):
        if m < no:
            partners[m * nv:(m + 1) * nv] = Bov[m]
        else:
            partners[start[m - no]:start[m - no + 1]] = Bvv[m - no, m - no:]
    counter = np.zeros(1, np.int64)
    base = ladder_row(a0, 0, no)
    for t in prange(nthreads):
        G = np.empty(nv * start[a1], dtype=dtype)
        H = np.empty((nv, nv), dtype=dtype)
        while True:
            a = a1 - 1 - fetch_increment(counter)
            if a < a0:
                break
            n = start[a + 1]
            Ga = G[:nv * n].reshape((nv, n))
            np.dot(Bvv[a], partners[:n].T, Ga)
            for q in range(no + a + 1):
                if q < no:
                    for c in range(nv):
                        H[c, :] = Ga[c, q * nv:(q + 1) * nv]
                else:
                    b = q - no
                    for c in range(nv):
                        row = Ga[c]
                        for d in range(b):
                            H[c, d] = row[start[d] + b - d]
                        H[c, b:] = row[start[b]:start[b + 1]]
                r = ladder_row(a, q, no) - base
                wp, wm = Wp[r], Wm[r]
                for c0 in range(0, nv, BLOCK):
                    for d0 in range(0, c0 + 1, BLOCK):
                        for c in range(c0, min(nv, c0 + BLOCK)):
                            p = c * (c + 1) // 2
                            m = c * (c - 1) // 2
                            end = min(c, d0 + BLOCK)
                            for d in range(d0, end):
                                wp[p + d] = H[c, d] + H[d, c]
                                wm[m + d] = H[c, d] - H[d, c]
                            if c < d0 + BLOCK:
                                wp[p + c] = 2 * H[c, c]


@njit(parallel=True, **_NB)
def hole_ladder_integrals(ovov, Wp, Wm):
    """The rows ``(k l)``, ``k >= l``, of :func:`ladder_integrals`: ``(kc|ld) +- (kd|lc)``."""
    no, nv, _, _ = ovov.shape
    for k in prange(no):
        for l in range(k + 1):
            wp, wm = Wp[k * (k + 1) // 2 + l], Wm[k * (k + 1) // 2 + l]
            for c in range(nv):
                p, m = c * (c + 1) // 2, c * (c - 1) // 2
                for d in range(c):
                    wp[p + d] = ovov[k, c, l, d] + ovov[k, d, l, c]
                    wm[m + d] = ovov[k, c, l, d] - ovov[k, d, l, c]
                wp[p + c] = 2 * ovov[k, c, l, c]


@njit(parallel=True, **_NB)
def pack_amplitudes(t2, Tp, Tm):
    """``T+-[(i j), (c d)] = (t_ij^cd +- t_ij^dc) / 2``, with another factor 1/2 for ``c = d`` in ``T+``; ``c >= d`` and
    ``i >= j`` in ``T+``, ``c > d`` and ``i > j`` in ``T-``."""
    no, _, nv, _ = t2.shape
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        t = t2[i, j]
        tp = Tp[i * (i + 1) // 2 + j]
        for c0 in range(0, nv, BLOCK):
            for d0 in range(0, c0 + 1, BLOCK):
                for c in range(c0, min(nv, c0 + BLOCK)):
                    p, m = c * (c + 1) // 2, c * (c - 1) // 2
                    for d in range(d0, min(c, d0 + BLOCK)):
                        tp[p + d] = 0.5 * (t[c, d] + t[d, c])
                    if c < d0 + BLOCK:
                        tp[p + c] = 0.5 * t[c, c]
                    if i > j:
                        tm = Tm[i * (i - 1) // 2 + j]
                        for d in range(d0, min(c, d0 + BLOCK)):
                            tm[m + d] = 0.5 * (t[c, d] - t[d, c])


@njit(parallel=True, **_NB)
def unpack_ladder(a0, a1, Lp, Lm, Mvv, Mvo):
    """
    ``M[i, j, p, q] = sum_cd (pc|qd) t_ij^cd`` from ``L+- = W+- T+-^T``, for the rows of ``a0 <= a < a1``: ``M^pq = L+ + L-``
    and ``M^qp = L+ - L-`` for ``i >= j``, and ``M_ji^pq = M_ij^qp``. ``Mvv`` has both indices virtual, ``Mvo[i, j, a, k]`` the
    second one occupied.
    """
    no = Mvo.shape[0]
    base = ladder_row(a0, 0, no)
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        p = i * (i + 1) // 2 + j
        m = i * (i - 1) // 2 + j
        for a in range(a0, a1):
            r = ladder_row(a, 0, no) - base
            for q in range(no + a + 1):
                s = Lp[r + q, p]
                u = Lm[r + q, m] if i > j else s * 0
                if q < no:
                    Mvo[i, j, a, q] = s + u
                    Mvo[j, i, a, q] = s - u
                else:
                    b = q - no
                    Mvv[i, j, a, b] = s + u
                    Mvv[i, j, b, a] = s - u
        if i > j:
            # the blocks of the other order of i and j, transposed
            nv = Mvv.shape[2]
            for x0 in range(0, a1, BLOCK):
                for y0 in range(0, a1, BLOCK):
                    for x in range(x0, min(a1, x0 + BLOCK)):
                        for y in range(max(y0, a0 if x < a0 else 0), min(a1, y0 + BLOCK)):
                            Mvv[j, i, x, y] = Mvv[i, j, y, x]


@njit(**_NB)
def unpack_hole_ladder(Lp, Lm, Moo):
    """``M[i, j, k, l] = sum_cd (kc|ld) t_ij^cd`` as in :func:`unpack_ladder`."""
    no = Moo.shape[0]
    for i in range(no):
        for j in range(i + 1):
            for k in range(no):
                for l in range(k + 1):
                    s = Lp[k * (k + 1) // 2 + l, i * (i + 1) // 2 + j]
                    u = Lm[k * (k + 1) // 2 + l, i * (i - 1) // 2 + j] if i > j else s * 0
                    Moo[i, j, k, l] = Moo[j, i, l, k] = s + u
                    Moo[i, j, l, k] = Moo[j, i, k, l] = s - u


# ---------------------------------------------------------------------------------------
# Rings
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def ring_matrices(t2, T, S, U):
    """``T[(ia), (jb)] = t_ij^ab``, ``S[(ia), (jb)] = t_ij^ba`` and ``U = 2 T - S``."""
    no, _, nv, _ = t2.shape
    for i in prange(no):
        for j in range(no):
            t = t2[i, j]
            for a0 in range(0, nv, BLOCK):
                for b0 in range(0, nv, BLOCK):
                    for a in range(a0, min(nv, a0 + BLOCK)):
                        x, y, z = T[i * nv + a], S[i * nv + a], U[i * nv + a]
                        for b in range(b0, min(nv, b0 + BLOCK)):
                            x[j * nv + b] = t[a, b]
                            y[j * nv + b] = t[b, a]
                            z[j * nv + b] = 2 * t[a, b] - t[b, a]


@njit(parallel=True, **_NB)
def exchange_order(A, X):
    """``X[i, a, j, b] = A[i, b, j, a]``."""
    no, nv, _, _ = A.shape
    for i in prange(no):
        for a0 in range(0, nv, BLOCK):
            for j in range(no):
                for b0 in range(0, nv, BLOCK):
                    for a in range(a0, min(nv, a0 + BLOCK)):
                        for b in range(b0, min(nv, b0 + BLOCK)):
                            X[i, a, j, b] = A[i, b, j, a]


@njit(parallel=True, **_NB)
def ring_integrals(Doo, Dvv, J):
    """``J[(ia), (kc)] = sum_Q D[k, i, Q] D[a, c, Q]``, the integrals ``(ki|ac)`` dressed with the singles."""
    no, _, naux = Doo.shape
    nv = Dvv.shape[0]
    for a in prange(nv):
        part = np.empty((no * no, nv), dtype=J.dtype)
        np.dot(Doo.reshape((no * no, naux)), Dvv[a].T, part)
        for i in range(no):
            for k in range(no):
                J[i * nv + a, k * nv:(k + 1) * nv] = part[k * no + i]


@njit(parallel=True, **_NB)
def rotate_second(Gt, t2, out):
    """``out[i, j, a, b] = sum_k t2[i, k, a, b] G[k, j]`` with ``Gt[j, k] = G[k, j]``."""
    no, _, nv, _ = t2.shape
    for i in prange(no):
        np.dot(Gt, t2[i].reshape((no, nv * nv)), out[i].reshape((no, nv * nv)))


# ---------------------------------------------------------------------------------------
# Energy and new amplitudes
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def correlation_energy(ovov, t1, t2):
    """``sum (2 (ia|jb) - (ib|ja)) (t_ij^ab + t_i^a t_j^b)``."""
    no, nv = t1.shape
    e = 0.0
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        s = 0.0
        for a in range(nv):
            x = ovov[i, a, j]
            for b in range(nv):
                s += x[b] * (2 * (t2[i, j, a, b] + t1[i, a] * t1[j, b]) - t2[i, j, b, a] - t1[i, b] * t1[j, a])
        e += s if i == j else 2 * s
    return e


@njit(parallel=True, **_NB)
def first_doubles(ovov, e_occ, e_vir, t2):
    """The amplitudes of second-order perturbation theory, ``(ia|jb) / (e_i + e_j - e_a - e_b)``."""
    no, nv, _, _ = ovov.shape
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        for a in range(nv):
            e = e_occ[i] + e_occ[j] - e_vir[a]
            for b in range(nv):
                t2[i, j, a, b] = ovov[i, a, j, b] / (e - e_vir[b])


@njit(parallel=True, **_NB)
def new_doubles(t2, driver, Mvv, half, ring, ring_x, e_occ, e_vir, new):
    """
    The next doubles amplitudes ``new = R / (e_i + e_j - e_a - e_b)``; returns the sum of ``(new - t2)^2``.

    ``R_ij^ab`` is the sum of the symmetric terms ``driver[i, a, j, b]`` and ``Mvv[i, j, a, b]`` and of ``Y + Y(ia <-> jb)`` with
    ``Y = half[i, j, a, b] + ring[i, a, j, b] - ring_x[i, b, j, a]``.
    """
    no, _, nv, _ = t2.shape
    norm = np.zeros(no * no)
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        pair = 0.0
        for a0 in range(0, nv, BLOCK):
            for b0 in range(0, nv, BLOCK):
                for a in range(a0, min(nv, a0 + BLOCK)):
                    e = e_occ[i] + e_occ[j] - e_vir[a]
                    for b in range(b0, min(nv, b0 + BLOCK)):
                        r = (driver[i, a, j, b] + Mvv[i, j, a, b] + half[i, j, a, b] + half[j, i, b, a]
                             + ring[i, a, j, b] + ring[j, b, i, a] - ring_x[i, b, j, a] - ring_x[j, a, i, b])
                        x = r / (e - e_vir[b])
                        d = x - t2[i, j, a, b]
                        pair += d * d
                        new[i, j, a, b] = x
                        new[j, i, b, a] = x
        norm[ij] = pair if i == j else 2 * pair
    return norm.sum()


# ---------------------------------------------------------------------------------------
# Extrapolation (DIIS)
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def store_vectors(t2, new, vector, error):
    """``vector = new`` and ``error = new - t2`` for the pairs ``i >= j``."""
    no, _, nv, _ = t2.shape
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        p = i * (i + 1) // 2 + j
        x, y = new[i, j].reshape(nv * nv), t2[i, j].reshape(nv * nv)
        for q in range(nv * nv):
            vector[p, q] = x[q]
            error[p, q] = x[q] - y[q]


@njit(parallel=True, **_NB)
def error_products(errors, count, k):
    """``sum e_k . e_m`` over all pairs ``(i, j)`` for the stored errors ``m < count``."""
    npairs, size = errors.shape[1:]
    parts = np.zeros((npairs, count))
    for p in prange(npairs):
        i = int((math.sqrt(8.0 * p + 1.0) - 1.0) / 2.0 + 1e-9)
        f = 1.0 if i * (i + 1) // 2 + i == p else 2.0
        x = errors[k, p]
        for m in range(count):
            y = errors[m, p]
            s = 0.0
            for q in range(size):
                s += np.float64(x[q]) * y[q]
            parts[p, m] = f * s
    out = np.zeros(count)
    for p in range(npairs):
        out += parts[p]
    return out


@njit(parallel=True, **_NB)
def combine_vectors(vectors, c, t2):
    """``t2 = sum_k c_k vectors[k]``, also for the pairs ``i < j``."""
    no, _, nv, _ = t2.shape
    for ij in prange(no * no):
        i, j = ij // no, ij % no
        if j > i:
            continue
        p = i * (i + 1) // 2 + j
        x = t2[i, j].reshape(nv * nv)
        x[:] = 0.0
        for k in range(c.shape[0]):
            y = vectors[k, p]
            for q in range(nv * nv):
                x[q] += c[k] * y[q]
        if i > j:
            for a0 in range(0, nv, BLOCK):
                for b0 in range(0, nv, BLOCK):
                    for a in range(a0, min(nv, a0 + BLOCK)):
                        for b in range(b0, min(nv, b0 + BLOCK)):
                            t2[j, i, b, a] = t2[i, j, a, b]


# ---------------------------------------------------------------------------------------
# Perturbative triples
# ---------------------------------------------------------------------------------------
TILE = 16
"""Edge of the cubes in which the six permutations of the virtual orbitals are read together."""
FLOOR = 1e-17
"""Added to the amplitudes of the triples. Many of them are zero by symmetry except for noise, whose squares are too small for
normal numbers of single precision; some processors need a hundred times longer for such a product."""


@njit(parallel=True, **_NB)
def hole_order(t2, tl):
    """``tl[i, a, b, l] = t2[i, l, a, b]``."""
    no, _, nv, _ = t2.shape
    for ia in prange(no * nv):
        i, a = ia // nv, ia % nv
        for l in range(no):
            for b in range(nv):
                tl[i, a, b, l] = t2[i, l, a, b]


@njit(**_NB)
def _triples_amplitudes(i, j, k, t2, tl, ovvv, ovoo, left, right, plane, W):
    """
    The connected triples ``W[a, b, c]`` of the occupied orbitals i, j, k (without the energy denominator): the six permutations
    of ``sum_d (ia|bd) t_kj^cd - sum_l t_il^ab (kc|jl)``.

    The four permutations where ``a`` belongs to an integral or amplitude with its own summation index are done for one ``a`` at
    a time as a single matrix product: their factors are put side by side in ``left`` and ``right``. The other two are done in the
    same way for one ``b`` at a time. If ``i = j``, three permutations are enough, and the others follow from exchanging a and b.
    """
    no, _, nv, _ = t2.shape
    n = nv + no
    pair = i == j
    width = (3 if pair else 4) * n
    L = left[:nv * width].reshape((nv, width))
    R = right[:nv * width].reshape((nv, width))
    for x in range(nv):
        L[x, n:n + nv] = t2[j, k, x]
        L[x, 2 * n:2 * n + nv] = t2[j, i, x]
        R[x, :nv] = t2[k, j, x]
        for l in range(no):
            R[x, nv + l] = ovoo[k, x, j, l]
            L[x, n + nv + l] = -ovoo[j, x, k, l]
            L[x, 2 * n + nv + l] = -ovoo[j, x, i, l]
        if not pair:
            R[x, 3 * n:3 * n + nv] = t2[k, i, x]
            for l in range(no):
                R[x, 3 * n + nv + l] = ovoo[k, x, i, l]
    for a in range(nv):
        for x in range(nv):
            L[x, :nv] = ovvv[i, a, x]
            R[x, n:n + nv] = ovvv[i, a, x]
            R[x, 2 * n:2 * n + nv] = ovvv[k, x, a]
            for l in range(no):
                L[x, nv + l] = -tl[i, a, x, l]
                R[x, n + nv + l] = tl[i, a, x, l]
                R[x, 2 * n + nv + l] = tl[k, x, a, l]
            if not pair:
                L[x, 3 * n:3 * n + nv] = ovvv[j, x, a]
                for l in range(no):
                    L[x, 3 * n + nv + l] = -tl[j, x, a, l]
        np.dot(L, R.T, W[a])
    if pair:
        for a0 in range(0, nv, BLOCK):
            for b0 in range(0, a0 + 1, BLOCK):
                for a in range(a0, min(nv, a0 + BLOCK)):
                    for b in range(b0, min(a + 1, b0 + BLOCK)):
                        x, y = W[a, b], W[b, a]
                        for c in range(nv):
                            s = x[c] + y[c]
                            x[c] = s
                            y[c] = s
        return
    width = 2 * n
    L = left[:nv * width].reshape((nv, width))
    R = right[:nv * width].reshape((nv, width))
    for x in range(nv):
        L[x, :nv] = t2[i, k, x]
        L[x, n:n + nv] = t2[i, j, x]
        for l in range(no):
            L[x, nv + l] = -ovoo[i, x, k, l]
            L[x, n + nv + l] = -ovoo[i, x, j, l]
    for b in range(nv):
        for x in range(nv):
            R[x, :nv] = ovvv[j, b, x]
            R[x, n:n + nv] = ovvv[k, x, b]
            for l in range(no):
                R[x, nv + l] = tl[j, b, x, l]
                R[x, n + nv + l] = tl[k, x, b, l]
        np.dot(L, R.T, plane)
        for a in range(nv):
            w = W[a, b]
            for c in range(nv):
                w[c] += plane[a, c]


@njit(**_NB)
def _triples_energy(i, j, k, W, t1, ovov, e_occ, e_vir, w):
    """``(connected, disconnected)`` parts of the triples energy of the orbitals i, j, k; ``w`` is a work array for six cubes."""
    nv = e_vir.shape[0]
    floor = W.dtype.type(FLOOR)
    e_ijk = e_occ[i] + e_occ[j] + e_occ[k]
    connected = 0.0
    disconnected = 0.0
    for a0 in range(0, nv, TILE):
        a1 = min(nv, a0 + TILE)
        for b0 in range(0, a0 + 1, TILE):
            b1 = min(nv, b0 + TILE)
            for c0 in range(0, b0 + 1, TILE):
                c1 = min(nv, c0 + TILE)
                for a in range(a0, a1):
                    for b in range(b0, b1):
                        for c in range(c0, c1):
                            w[0, a - a0, b - b0, c - c0] = W[a, b, c]
                    for c in range(c0, c1):
                        for b in range(b0, b1):
                            w[1, a - a0, b - b0, c - c0] = W[a, c, b]
                for b in range(b0, b1):
                    for a in range(a0, a1):
                        for c in range(c0, c1):
                            w[2, a - a0, b - b0, c - c0] = W[b, a, c]
                    for c in range(c0, c1):
                        for a in range(a0, a1):
                            w[3, a - a0, b - b0, c - c0] = W[b, c, a]
                for c in range(c0, c1):
                    for a in range(a0, a1):
                        for b in range(b0, b1):
                            w[4, a - a0, b - b0, c - c0] = W[c, a, b]
                    for b in range(b0, b1):
                        for a in range(a0, a1):
                            w[5, a - a0, b - b0, c - c0] = W[c, b, a]
                for a in range(a0, a1):
                    for b in range(b0, min(b1, a + 1)):
                        e_ab = e_ijk - e_vir[a] - e_vir[b]
                        f_ab = 0.5 if a == b else 1.0
                        ti_a, tj_a, tk_a = t1[i, a], t1[j, a], t1[k, a]
                        ti_b, tj_b, tk_b = t1[i, b], t1[j, b], t1[k, b]
                        ij_ab, ij_ba = ovov[i, a, j, b], ovov[i, b, j, a]
                        ik_ab, ik_ba = ovov[i, a, k, b], ovov[i, b, k, a]
                        jk_ab, jk_ba = ovov[j, a, k, b], ovov[j, b, k, a]
                        w0, w1, w2 = w[0, a - a0, b - b0], w[1, a - a0, b - b0], w[2, a - a0, b - b0]
                        w3, w4, w5 = w[3, a - a0, b - b0], w[4, a - a0, b - b0], w[5, a - a0, b - b0]
                        jk_b, jk_a, ik_a, ik_b = ovov[j, b, k], ovov[j, a, k], ovov[i, a, k], ovov[i, b, k]
                        ij_a, ij_b = ovov[i, a, j], ovov[i, b, j]
                        s4 = 0.0
                        s5 = 0.0
                        last = min(c1, b + 1)
                        for c in range(c0, last):
                            x0, x1, x2 = floor + w0[c - c0], floor + w1[c - c0], floor + w2[c - c0]
                            x3, x4, x5 = floor + w3[c - c0], floor + w4[c - c0], floor + w5[c - c0]
                            # t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb) with a, b, c permuted as in w
                            d0 = floor + ti_a * jk_b[c] + tj_b * ik_a[c] + t1[k, c] * ij_ab
                            d1 = floor + ti_a * ovov[k, b, j, c] + t1[j, c] * ik_ab + tk_b * ij_a[c]
                            d2 = floor + ti_b * jk_a[c] + tj_a * ik_b[c] + t1[k, c] * ij_ba
                            d3 = floor + ti_b * ovov[k, a, j, c] + t1[j, c] * ik_ba + tk_a * ij_b[c]
                            d4 = floor + t1[i, c] * jk_ab + tj_a * ovov[k, b, i, c] + tk_b * ovov[j, a, i, c]
                            d5 = floor + t1[i, c] * jk_ba + tj_b * ovov[k, a, i, c] + tk_a * ovov[j, b, i, c]
                            r = f_ab / (e_ab - e_vir[c])
                            if c == b:
                                r *= 0.5
                            even = x0 + x3 + x4
                            odd = x1 + x2 + x5
                            y, z = even, odd
                            s4 += r * ((y - 2 * z) * even + (z - 2 * y) * odd
                                       + 3 * (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5))
                            y = d0 + d3 + d4
                            z = d1 + d2 + d5
                            s5 += r * ((y - 2 * z) * even + (z - 2 * y) * odd
                                       + 3 * (x0 * d0 + x1 * d1 + x2 * d2 + x3 * d3 + x4 * d4 + x5 * d5))
                        connected += s4
                        disconnected += s5
    return connected, disconnected


@njit(parallel=True, **_NB)
def triples(nthreads, t1, t2, tl, ovvv, ovoo, ovov, e_occ, e_vir):
    """
    The fourth- and fifth-order parts ``(E4, E5)`` of the triples energy.

    The sum over ``i >= j >= k``; every thread takes one triple at a time and holds its ``nv^3`` amplitudes.
    """
    no, nv = t1.shape
    n = no + nv
    count = no * (no + 1) * (no + 2) // 6 - no
    jobs = np.empty((count, 3), np.int64)
    # the triples of three different orbitals first: they take twice as long as those with a pair
    m = 0
    for i in range(no):
        for j in range(i):
            for k in range(j):
                jobs[m, 0], jobs[m, 1], jobs[m, 2] = i, j, k
                m += 1
    for i in range(no):
        for k in range(no):
            if i != k:
                jobs[m, 0], jobs[m, 1], jobs[m, 2] = i, i, k
                m += 1
    energies = np.zeros((count, 2))
    counter = np.zeros(1, np.int64)
    for t in prange(min(nthreads, max(1, count))):
        W = np.empty((nv, nv, nv), dtype=t2.dtype)
        left = np.empty(4 * nv * n, dtype=t2.dtype)
        right = np.empty(4 * nv * n, dtype=t2.dtype)
        plane = np.empty((nv, nv), dtype=t2.dtype)
        w = np.empty((6, TILE, TILE, TILE), dtype=t2.dtype)
        while True:
            m = fetch_increment(counter)
            if m >= count:
                break
            i, j, k = jobs[m]
            _triples_amplitudes(i, j, k, t2, tl, ovvv, ovoo, left, right, plane, W)
            e4, e5 = _triples_energy(i, j, k, W, t1, ovov, e_occ, e_vir, w)
            f = 1.0 if i == j else 2.0
            energies[m, 0] = f * e4
            energies[m, 1] = f * e5
    return energies[:, 0].sum(), energies[:, 1].sum()


# ---------------------------------------------------------------------------------------
# Triples with half the operations
# ---------------------------------------------------------------------------------------
LANES = 8
"""Number of occupied orbitals k that the energy of the triples takes at a time (a vector register of the processor)."""


def triples_tile(no):
    """Number of virtual orbitals in a tile of :func:`triples_by_tiles`: large enough for the matrix products to be efficient,
    and small enough for the amplitudes of a triple of tiles to stay in the cache."""
    return max(1, min(16, int(round(150 / no))))


@njit(**_NB)
def pair_block(no, nv):
    """Number of combinations of two occupied orbitals that :func:`_tile_amplitudes` takes at a time."""
    return min(no * no, max(96, min(256, 60000 // (nv + 2 * no))))


@njit(parallel=True, **_NB)
def triples_factors(Bvo, Bvv, t2, ovoo, ovov, M, N, U, K):
    """
    The integrals and amplitudes in the order in which :func:`triples_by_tiles` reads them.

    ``p`` is an index for the symmetric (``j >= k``) and then the antisymmetric (``j > k``) combinations of two occupied
    orbitals. With virtual orbitals x, y, d and occupied orbitals i, j, k, l:

    - ``M[y, x, i] = [(ix|yd) for all d, -t_il^xy for all l]``
    - ``N[y, p] = [(t_jk^yd +- t_kj^yd) / 2 for all d, ((ky|jl) +- (jy|kl)) / 2 for all l]``
    - ``U[y, x, i, p] = sum_d M[y, x, i, d] N[y, p, d]``
    - ``K[x, y, j, k] = (jx|ky)``, with zeros behind the last k

    ``Bvo[(x, i), Q]`` and ``Bvv[y, d, Q]`` are the fitted integrals.
    """
    nv, _, no, _ = M.shape
    naux = Bvo.shape[1]
    ns, oo = no * (no + 1) // 2, no * no
    half = t2.dtype.type(0.5)
    for y in prange(nv):
        left = np.empty((nv * no, nv), dtype=t2.dtype)
        right = np.empty((oo, nv), dtype=t2.dtype)
        np.dot(Bvo, Bvv[y].reshape((nv, naux)).T, left)
        for j in range(no):
            for k in range(j + 1):
                p = j * (j + 1) // 2 + k
                for d in range(nv):
                    right[p, d] = half * (t2[j, k, y, d] + t2[k, j, y, d])
                for l in range(no):
                    N[y, p, nv + l] = half * (ovoo[k, y, j, l] + ovoo[j, y, k, l])
            for k in range(j):
                p = ns + j * (j - 1) // 2 + k
                for d in range(nv):
                    right[p, d] = half * (t2[j, k, y, d] - t2[k, j, y, d])
                for l in range(no):
                    N[y, p, nv + l] = half * (ovoo[k, y, j, l] - ovoo[j, y, k, l])
        np.dot(left, right.T, U[y].reshape((nv * no, oo)))
        for p in range(oo):
            for d in range(nv):
                N[y, p, d] = right[p, d]
        for x in range(nv):
            for i in range(no):
                for d in range(nv):
                    M[y, x, i, d] = left[x * no + i, d]
                for l in range(no):
                    M[y, x, i, nv + l] = -t2[i, l, x, y]
        for x in range(nv):
            for j in range(no):
                for k in range(K.shape[3]):
                    K[y, x, j, k] = ovov[j, y, k, x] if k < no else 0


@njit(**_NB)
def _tile_amplitudes(x0, x1, y0, y1, z0, z1, M, N, U, left, right, part, Y, start, step):
    """
    The terms of the connected triples in which the orbitals i and x belong to one integral or amplitude,

    ``sum_d (ix|yd) t_kj^zd + (ix|zd) t_jk^yd - sum_l t_il^xy (kz|jl) + t_il^xz (jy|kl)``,

    for ranges of virtual orbitals x and ``y >= z``, in the symmetric and antisymmetric combinations ``p`` of j and k. The result
    is in ``Y[start + (y - y0) step[0] + (z - z0) step[1] + (x - x0) no^3 + i no^2 + p]``.

    With the symmetric matrix ``A = (ix|..)``, the first two terms are ``A T + T A``, and one matrix product gives both:
    ``sum_d (A_yd + A_zd) (T_yd +- T_zd) = (A T + T A)_yz + (terms of y alone and of z alone)``.
    """
    nv, _, no, inner = M.shape
    ns, oo = no * (no + 1) // 2, no * no
    width = nv + 2 * no
    rows = (x1 - x0) * no
    u = np.uint64
    M_flat, N_flat, U_flat = M.reshape(-1), N.reshape(-1), U.reshape(-1)
    # not the same for both, because the energy contains their sums and differences
    floor_s, floor_a = Y.dtype.type(FLOOR), Y.dtype.type(0.25 * FLOOR)
    L = left[:rows * width].reshape((rows, width))
    # a few p at a time, for which the factors and the product stay in the cache
    block = pair_block(no, nv)
    for p0 in range(0, oo, block):
        p1 = min(oo, p0 + block)
        middle = min(max(ns, p0), p1)
        R = right[:(p1 - p0) * width].reshape((p1 - p0, width))
        C = part[:rows * (p1 - p0)].reshape((rows, p1 - p0))
        for y in range(y0, y1):
            for z in range(z0, min(z1, y + 1)):
                # unsigned indices: the compiler vectorizes these loops only without the check for negative ones
                for p in range(p0, p1):
                    r, ny, nz = u((p - p0) * width), u((y * oo + p) * inner), u((z * oo + p) * inner)
                    if p < ns:
                        for d in range(u(nv)):
                            right[r + d] = N_flat[ny + d] + N_flat[nz + d]
                        for l in range(u(nv), u(inner)):
                            right[r + l] = N_flat[nz + l]
                            right[r + u(no) + l] = N_flat[ny + l]
                    else:
                        for d in range(u(nv)):
                            right[r + d] = N_flat[ny + d] - N_flat[nz + d]
                        for l in range(u(nv), u(inner)):
                            right[r + l] = N_flat[nz + l]
                            right[r + u(no) + l] = -N_flat[ny + l]
                for row in range(rows):
                    r = u(row * width)
                    my, mz = u(((y * nv + x0) * no + row) * inner), u(((z * nv + x0) * no + row) * inner)
                    for d in range(u(nv)):
                        left[r + d] = M_flat[my + d] + M_flat[mz + d]
                    for l in range(u(nv), u(inner)):
                        left[r + l] = M_flat[my + l]
                        left[r + u(no) + l] = M_flat[mz + l]
                first = start + (y - y0) * step[0] + (z - z0) * step[1]
                if block == oo:
                    C = Y[first:first + rows * oo].reshape((rows, oo))
                np.dot(L, R.T, C)
                C_flat = C.reshape(-1)
                for row in range(rows):
                    out, r = u(first + row * oo), u(row * (p1 - p0)) - u(p0)
                    uy, uz = u(((y * nv + x0) * no + row) * oo), u(((z * nv + x0) * no + row) * oo)
                    for p in range(u(p0), u(middle)):
                        Y[out + p] = C_flat[r + p] - (U_flat[uy + p] + U_flat[uz + p]) + floor_s
                    for p in range(u(middle), u(p1)):
                        Y[out + p] = C_flat[r + p] - (U_flat[uy + p] - U_flat[uz + p]) + floor_a


@njit(**_NB)
def _tile_energy(e_abc, Y, ya, yb, yc, slab, t, a, b, c, K, e_occ, below, weights):
    """
    ``(connected, disconnected)`` parts of the triples energy of three virtual orbitals a, b, c.

    ``Y[ya + i no^2 + p]`` are the amplitudes of :func:`_tile_amplitudes` with a as the orbital of its own, and so on. The sum
    over ``i >= j >= k``; the loop over k has a fixed length, and ``weights`` are zero behind the last k.
    """
    no = e_occ.shape[0] - LANES
    pad = K.shape[3]
    nv = K.shape[0]
    u = np.uint64
    ns, oo = no * (no + 1) // 2, no * no
    three = Y.dtype.type(3)
    floor = Y.dtype.type(FLOOR)
    connected = 0.0
    disconnected = 0.0
    Kf, tf, bf, wf, sf = K.reshape(-1), t.reshape(-1), below.reshape(-1), weights.reshape(-1), slab.reshape(-1)
    size, wide = no * pad, t.shape[1]
    t_a, t_b, t_c = u(a * wide), u(b * wide), u(c * wide)
    k_ab, k_ba = (a * nv + b) * size, (b * nv + a) * size
    k_ac, k_ca = (a * nv + c) * size, (c * nv + a) * size
    k_bc, k_cb = (b * nv + c) * size, (c * nv + b) * size
    for i in range(no):
        i_s, i_a = i * (i + 1) // 2, ns + i * (i - 1) // 2
        # Y(k;ij) and Y(k;ji) with k as the fast index
        for q in range(3):
            y0 = ya if q == 0 else yb if q == 1 else yc
            for k in range(i + 1):
                s, d = u(y0 + k * oo + i_s), u(y0 + k * oo + i_a)
                up, down = u(2 * q * size + k), u((2 * q + 1) * size + k)
                for j in range(u(k), u(i)):
                    x, y = Y[s + j], Y[d + j]
                    sf[up + j * u(pad)] = x + y
                    sf[down + j * u(pad)] = x - y
                x = Y[s + u(i)]
                sf[up + u(i * pad)] = x
                sf[down + u(i * pad)] = x
        for j in range(i + 1):
            j_s, j_a = j * (j + 1) // 2, ns + j * (j - 1) // 2
            # rows (i;jk) and (j;ik), symmetric and antisymmetric, and (k;ij), (k;ji)
            as0, aa0, as1, aa1 = u(ya + i * oo + j_s), u(ya + i * oo + j_a), u(ya + j * oo + i_s), u(ya + j * oo + i_a)
            bs0, ba0, bs1, ba1 = u(yb + i * oo + j_s), u(yb + i * oo + j_a), u(yb + j * oo + i_s), u(yb + j * oo + i_a)
            cs0, ca0, cs1, ca1 = u(yc + i * oo + j_s), u(yc + i * oo + j_a), u(yc + j * oo + i_s), u(yc + j * oo + i_a)
            a2, a3, b2 = u(j * pad), u(size + j * pad), u(2 * size + j * pad)
            b3, c2, c3 = u(3 * size + j * pad), u(4 * size + j * pad), u(5 * size + j * pad)
            ab_i, ab_j, ba_i, ba_j = u(k_ab + i * pad), u(k_ab + j * pad), u(k_ba + i * pad), u(k_ba + j * pad)
            ac_i, ac_j, ca_i, ca_j = u(k_ac + i * pad), u(k_ac + j * pad), u(k_ca + i * pad), u(k_ca + j * pad)
            bc_i, bc_j, cb_i, cb_j = u(k_bc + i * pad), u(k_bc + j * pad), u(k_cb + i * pad), u(k_cb + j * pad)
            ui, uj = u(i), u(j)
            tai, taj, tbi, tbj, tci, tcj = tf[t_a + ui], tf[t_a + uj], tf[t_b + ui], tf[t_b + uj], tf[t_c + ui], tf[t_c + uj]
            ab_ij, ab_ji, ac_ij, ac_ji, bc_ij, bc_ji = (Kf[ab_i + uj], Kf[ab_j + ui], Kf[ac_i + uj], Kf[ac_j + ui],
                                                        Kf[bc_i + uj], Kf[bc_j + ui])
            e = e_occ[i] + e_occ[j] - e_abc
            # there is no antisymmetric combination for k = j, nor for k = i
            m0 = u(j * pad)
            m1 = m0 if i == j else u(no * pad)
            w0 = u((2 * j + (1 if i == j else 0)) * pad)
            s4 = Y.dtype.type(0)
            s5 = Y.dtype.type(0)
            for k0 in range(0, j + 1, LANES):
                for q in range(u(LANES)):
                    k = u(k0) + q
                    m, n = bf[m0 + k], bf[m1 + k]
                    # the six permutations ijk, ikj, jik, jki, kij, kji
                    sa, da, sb, db, sc, dc = Y[as0 + k], m * Y[aa0 + k], Y[bs0 + k], m * Y[ba0 + k], Y[cs0 + k], m * Y[ca0 + k]
                    pa, qa, pb, qb, pc, qc = Y[as1 + k], n * Y[aa1 + k], Y[bs1 + k], n * Y[ba1 + k], Y[cs1 + k], n * Y[ca1 + k]
                    x0 = sa + da + pb + qb + sf[c2 + k]
                    x1 = sa - da + sf[b2 + k] + pc + qc
                    x2 = pa + qa + sb + db + sf[c3 + k]
                    x3 = pa - qa + sf[b3 + k] + sc + dc
                    x4 = sf[a2 + k] + sb - db + pc - qc
                    x5 = sf[a3 + k] + pb - qb + sc - dc
                    # t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)
                    tak, tbk, tck = tf[t_a + k], tf[t_b + k], tf[t_c + k]
                    d0 = floor + tai * Kf[bc_j + k] + tbj * Kf[ac_i + k] + tck * ab_ij
                    d1 = floor + tai * Kf[cb_j + k] + tbk * ac_ij + tcj * Kf[ab_i + k]
                    d2 = floor + taj * Kf[bc_i + k] + tbi * Kf[ac_j + k] + tck * ab_ji
                    d3 = floor + taj * Kf[cb_i + k] + tbk * ac_ji + tci * Kf[ab_j + k]
                    d4 = floor + tak * bc_ij + tbi * Kf[ca_j + k] + tcj * Kf[ba_i + k]
                    d5 = floor + tak * bc_ji + tbj * Kf[ca_i + k] + tci * Kf[ba_j + k]
                    r = wf[w0 + k] / (e + e_occ[k])
                    even = x0 + x3 + x4
                    odd = x1 + x2 + x5
                    y = even - odd - odd
                    z = odd - even - even
                    s4 += r * (y * even + z * odd + three * (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5))
                    s5 += r * (y * (d0 + d3 + d4) + z * (d1 + d2 + d5)
                               + three * (x0 * d0 + x1 * d1 + x2 * d2 + x3 * d3 + x4 * d4 + x5 * d5))
            connected += s4
            disconnected += s5
    return connected, disconnected


@njit(parallel=True, **_NB)
def triples_by_tiles(nthreads, tile, t1, M, N, U, K, e_occ, e_vir):
    """
    The fourth- and fifth-order parts ``(E4, E5)`` of the triples energy.

    The sum over ``a >= b >= c`` in tiles of ``tile`` orbitals; every thread takes one triple of tiles at a time. It holds the
    amplitudes with b as the orbital of its own for the whole tile, ``(tile no)^3`` numbers, those with c for one b at a time, and
    those with a for one pair (b, c) at a time, such that most of them do not leave the cache. :func:`triples` needs twice as many
    operations and less memory: the array ``U`` has ``no^3 nv^2`` elements.
    """
    no, nv = t1.shape
    pad = K.shape[3]
    real = M.dtype
    nt = (nv + tile - 1) // tile
    count = nt * (nt + 1) * (nt + 2) // 6
    jobs = np.empty((count, 3), np.int64)
    m = 0
    for a in range(nt - 1, -1, -1):
        for b in range(a, -1, -1):
            for c in range(b, -1, -1):
                jobs[m, 0], jobs[m, 1], jobs[m, 2] = a, b, c
                m += 1
    # copies with zeros behind the last occupied orbital
    t = np.zeros((nv, pad), dtype=real)
    t[:, :no] = t1.T
    e_pad = np.zeros(no + LANES, dtype=real)
    e_pad[:no] = e_occ
    below = np.ones((no + 1, pad), dtype=real)
    weights = np.zeros((2 * no, pad), dtype=real)
    for j in range(no):
        below[j, j:] = 0
        weights[2 * j, :j] = 2
        weights[2 * j, j] = 1
        weights[2 * j + 1, :j] = 1
    energies = np.zeros((count, 2))
    counter = np.zeros(1, np.int64)
    size = no ** 3
    # the three parts of the amplitudes in the work array of a thread
    y_c = tile ** 3 * size
    y_a = y_c + tile ** 2 * size
    for thread in prange(min(nthreads, count)):
        width = nv + 2 * no
        left = np.empty(tile * no * width, dtype=real)
        right = np.empty(pair_block(no, nv) * width, dtype=real)
        part = np.empty(pair_block(no, nv) * tile * no, dtype=real)
        Y = np.zeros(y_a + tile * size + LANES, dtype=real)
        slab = np.zeros((6, no, pad), dtype=real)
        while True:
            m = fetch_increment(counter)
            if m >= count:
                break
            A, B, C = jobs[m]
            a0, b0, c0 = A * tile, B * tile, C * tile
            a1, b1, c1 = min(nv, a0 + tile), min(nv, b0 + tile), min(nv, c0 + tile)
            _tile_amplitudes(b0, b1, a0, a1, c0, c1, M, N, U, left, right, part, Y, 0, (tile * tile * size, tile * size))
            e4 = 0.0
            e5 = 0.0
            for b in range(b0, b1):
                y = b - b0
                # if two tiles are the same, the amplitudes are already there
                if B != C:
                    _tile_amplitudes(c0, c1, a0, a1, b, b + 1, M, N, U, left, right, part, Y, y_c, (tile * size, 0))
                for c in range(c0, min(c1, b + 1)):
                    z = c - c0
                    if A != B:
                        _tile_amplitudes(a0, a1, b, b + 1, c, c + 1, M, N, U, left, right, part, Y, y_a, (0, 0))
                    for a in range(max(a0, b), a1):
                        x = a - a0
                        first = ((y * tile + z) * tile + x) * size if A == B else y_a + x * size
                        second = ((x * tile + z) * tile + y) * size
                        third = ((x * tile + y) * tile + z) * size if B == C else y_c + (x * tile + z) * size
                        s4, s5 = _tile_energy(e_vir[a] + e_vir[b] + e_vir[c], Y, first, second, third, slab, t, a, b, c, K, e_pad,
                                              below, weights)
                        f = (0.5 if a == b else 1.0) * (0.5 if b == c else 1.0)
                        e4 += f * s4
                        e5 += f * s5
            energies[m, 0] = e4
            energies[m, 1] = e5
    return energies[:, 0].sum(), energies[:, 1].sum()
