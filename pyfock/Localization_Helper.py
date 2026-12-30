"""
Numba kernels for the localization of orbitals (:mod:`pyfock.Localization`).

All three schemes maximize ``L = sum_i |v_ii|^2`` over the rotations of the orbitals, where ``v_ij`` is a vector that belongs to
the product of the orbitals ``i`` and ``j``: the three dipole integrals (Boys), the charges on the atoms (Pipek-Mezey) or the
components of the density-fitted Coulomb integrals (Edmiston-Ruedenberg). A rotation of two orbitals by the angle ``g``
changes ``L`` by ``A (1 - cos 4g) + B sin 4g`` with ``A = |v_ij|^2 - |v_ii - v_jj|^2 / 4`` and ``B = (v_ii - v_jj) . v_ij``, so
the best angle of a pair is known in closed form. A sweep rotates every pair once.

The pairs of a sweep are ordered in rounds of a tournament: the pairs of a round have no orbital in common, so the threads
rotate them at the same time and the result does not depend on the number of threads.

- :func:`rotate_columns` (Boys, Pipek-Mezey) never forms the matrices ``v_ij``. It rotates the columns of a few matrices
  ``Y_x`` with ``v_ij,x = Y_0,i . Y_x,j``, so a pair touches its own two columns only.
- :func:`rotate_pairs` (Edmiston-Ruedenberg) rotates the vectors ``v_ij`` themselves, which are stored for the pairs of
  orbitals that overlap.

They live in their own module so that Numba's on-disk cache of the compiled kernels survives edits of the driver.
"""
import math

import numpy as np
from numba import njit, prange

from .Integrals.df_algo11_helpers import _compute_pair_rows
from .Integrals.df_algo10_helpers import MAX_RYS_ROOTS
from .Integrals.parallel_helpers import fetch_increment

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')


@njit(**_NB)
def tournament(n):
    """All pairs of ``n`` orbitals in rounds of disjoint pairs (the circle method): ``(rounds, (n + 1) // 2, 2)``. With an odd
    ``n`` one orbital of every round has no partner (-1)."""
    m = n + n % 2
    rounds = np.full((max(m - 1, 0), m // 2, 2), -1, np.int64)
    for r in range(m - 1):
        for p in range(m // 2):
            a = m - 1 if p == 0 else (r + p) % (m - 1)
            b = (r - p) % (m - 1)
            rounds[r, p, 0] = min(a, b)
            if max(a, b) < n:
                rounds[r, p, 1] = max(a, b)
    return rounds


@njit(**_NB)
def _best_rotation(A, B, size):
    """The angle that raises the functional most, between -45 and 45 degrees, and how much it does. Where all angles are
    equally good, as for the two pi orbitals of a linear molecule, the pair is left as it is; ``size`` is
    ``|v_ii|^2 + |v_jj|^2``, the scale of the rounding errors."""
    w = math.sqrt(A * A + B * B)
    if w <= 1e-13 * size:
        return 0.0, 0.0
    return 0.25 * math.atan2(B, -A), (w + A if A > 0.0 else B * B / (w - A))


@njit(**_NB)
def _least_gain(tolerance, n):
    """Rotations that raise the functional by less are left out. All pairs together stay below a tenth of the tolerance."""
    return 0.2 * tolerance / max(n, 1)


# ---------------------------------------------------------------------------------------
# Boys and Pipek-Mezey: rotations of columns
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def rotate_columns(Y, U, segments, tolerance, max_sweeps, history):
    """
    Maximize ``sum_i |v_ii|^2`` by sweeps over all pairs of orbitals.

    ``Y[i]`` holds the arrays of orbital ``i``, ``(narrays, length)``. With ``segments`` empty (Boys) the components are
    ``v_ij,x = Y[i, 0] . Y[j, 1 + x]``, which must be symmetric in the orbitals. Otherwise (Pipek-Mezey) component ``x``
    belongs to the range ``segments[x]:segments[x + 1]`` of the array index, and
    ``v_ij,x = (Y[i, 0] . Y[j, 1] + Y[j, 0] . Y[i, 1]) / 2`` over this range.

    ``U[i]`` are the coefficients of orbital ``i`` in the orbitals at the start. ``history[s]`` is what sweep ``s`` adds to the
    functional, divided by the number of orbitals. The iteration ends when it is below ``tolerance``. Returns the number of
    sweeps.
    """
    n = Y.shape[0]
    narrays = Y.shape[1]
    length = Y.shape[2]
    by_range = segments.shape[0] > 0
    ncomp = segments.shape[0] - 1 if by_range else narrays - 1
    rounds = tournament(n)
    gain = np.zeros(rounds.shape[1])
    least = _least_gain(tolerance, n)
    for sweep in range(max_sweeps):
        gain[:] = 0.0
        for r in range(rounds.shape[0]):
            for p in prange(rounds.shape[1]):
                i = rounds[r, p, 0]
                j = rounds[r, p, 1]
                if j < 0:
                    continue
                A = 0.0
                B = 0.0
                size = 0.0
                for x in range(ncomp):
                    ii = jj = ij = 0.0
                    if by_range:
                        for q in range(segments[x], segments[x + 1]):
                            ii += Y[i, 0, q] * Y[i, 1, q]
                            jj += Y[j, 0, q] * Y[j, 1, q]
                            ij += Y[i, 0, q] * Y[j, 1, q] + Y[j, 0, q] * Y[i, 1, q]
                        ij *= 0.5
                    else:
                        for q in range(length):
                            ii += Y[i, 0, q] * Y[i, 1 + x, q]
                            jj += Y[j, 0, q] * Y[j, 1 + x, q]
                            ij += Y[i, 0, q] * Y[j, 1 + x, q]
                    d = ii - jj
                    A += ij * ij - 0.25 * d * d
                    B += d * ij
                    size += ii * ii + jj * jj
                g, raised = _best_rotation(A, B, size)
                gain[p] += raised
                if raised < least:
                    continue
                c = math.cos(g)
                s = math.sin(g)
                for a in range(narrays):
                    for q in range(length):
                        yi = Y[i, a, q]
                        yj = Y[j, a, q]
                        Y[i, a, q] = c * yi + s * yj
                        Y[j, a, q] = c * yj - s * yi
                for q in range(U.shape[1]):
                    yi = U[i, q]
                    yj = U[j, q]
                    U[i, q] = c * yi + s * yj
                    U[j, q] = c * yj - s * yi
        history[sweep] = gain.sum() / n
        if history[sweep] < tolerance:
            return sweep + 1
    return max_sweeps


# ---------------------------------------------------------------------------------------
# Integrals
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _overlaps_1d(la, lb, PA, PB, inv2p, T):
    """``T[a, b] = <x_A^a x_B^b exp(-p x_P^2)>`` in units of ``sqrt(pi / p)`` (Obara-Saika recursion)."""
    T[0, 0] = 1.0
    for a in range(1, la + 1):
        T[a, 0] = PA * T[a - 1, 0]
        if a > 1:
            T[a, 0] += (a - 1) * inv2p * T[a - 2, 0]
    for b in range(1, lb + 1):
        for a in range(la + 1):
            T[a, b] = PB * T[a, b - 1]
            if a > 0:
                T[a, b] += a * inv2p * T[a - 1, b - 1]
            if b > 1:
                T[a, b] += (b - 1) * inv2p * T[a, b - 2]


@njit(parallel=True, **_NB)
def moment_matrices(nthreads, sh_coords, sh_nprim, sh_expnts, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_coef, M):
    """The matrices of 1, x, y, z and x^2 + y^2 + z^2 over the Cartesian functions, into ``M[5, nbf, nbf]`` (Bohr)."""
    nsh = sh_coords.shape[0]
    counter = np.zeros(1, np.int64)
    lmax = sh_L.max()
    for t in prange(nthreads):
        T = np.empty((3, lmax + 1, lmax + 3))
        m0 = np.empty(3)
        m1 = np.empty(3)
        m2 = np.empty(3)
        while True:
            I = nsh - 1 - fetch_increment(counter)
            if I < 0:
                break
            for J in range(I + 1):
                AB2 = 0.0
                for c in range(3):
                    AB2 += (sh_coords[I, c] - sh_coords[J, c]) ** 2
                for i in range(sh_bf0[I], sh_bf0[I] + sh_nbf[I]):
                    for j in range(sh_bf0[J], sh_bf0[J] + sh_nbf[J]):
                        for x in range(5):
                            M[x, i, j] = 0.0
                for ip in range(sh_nprim[I]):
                    a = sh_expnts[I, ip]
                    for jp in range(sh_nprim[J]):
                        b = sh_expnts[J, jp]
                        inv = 1.0 / (a + b)
                        if a * b * inv * AB2 > 46.0:
                            continue
                        f = math.exp(-a * b * inv * AB2) * (math.pi * inv) ** 1.5
                        for c in range(3):
                            P = (a * sh_coords[I, c] + b * sh_coords[J, c]) * inv
                            _overlaps_1d(sh_L[I], sh_L[J] + 2, P - sh_coords[I, c], P - sh_coords[J, c], 0.5 * inv, T[c])
                        for i in range(sh_bf0[I], sh_bf0[I] + sh_nbf[I]):
                            for j in range(sh_bf0[J], sh_bf0[J] + sh_nbf[J]):
                                for c in range(3):
                                    B = sh_coords[J, c]
                                    la = bf_lmn[i, c]
                                    lb = bf_lmn[j, c]
                                    m0[c] = T[c, la, lb]
                                    m1[c] = T[c, la, lb + 1] + B * T[c, la, lb]
                                    m2[c] = T[c, la, lb + 2] + 2.0 * B * T[c, la, lb + 1] + B * B * T[c, la, lb]
                                g = f * bf_coef[i, ip] * bf_coef[j, jp]
                                M[0, i, j] += g * m0[0] * m0[1] * m0[2]
                                M[1, i, j] += g * m1[0] * m0[1] * m0[2]
                                M[2, i, j] += g * m0[0] * m1[1] * m0[2]
                                M[3, i, j] += g * m0[0] * m0[1] * m1[2]
                                M[4, i, j] += g * (m2[0] * m0[1] * m0[2] + m0[0] * m2[1] * m0[2] + m0[0] * m0[1] * m2[2])
                for i in range(sh_bf0[I], sh_bf0[I] + sh_nbf[I]):
                    for j in range(sh_bf0[J], sh_bf0[J] + sh_nbf[J]):
                        for x in range(5):
                            M[x, j, i] = M[x, i, j]


# ---------------------------------------------------------------------------------------
# Edmiston-Ruedenberg
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _rotate_rows(V, a, b, c, s):
    """``(V[a], V[b]) <- (c V[a] + s V[b], c V[b] - s V[a])``. A row that is not stored (-1) counts as zero."""
    if a >= 0 and b >= 0:
        for q in range(V.shape[1]):
            va = V[a, q]
            vb = V[b, q]
            V[a, q] = c * va + s * vb
            V[b, q] = c * vb - s * va
    elif a >= 0 or b >= 0:
        a = max(a, b)
        for q in range(V.shape[1]):
            V[a, q] *= c


@njit(parallel=True, **_NB)
def rotate_pairs(nthreads, V, row, U, tolerance, max_sweeps, history):
    """
    Maximize ``sum_i |v_ii|^2`` by sweeps over all pairs of orbitals, from the vectors ``v_ij = V[row[i, j]]``.

    ``row`` is symmetric; -1 marks the pairs of orbitals that do not overlap, whose vectors count as zero. In every round
    first the angles of all its pairs are computed, then the vectors are rotated in blocks: those between two pairs of the
    round belong to this block alone. The other arguments and the result are those of :func:`rotate_columns`.
    """
    n = row.shape[0]
    naux = V.shape[1]
    rounds = tournament(n)
    npairs = rounds.shape[1]
    gain = np.zeros(npairs)
    least = _least_gain(tolerance, n)
    cos = np.ones(npairs)
    sin = np.zeros(npairs)
    for sweep in range(max_sweeps):
        gain[:] = 0.0
        for r in range(rounds.shape[0]):
            for p in prange(npairs):
                i = rounds[r, p, 0]
                j = rounds[r, p, 1]
                cos[p] = 1.0
                sin[p] = 0.0
                if j < 0 or row[i, j] < 0:
                    continue
                a = row[i, i]
                b = row[j, j]
                m = row[i, j]
                A = 0.0
                B = 0.0
                size = 0.0
                for q in range(naux):
                    d = V[a, q] - V[b, q]
                    A += V[m, q] * V[m, q] - 0.25 * d * d
                    B += d * V[m, q]
                    size += V[a, q] * V[a, q] + V[b, q] * V[b, q]
                g, raised = _best_rotation(A, B, size)
                gain[p] += raised
                if raised >= least:
                    cos[p] = math.cos(g)
                    sin[p] = math.sin(g)
            counter = np.zeros(1, np.int64)
            for t in prange(nthreads):
                while True:
                    p = fetch_increment(counter)
                    if p >= npairs:
                        break
                    s = sin[p]
                    if s == 0.0:
                        continue
                    c = cos[p]
                    i = rounds[r, p, 0]
                    j = rounds[r, p, 1]
                    a = row[i, i]
                    b = row[j, j]
                    m = row[i, j]
                    for q in range(naux):
                        ii = V[a, q]
                        jj = V[b, q]
                        ij = V[m, q]
                        V[a, q] = c * c * ii + 2.0 * c * s * ij + s * s * jj
                        V[b, q] = c * c * jj - 2.0 * c * s * ij + s * s * ii
                        V[m, q] = (c * c - s * s) * ij + c * s * (jj - ii)
                    for q in range(U.shape[1]):
                        ui = U[i, q]
                        uj = U[j, q]
                        U[i, q] = c * ui + s * uj
                        U[j, q] = c * uj - s * ui
                    for o in range(npairs):
                        # the block of two pairs that both rotate is done once, from the first of them
                        if o == p or (sin[o] != 0.0 and o < p):
                            continue
                        k = rounds[r, o, 0]
                        l = rounds[r, o, 1]
                        _rotate_rows(V, row[i, k], row[j, k], c, s)
                        if l >= 0:
                            _rotate_rows(V, row[i, l], row[j, l], c, s)
                            if sin[o] != 0.0:
                                _rotate_rows(V, row[i, k], row[i, l], cos[o], sin[o])
                                _rotate_rows(V, row[j, k], row[j, l], cos[o], sin[o])
        history[sweep] = gain.sum() / n
        if history[sweep] < tolerance:
            return sweep + 1
    return max_sweeps


@njit(**_NB)
def _flush(rows, functions, count, nA, orbitals, listed, naux, work, out):
    """Add ``C[nu, j] rows[ia, nu, P]`` to ``out[ia, j, P]`` for the ``count`` functions nu collected so far. ``work`` is a work
    array of the thread."""
    nj = listed.shape[0]
    if count == 0 or nj == 0:
        return
    W = work[:nj * count].reshape((nj, count))
    part = work[nj * count:nj * (count + naux)].reshape((nj, naux))
    for j in range(nj):
        for q in range(count):
            W[j, q] = orbitals[functions[q], listed[j]]
    for ia in range(nA):
        np.dot(W, rows[ia, :count], part)
        o = out[ia * nj * naux:(ia + 1) * nj * naux]
        for j in range(nj):
            for q in range(naux):
                o[j * naux + q] += part[j, q]


@njit(parallel=True, **_NB)
def half_transform(nthreads, work, pair_ptr, pair_index, pair_J, orbitals, partner_ptr, partner, X, X_offset,
                   kernel, dims, c2s_flat, c2s_off, sph_off, aux_nsph, collect):
    """
    ``X[mu, j, P] = sum_nu w (mu nu|P) C[nu, j]`` for the functions ``mu`` of the shells ``work`` over the functions
    ``nu <= mu`` (``w = 1/2`` for ``nu = mu``), from integrals that are evaluated here and not stored.

    ``pair_index[pair_ptr[I]:pair_ptr[I + 1]]`` are the shell pairs ``(I, J)`` with ``J <= I`` that pass the screening.
    ``orbitals`` is ``C`` in rows of orbitals per function. For shell ``I`` only the orbitals
    ``partner[partner_ptr[I]:partner_ptr[I + 1]]`` are needed; they are the second index of its block of ``X``, which begins at
    ``X_offset[k]`` for ``I = work[k]``. ``kernel`` and ``dims`` are the arguments of the integral kernel
    (:func:`pyfock.Integrals.df_algo11_helpers._compute_pair_rows`); the auxiliary functions are transformed to spherical ones.
    The integrals of ``collect`` functions ``nu`` are transformed at a time, with a matrix product.
    """
    (bfs_coords, bfs_lmn, bfs_nprim, bfs_expnts, bf_coef, shell_off, shell_nbf, shell_l, aux_coords, aux_lmn, aux_nprim,
     aux_expnts, aux_coef, aux_off, aux_nbf, aux_l, Q_pair, Q_aux, threshold, sao, projectors, omega2) = kernel
    maxA, maxC, lmaxA, lmaxC, maxpp = dims[0], dims[1], dims[2], dims[3], dims[4]
    naux_cart = aux_coords.shape[0]
    naux = sph_off[-1] + aux_nsph[-1]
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
        rows = np.zeros((maxA * maxA, naux_cart))
        collected = np.zeros((maxA, collect + maxA, naux))
        functions = np.zeros(collect + maxA, np.int64)
        buffer = np.empty(orbitals.shape[1] * (collect + maxA + naux))
        while True:
            k = fetch_increment(counter)
            if k >= work.shape[0]:
                break
            I = work[k]
            nA = shell_nbf[I]
            listed = partner[partner_ptr[I]:partner_ptr[I + 1]]
            nj = listed.shape[0]
            out = X[X_offset[k]:X_offset[k] + nA * nj * naux]
            out[:] = 0.0
            count = 0
            for e in range(pair_ptr[I], pair_ptr[I + 1]):
                p = pair_index[e]
                J = pair_J[p]
                nB = shell_nbf[J]
                _compute_pair_rows(I, J, rows, bfs_coords, bfs_lmn, bfs_nprim, bfs_expnts, bf_coef, shell_off, shell_nbf,
                                   shell_l, aux_coords, aux_lmn, aux_nprim, aux_expnts, aux_coef, aux_off, aux_nbf, aux_l,
                                   Q_pair[p], Q_aux, threshold, sao, projectors, omega2, roots, weights,
                                   g[0], g[1], g[2], S[0], S[1], S[2], blk[0], blk[1], blk[2],
                                   ppf[0], ppf[1], ppf[2], ppf[3], ppf[4], ppf[5], ppi[0], ppi[1],
                                   comp[0], comp[1], comp[2], comp[3], comp[4], comp[5], comp[6], comp[7], comp[8])
                for ia in range(nA):
                    for ib in range(nB):
                        functions[count + ib] = shell_off[J] + ib
                        line = collected[ia, count + ib]
                        if I == J and ib > ia:
                            line[:] = 0.0
                            continue
                        r = (ia * (ia + 1)) // 2 + ib if I == J else ia * nB + ib
                        w = 0.5 if I == J and ia == ib else 1.0
                        # spherical auxiliary functions; the shells that the screening leaves out are zero
                        col = 0
                        for K in range(aux_off.shape[0]):
                            nC = aux_nbf[K]
                            nS = aux_nsph[K]
                            s0 = sph_off[K]
                            if Q_pair[p] * Q_aux[K] <= threshold:
                                for m in range(nS):
                                    line[s0 + m] = 0.0
                                continue
                            for m in range(nS):
                                acc = 0.0
                                for c in range(nC):
                                    acc += c2s_flat[c2s_off[K] + m * nC + c] * rows[r, col + c]
                                line[s0 + m] = w * acc
                            col += nC
                count += nB
                if count >= collect:
                    _flush(collected, functions, count, nA, orbitals, listed, naux, buffer, out)
                    count = 0
            _flush(collected, functions, count, nA, orbitals, listed, naux, buffer, out)


@njit(parallel=True, **_NB)
def second_transform(nthreads, row, work, X, X_offset, orbitals, shell_off, shell_nbf, position, naux, V):
    """
    ``V[row[i, j], P] += sum_mu C[mu, i] X[mu, j, P] + C[mu, j] X[mu, i, P]`` for the pairs of orbitals with a row, over the
    functions of the shells ``work`` (:func:`half_transform`). ``position[k, j]`` is the place of orbital ``j`` in the block of
    shell ``work[k]``, -1 if it is not there; ``position[k, -1]`` is the number of its orbitals.
    """
    n = orbitals.shape[1]
    longest = 0
    for k in range(work.shape[0]):
        longest += shell_nbf[work[k]]
    # A thread takes all partners i of an orbital j: first those up to j, then the others, so no two threads share a row
    for turn in range(2):
        counter = np.zeros(1, np.int64)
        for t in prange(nthreads):
            half = np.empty((longest, naux))
            functions = np.empty(longest, np.int64)
            partners = np.empty(n, np.int64)
            buffer = np.empty(n * (longest + naux))
            while True:
                j = fetch_increment(counter)
                if j >= n:
                    break
                ni = 0
                for i in range(0 if turn == 0 else j + 1, j + 1 if turn == 0 else n):
                    if row[i, j] >= 0:
                        partners[ni] = i
                        ni += 1
                count = 0
                for k in range(work.shape[0]):
                    place = position[k, j]
                    if place < 0:
                        continue
                    for ia in range(shell_nbf[work[k]]):
                        o = X_offset[k] + (ia * position[k, -1] + place) * naux
                        for q in range(naux):
                            half[count, q] = X[o + q]
                        functions[count] = shell_off[work[k]] + ia
                        count += 1
                if ni == 0 or count == 0:
                    continue
                W = buffer[:ni * count].reshape((ni, count))
                part = buffer[ni * count:ni * (count + naux)].reshape((ni, naux))
                for e in range(ni):
                    for q in range(count):
                        W[e, q] = orbitals[functions[q], partners[e]]
                np.dot(W, half[:count], part)
                for e in range(ni):
                    line = V[row[partners[e], j]]
                    f = 2.0 if partners[e] == j else 1.0
                    for q in range(naux):
                        line[q] += f * part[e, q]
