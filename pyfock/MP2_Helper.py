"""
Numba kernels of :mod:`pyfock.MP2`.

The integrals ``(ia|jb) = B_ia . B_jb`` of a pair of occupied orbitals are one matrix product of the fitted integrals. A thread
forms them for one orbital ``i`` and a few orbitals ``j`` at a time, adds up the energy of the pairs and forgets them, so the
memory is that of the fitted integrals.
"""
import numpy as np
from numba import njit, prange

from .Integrals.parallel_helpers import fetch_increment

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')

BLOCK = 32
"""Edge of the square blocks in which an integral matrix and its transpose are read."""


@njit(**_NB)
def _pair_energies(K, e_pair, ev_left, ev_right, exchange):
    """``(sum K_ba^2 / D, sum K_ba K_ab / D)`` with ``D = e_pair - e_a - e_b``; the second sum only with ``exchange``."""
    nb, na = K.shape
    direct = 0.0
    crossed = 0.0
    for b0 in range(0, nb, BLOCK):
        b1 = min(nb, b0 + BLOCK)
        for a0 in range(0, na, BLOCK):
            a1 = min(na, a0 + BLOCK)
            for b in range(b0, b1):
                e = e_pair - ev_right[b]
                s = 0.0
                x = 0.0
                if exchange:
                    for a in range(a0, a1):
                        r = np.float64(K[b, a]) / (e - ev_left[a])
                        s += K[b, a] * r
                        x += K[a, b] * r
                else:
                    for a in range(a0, a1):
                        r = np.float64(K[b, a]) / (e - ev_left[a])
                        s += K[b, a] * r
                direct += s
                crossed += x
    return direct, crossed


@njit(parallel=True, **_NB)
def pair_energies(nthreads, B_left, B_right, eo_left, ev_left, eo_right, ev_right, same_spin, nblock):
    """
    ``(E, X)`` for every pair ``(i, j)`` of occupied orbitals: ``E = sum_ab (ia|jb)^2 / D`` and
    ``X = sum_ab (ia|jb) (ib|ja) / D`` with ``D = e_i + e_j - e_a - e_b``.

    ``B_left[i, a, Q]`` and ``B_right[j, b, Q]`` are the fitted integrals of the two electrons. With ``same_spin`` both are the
    same, only the pairs ``i >= j`` are evaluated, and the other ones are filled in by symmetry; otherwise ``X`` is zero.
    """
    no_l, nv_l, naux = B_left.shape
    no_r, nv_r, _ = B_right.shape
    E = np.zeros((2, no_l, no_r))
    ntasks = 0
    for i in range(no_l):
        ntasks += (i if same_spin else no_r - 1) // nblock + 1
    tasks = np.empty((ntasks, 2), np.int64)
    n = 0
    for i in range(no_l - 1, -1, -1):
        for j0 in range(0, i + 1 if same_spin else no_r, nblock):
            tasks[n, 0] = i
            tasks[n, 1] = j0
            n += 1
    counter = np.zeros(1, np.int64)
    for t in prange(nthreads):
        K = np.empty((nblock * nv_r, nv_l), dtype=B_left.dtype)
        while True:
            k = fetch_increment(counter)
            if k >= ntasks:
                break
            i, j0 = tasks[k]
            j1 = min(j0 + nblock, i + 1 if same_spin else no_r)
            block = K[:(j1 - j0) * nv_r]
            np.dot(B_right[j0:j1].reshape(((j1 - j0) * nv_r, naux)), B_left[i].T, block)
            for j in range(j0, j1):
                d, x = _pair_energies(block[(j - j0) * nv_r:(j - j0 + 1) * nv_r], eo_left[i] + eo_right[j], ev_left, ev_right,
                                      same_spin)
                E[0, i, j] = d
                E[1, i, j] = x
                if same_spin:
                    E[0, j, i] = d
                    E[1, j, i] = x
    return E


@njit(parallel=True, **_NB)
def virtual_density(nthreads, B, e_occ, e_vir):
    """
    MP2 correlation energy of a closed shell and the density matrix of its virtual orbitals,
    ``D_ab = 2 sum_ijc t_ij^ac (2 t_ij^bc - t_ij^cb)``.

    The matrix products are in the precision of the fitted integrals ``B[i, a, Q]``.
    """
    no, nv, naux = B.shape
    real = B.dtype
    pairs = no * (no + 1) // 2
    nt = min(nthreads, pairs)
    energies = np.zeros(nt)
    densities = np.zeros((nt, nv, nv))
    counter = np.zeros(1, np.int64)
    for t in prange(nt):
        T, part = np.empty((nv, nv), dtype=real), np.empty((nv, nv), dtype=real)
        left, right = np.empty((nv, 2 * nv), dtype=real), np.empty((nv, 2 * nv), dtype=real)
        while True:
            p = fetch_increment(counter)
            if p >= pairs:
                break
            i = int((np.sqrt(8.0 * p + 1.0) - 1.0) / 2.0)
            while i * (i + 1) // 2 > p:
                i -= 1
            while (i + 1) * (i + 2) // 2 <= p:
                i += 1
            j = p - i * (i + 1) // 2
            np.dot(B[i], B[j].T, T)
            f = 1.0 if i == j else 2.0
            e = 0.0
            for a in range(nv):
                for b in range(nv):
                    r = T[a, b] / (e_occ[i] + e_occ[j] - e_vir[a] - e_vir[b])
                    e += r * (2.0 * T[a, b] - T[b, a])
                    right[a, b] = r
            energies[t] += f * e
            # t_ij is the transposed matrix of t_ji: both orders of the pair with one matrix product
            for a in range(nv):
                for b in range(nv):
                    x, y = right[a, b], right[b, a]
                    left[a, b], left[a, nv + b] = x, y
            for a in range(nv):
                for b in range(nv):
                    right[a, b] = 2 * left[a, b] - left[a, nv + b]
                    right[a, nv + b] = 2 * left[a, nv + b] - left[a, b]
            np.dot(left, right.T, part)
            for a in range(nv):
                for b in range(nv):
                    densities[t, a, b] += f * part[a, b]
    density = np.zeros((nv, nv))
    for t in range(nt):
        density += densities[t]
    return energies.sum(), 0.5 * (density + density.T)
