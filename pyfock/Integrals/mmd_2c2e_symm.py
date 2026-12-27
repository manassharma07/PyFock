"""
Two-center two-electron integrals ``(P|Q)`` (the Coulomb metric of density fitting), shell pair
by shell pair with the McMurchie-Davidson scheme.

A Cartesian Gaussian on one centre is a short sum of Hermite Gaussians,
``x^l exp(-a x^2) = sum_t E^l_t Lambda_t`` with ``E^{l+1}_t = E^l_{t-1} / (2a) + (t+1) E^l_{t+1}``,
and the Coulomb interaction of two Hermite Gaussians on centres ``A`` and ``B`` is

    [Lambda_tuv | Lambda_t'u'v'] = 2 pi^(5/2) / (a b sqrt(a+b)) (-1)^(t'+u'+v') R_{t+t', u+u', v+v'}(rho, A - B),

``rho = a b / (a + b)``, with the Hermite Coulomb integrals ``R`` from the Boys function by the
usual recurrence. One table of ``R`` therefore serves all Cartesian components of a pair of
shells, which makes this much cheaper per integral than evaluating every pair of functions on
its own (:func:`pyfock.Integrals.rys_2c2e_symm`); the values agree to about 1e-13
(``tests/test_embedding_kernels.py``).

The rows are distributed over the threads so that every thread handles the same number of shell
pairs (row ``A`` takes the partners ``A, A+1, ..., A + n/2`` modulo ``n``).
"""
import math

import numpy as np
from numba import njit, prange

from .df_algo10_helpers import pack_basis_arrays
from .jk_4c2e import _boys_table, _boys_values

__all__ = ['mmd_2c2e_symm']

TWO_PI_52 = 2.0 * math.pi ** 2.5


@njit(cache=True, fastmath=True, nogil=True, error_model='numpy', boundscheck=False)
def _hermite_coefficients(alpha, lmax, sign, E):
    """``E[l, t]`` of ``x^l exp(-alpha x^2)`` for ``l <= lmax``; with ``sign = -1`` multiplied by ``(-1)^t``."""
    for l in range(lmax + 1):
        for t in range(lmax + 2):
            E[l, t] = 0.0
    E[0, 0] = 1.0
    h = 0.5 / alpha
    for l in range(lmax):
        for t in range(l + 2):
            v = 0.0
            if t > 0:
                v += h * E[l, t - 1]
            if t + 1 <= l:
                v += (t + 1) * E[l, t + 1]
            E[l + 1, t] = v
    if sign < 0:
        for l in range(lmax + 1):
            for t in range(1, l + 1, 2):
                E[l, t] = -E[l, t]


@njit(parallel=True, cache=True, fastmath=True, nogil=True, error_model='numpy', boundscheck=False)
def _metric_kernel(sh_cen, sh_l, sh_off, sh_nbf, sh_nprim, sh_exp, bf_coef, bf_lmn, boys, lmax, out):
    # every element of out is written (both triangles of every shell pair)
    nsh = sh_cen.shape[0]
    half = nsh // 2
    L1 = 2 * lmax + 1
    for A in prange(nsh):
        R = np.empty((L1, L1, L1, L1))
        fm = np.empty((L1, 1))
        Ea = np.empty((lmax + 1, lmax + 2))
        Eb = np.empty((lmax + 1, lmax + 2))
        ncmax = (lmax + 1) * (lmax + 2) // 2
        blk = np.empty((ncmax, ncmax))
        la = sh_l[A]
        a0 = sh_off[A]
        na = sh_nbf[A]
        # partners: A itself and the next `half` shells (cyclically); for an even number of shells
        # the opposite shell is shared by two rows and is taken by the lower one only
        for d in range(half + 1):
            B = A + d
            if B >= nsh:
                B -= nsh
            if d == half and nsh % 2 == 0 and A >= half:
                continue
            lb = sh_l[B]
            b0 = sh_off[B]
            nb = sh_nbf[B]
            L = la + lb
            X = sh_cen[A, 0] - sh_cen[B, 0]
            Y = sh_cen[A, 1] - sh_cen[B, 1]
            Z = sh_cen[A, 2] - sh_cen[B, 2]
            r2 = X * X + Y * Y + Z * Z
            for ia in range(na):
                for ib in range(nb):
                    blk[ia, ib] = 0.0
            for p in range(sh_nprim[A]):
                alpha = sh_exp[A, p]
                _hermite_coefficients(alpha, la, 1, Ea)
                for q in range(sh_nprim[B]):
                    beta = sh_exp[B, q]
                    _hermite_coefficients(beta, lb, -1, Eb)
                    rho = alpha * beta / (alpha + beta)
                    pref = TWO_PI_52 / (alpha * beta * math.sqrt(alpha + beta))
                    _boys_values(L + 1, rho * r2, 1.0, pref, boys, fm, 0)
                    f = 1.0
                    for n in range(L + 1):
                        R[n, 0, 0, 0] = f * fm[n, 0]
                        f *= -2.0 * rho
                    for N in range(1, L + 1):
                        for t in range(N + 1):
                            for u in range(N - t + 1):
                                v = N - t - u
                                for n in range(L - N + 1):
                                    if t > 0:
                                        val = X * R[n + 1, t - 1, u, v]
                                        if t > 1:
                                            val += (t - 1) * R[n + 1, t - 2, u, v]
                                    elif u > 0:
                                        val = Y * R[n + 1, t, u - 1, v]
                                        if u > 1:
                                            val += (u - 1) * R[n + 1, t, u - 2, v]
                                    else:
                                        val = Z * R[n + 1, t, u, v - 1]
                                        if v > 1:
                                            val += (v - 1) * R[n + 1, t, u, v - 2]
                                    R[n, t, u, v] = val
                    for ia in range(na):
                        fa = a0 + ia
                        l1 = bf_lmn[fa, 0]
                        m1 = bf_lmn[fa, 1]
                        n1 = bf_lmn[fa, 2]
                        ca = bf_coef[fa, p]
                        for ib in range(nb):
                            fb = b0 + ib
                            l2 = bf_lmn[fb, 0]
                            m2 = bf_lmn[fb, 1]
                            n2 = bf_lmn[fb, 2]
                            s = 0.0
                            for t in range(l1 % 2, l1 + 1, 2):
                                et = Ea[l1, t]
                                for u in range(m1 % 2, m1 + 1, 2):
                                    eu = et * Ea[m1, u]
                                    for v in range(n1 % 2, n1 + 1, 2):
                                        ev = eu * Ea[n1, v]
                                        for t2 in range(l2 % 2, l2 + 1, 2):
                                            e2 = ev * Eb[l2, t2]
                                            for u2 in range(m2 % 2, m2 + 1, 2):
                                                e3 = e2 * Eb[m2, u2]
                                                for v2 in range(n2 % 2, n2 + 1, 2):
                                                    s += e3 * Eb[n2, v2] * R[0, t + t2, u + u2, v + v2]
                            blk[ia, ib] += ca * bf_coef[fb, q] * s
            for ia in range(na):
                for ib in range(nb):
                    out[a0 + ia, b0 + ib] = blk[ia, ib]
                    out[b0 + ib, a0 + ia] = blk[ia, ib]
    return out


def mmd_2c2e_symm(basis):
    """
    Two-center two-electron integrals of all pairs of functions of ``basis`` (usually an
    auxiliary basis), ``(P|Q) = int int P(r) Q(r') / |r - r'| dr dr'``.

    Parameters
    ----------
    basis : Basis

    Returns
    -------
    (nbf, nbf) ndarray
        The symmetric matrix, in the Cartesian functions of ``basis``. Run with the number of
        Numba threads set by the caller.
    """
    packed = pack_basis_arrays(basis)
    bfs_coords, contr_norms, bfs_lmn, bfs_nprim, coeffs, prim_norms, expnts = packed
    bf_coef = np.ascontiguousarray(contr_norms[:, None] * coeffs * prim_norms)
    sh_off = np.ascontiguousarray(basis.shell_bfs_offset, dtype=np.int64)
    sh_nbf = np.ascontiguousarray(basis.bfs_nbfshell, dtype=np.int64)
    sh_l = np.ascontiguousarray(np.asarray(basis.shells, dtype=np.int64) - 1)
    sh_cen = np.ascontiguousarray(bfs_coords[sh_off])
    sh_nprim = np.ascontiguousarray(bfs_nprim[sh_off])
    sh_exp = np.ascontiguousarray(expnts[sh_off])
    lmax = int(sh_l.max())
    boys = _boys_table(2 * lmax)
    # The kernel writes every element, so the matrix is not initialized. It is allocated here and
    # not in the kernel: NumPy marks big arrays for transparent huge pages, an array allocated in a
    # Numba kernel gets small pages, and the Cholesky factorization of the metric and the
    # substitutions with its factor in every SCF iteration run faster on huge pages (fewer TLB
    # misses; 11815 functions on 16 threads: solve 32 -> 28 ms); the zeroing in the kernel was also
    # a serial pass over the matrix.
    nbf = int(basis.bfs_nao)
    out = np.empty((nbf, nbf))
    _metric_kernel(sh_cen, sh_l, sh_off, sh_nbf, sh_nprim, sh_exp, bf_coef,
                   np.ascontiguousarray(bfs_lmn, dtype=np.int64), boys, lmax, out)
    return out
