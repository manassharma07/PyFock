"""
Nonlocal correlation of Vydrov and Van Voorhis (VV10) and its revision by Sabatini, Gorni and de Gironcoli (rVV10):

    E = int rho(r) [ beta + 1/2 int rho(r') Phi(r, r') dr' ] dr ,      beta = (3 / b^2)^(3/4) / 32 .

With ``R = |r - r'|``, the local band gap ``w`` and the damping ``kappa``

    w(r) = sqrt( C |grad rho / rho|^4 + 4 pi rho / 3 ) ,      kappa(r) = b (3 pi / 2) (rho / 9 pi)^(1/6)

the kernels are, with ``g = w R^2 + kappa`` (VV10) and ``z = (w / kappa) R^2 + 1`` (rVV10),

    VV10:   Phi = -3 / [ 2 g g' (g + g') ]
    rVV10:  Phi = -3 / [ 2 kappa^(3/2) kappa'^(3/2) z z' (z + z') ] .

The parameters ``b`` (short-range damping) and ``C`` (the C6 coefficients) belong to the functional that the term is
combined with (``get_nonlocal_correlation`` of :mod:`pyfock.XC.xcfunc_handler`).

O. A. Vydrov and T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010);
R. Sabatini, T. Gorni and S. de Gironcoli, Phys. Rev. B 87, 041108(R) (2013).

Evaluation
----------
On a grid of ``n`` points the double integral is a sum over the ``n (n + 1) / 2`` pairs of points, evaluated here with
one division per pair and both points updated at once:

    p = 1 / [ g_i g_j (g_i + g_j) ] ,
    F_i += m_j p ,    U_i += m_j p [1 / g_i + 1 / (g_i + g_j)] ,    W_i += R^2 (the same) ,    and i <-> j,

which gives the energy (``F``) and the derivatives with respect to ``kappa`` (``U``) and ``w`` (``W``). Both kernels
have this form: rVV10 has ``w / kappa`` in the place of ``w``, 1 in the place of ``kappa`` and ``kappa^(-3/2)`` in the
weights ``m``. The points are sorted into compact leaves; the pairs of two leaves are evaluated in single precision
with coordinates relative to the centre of the first leaf (so that small distances are exact), and their sums are
accumulated in double precision.
"""
import math

import numba
import numpy as np
from numba import njit, prange

__all__ = ['RHO_CUTOFF', 'nonlocal_beta', 'nonlocal_correlation', 'spatial_order']

RHO_CUTOFF = 1e-8
"""Grid points with a smaller density are left out of the double integral."""

LEAF = 128
"""Points of one leaf."""

_PAIR_OPTIONS = dict(cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)


def nonlocal_beta(b):
    """The constant ``beta`` that makes the nonlocal correlation vanish for the uniform electron gas."""
    return (3.0 / (b * b)) ** 0.75 / 32.0


@njit(parallel=True, **_PAIR_OPTIONS)
def _local_quantities(rho, sigma, b, C, w, k, dw_drho, dw_dsigma):
    """``w``, ``kappa`` and the derivatives of ``w``; ``dkappa/drho = kappa / (6 rho)``."""
    kfac = b * 1.5 * math.pi * (9.0 * math.pi) ** (-1.0 / 6.0)
    for i in prange(rho.shape[0]):
        r = rho[i]
        s = sigma[i] / (r * r)
        gap = C * s * s
        wi = math.sqrt(gap + 4.0 * math.pi / 3.0 * r)
        w[i] = wi
        k[i] = kfac * r ** (1.0 / 6.0)
        dw_drho[i] = (2.0 * math.pi / 3.0 - 2.0 * gap / r) / wi
        dw_dsigma[i] = C * s / (r * r * wi)


@njit(**_PAIR_OPTIONS)
def _leaf_pair(B, nA, nB, same, sums):
    """
    The pairs of the points ``i`` of leaf A and ``j`` of leaf B. ``B`` holds nine rows of ``LEAF`` single-precision
    numbers for either leaf (x, y, z, w, kappa, m and the sums F, U, W of leaf B), leaf A from row 9 on. With
    ``same`` only the ordered pairs of one leaf are summed. ``sums[3, LEAF]`` receives F, U, W of leaf A.
    """
    S = LEAF
    A = 9 * LEAF
    for i in range(nA):
        xi = B[A + i]
        yi = B[A + S + i]
        zi = B[A + 2 * S + i]
        wi = B[A + 3 * S + i]
        ki = B[A + 4 * S + i]
        mi = B[A + 5 * S + i]
        fi = np.float32(0.0)
        ui = np.float32(0.0)
        vi = np.float32(0.0)
        one = np.float32(1.0)
        n = i if same else nB
        for j in range(n):
            dx = xi - B[j]
            dy = yi - B[S + j]
            dz = zi - B[2 * S + j]
            r2 = dx * dx + dy * dy + dz * dz
            gi = wi * r2 + ki
            gj = B[3 * S + j] * r2 + B[4 * S + j]
            gij = gi * gj
            s = gi + gj
            p = one / (gij * s)
            q = p * s                    # 1 / (g_i g_j); p^2 would underflow for large g
            h = p * gij                  # 1 / (g_i + g_j)
            mjp = B[5 * S + j] * p
            mip = mi * p
            a = mjp * (gj * q + h)
            c = mip * (gi * q + h)
            fi += mjp
            ui += a
            vi += a * r2
            B[6 * S + j] += mip
            B[7 * S + j] += c
            B[8 * S + j] += c * r2
        sums[0, i] = fi
        sums[1, i] = ui
        sums[2, i] = vi


@njit(parallel=True, **_PAIR_OPTIONS)
def _pair_sums(bin_ptr, bin_leaf, coords, w, k, m, F, U, W):
    """``F``, ``U`` and ``W`` of the module documentation for all pairs of points; ``bin_leaf[bin_ptr[t]:...]`` are the
    leaves whose row of the triangle thread ``t`` evaluates."""
    n = coords.shape[0]
    nleaf = (n + LEAF - 1) // LEAF
    nthreads = bin_ptr.shape[0] - 1
    acc = np.zeros((nthreads, 3, n))
    for t in prange(nthreads):
        B = np.empty(18 * LEAF, dtype=np.float32)
        sums = np.empty((3, LEAF), dtype=np.float32)
        A = 9 * LEAF
        S = LEAF
        for q in range(bin_ptr[t], bin_ptr[t + 1]):
            la = bin_leaf[q]
            a0 = la * LEAF
            nA = min(LEAF, n - a0)
            cx = 0.0
            cy = 0.0
            cz = 0.0
            for i in range(nA):
                cx += coords[a0 + i, 0]
                cy += coords[a0 + i, 1]
                cz += coords[a0 + i, 2]
            cx /= nA
            cy /= nA
            cz /= nA
            for i in range(nA):
                B[A + i] = coords[a0 + i, 0] - cx
                B[A + S + i] = coords[a0 + i, 1] - cy
                B[A + 2 * S + i] = coords[a0 + i, 2] - cz
                B[A + 3 * S + i] = w[a0 + i]
                B[A + 4 * S + i] = k[a0 + i]
                B[A + 5 * S + i] = m[a0 + i]
            for lb in range(la + 1):
                b0 = lb * LEAF
                nB = min(LEAF, n - b0)
                for j in range(nB):
                    B[j] = coords[b0 + j, 0] - cx
                    B[S + j] = coords[b0 + j, 1] - cy
                    B[2 * S + j] = coords[b0 + j, 2] - cz
                    B[3 * S + j] = w[b0 + j]
                    B[4 * S + j] = k[b0 + j]
                    B[5 * S + j] = m[b0 + j]
                    B[6 * S + j] = 0.0
                    B[7 * S + j] = 0.0
                    B[8 * S + j] = 0.0
                _leaf_pair(B, nA, nB, la == lb, sums)
                for c in range(3):
                    for j in range(nB):
                        acc[t, c, b0 + j] += B[(6 + c) * S + j]
                    for i in range(nA):
                        acc[t, c, a0 + i] += sums[c, i]
    nblk = (n + 1023) // 1024
    for blk in prange(nblk):
        for i in range(blk * 1024, min(n, (blk + 1) * 1024)):
            # the pair of the point with itself: R = 0, g = kappa
            f = m[i] / (2.0 * k[i] ** 3)
            u = 1.5 * f / k[i]
            v = 0.0
            for t in range(nthreads):
                f += acc[t, 0, i]
                u += acc[t, 1, i]
                v += acc[t, 2, i]
            F[i] = f
            U[i] = u
            W[i] = v


def spatial_order(coords):
    """A permutation of the points that makes consecutive runs of ``LEAF`` points compact (recursive bisection along
    the longest axis)."""
    order = np.arange(coords.shape[0])
    stack = [(0, coords.shape[0])]
    while stack:
        a, b = stack.pop()
        if b - a <= LEAF:
            continue
        block = coords[order[a:b]]
        axis = int(np.argmax(block.max(axis=0) - block.min(axis=0)))
        half = max(1, int(round((b - a) / 2 / LEAF))) * LEAF
        order[a:b] = order[a:b][np.argpartition(block[:, axis], half - 1 if half < b - a else b - a - 1)]
        if half < b - a:
            stack.append((a, a + half))
            stack.append((a + half, b))
    return order


def _row_bins(nleaf, nthreads):
    """Rows of the triangle of leaf pairs, dealt out to the threads in turn from the longest to the shortest."""
    rows = np.arange(nleaf - 1, -1, -1, dtype=np.int64)
    turn = np.arange(nleaf) % (2 * nthreads)
    owner = np.where(turn < nthreads, turn, 2 * nthreads - 1 - turn)
    bins = [rows[owner == t] for t in range(nthreads)]
    ptr = np.zeros(nthreads + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(x) for x in bins])
    return ptr, np.concatenate(bins) if nleaf else np.zeros(0, dtype=np.int64)


def nonlocal_correlation(coords, weights, rho, sigma, b, C, kernel='vv10'):
    """
    Nonlocal correlation energy and its functional derivatives on a grid.

    Parameters
    ----------
    coords, weights : (n, 3), (n,) ndarray     grid (Bohr); fastest when the points are in the order of
        :func:`spatial_order`
    rho, sigma : (n,) ndarray                  density and squared norm of its gradient
    b, C : float                               parameters of the functional
    kernel : {'vv10', 'rvv10'}

    Returns
    -------
    exc, vrho, vsigma : (n,) ndarray
        Energy per electron, ``dE/drho`` and ``dE/dsigma`` as for a semilocal functional (zero where
        ``rho < RHO_CUTOFF``); the energy is ``sum(weights * rho * exc)``.
    """
    if kernel not in ('vv10', 'rvv10'):
        raise ValueError(f"Unknown nonlocal correlation kernel {kernel!r}; use 'vv10' or 'rvv10'.")
    exc = np.zeros(rho.shape[0])
    vrho = np.zeros(rho.shape[0])
    vsigma = np.zeros(rho.shape[0])
    keep = np.nonzero(rho >= RHO_CUTOFF)[0]
    n = keep.shape[0]
    if n == 0:
        return exc, vrho, vsigma
    r = np.ascontiguousarray(rho[keep])
    w, k, dw_drho, dw_dsigma = (np.empty(n) for _ in range(4))
    _local_quantities(r, np.ascontiguousarray(sigma[keep]), float(b), float(C), w, k, dw_drho, dw_dsigma)
    points = np.ascontiguousarray(coords[keep])
    m = weights[keep] * r
    F, U, W = np.empty(n), np.empty(n), np.empty(n)
    nleaf = (n + LEAF - 1) // LEAF
    bins = _row_bins(nleaf, int(numba.get_num_threads()))
    beta = nonlocal_beta(b)
    if kernel == 'vv10':
        _pair_sums(*bins, points, w, k, m, F, U, W)
        exc[keep] = beta - 0.75 * F
        vrho[keep] = beta - 1.5 * F + 1.5 * (U * k / 6.0 + W * r * dw_drho)
        vsigma[keep] = 1.5 * W * r * dw_dsigma
    else:
        s = k ** -1.5
        _pair_sums(*bins, points, w / k, np.ones(n), m * s, F, U, W)
        # s ~ rho^(-1/4), and w / kappa has the derivative (dw/drho - w / (6 rho)) / kappa
        exc[keep] = beta - 0.75 * s * F
        vrho[keep] = beta + s * (-1.125 * F + 1.5 * W * (r * dw_drho - w / 6.0) / k)
        vsigma[keep] = 1.5 * s * W * r * dw_dsigma / k
    return exc, vrho, vsigma
