"""
Nonlocal correlation (VV10, rVV10) on the GPU: the double sum of :mod:`pyfock.XC.nonlocal_correlation` (see there for
the method, the literature and the definitions of ``F``, ``U`` and ``W``).

The points are taken in runs of ``LEAF`` consecutive ones (compact when the points are sorted spatially). One block of
the kernel owns one run: it copies the runs of the whole grid one after the other into shared memory, and each of its
threads sums the pairs of one point. All ordered pairs are evaluated, which costs twice the arithmetic of the CPU but
needs no accumulation into shared results. The pairs are evaluated in single precision, from offsets relative to the
centres of the two runs plus the distance of the centres, which is formed in double precision; the sums over a run
are accumulated in double precision.
"""
import numpy as np
from numba import cuda

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only install
    cp = None

from .nonlocal_correlation import RHO_CUTOFF, nonlocal_beta

__all__ = ['nonlocal_correlation_cupy']

LEAF = 128
"""Points of one run, and threads of one block."""

PAIRS_PER_LAUNCH = 2 ** 35
"""Pairs of one kernel launch: keeps a launch well below a second, so that a display GPU stays responsive."""


@cuda.jit(fastmath=True, cache=True)
def _pair_sums_kernel(first, n, points, centres, out):
    """``out[0..2, i]`` = ``F``, ``U``, ``W`` of the points ``i`` of run ``first + block``; ``points`` holds the rows
    x, y, z (relative to the centre of the run), w, kappa and m."""
    run = first + cuda.blockIdx.x
    t = cuda.threadIdx.x
    tile = cuda.shared.array((6, LEAF), np.float32)
    i = run * LEAF + t
    xi = points[0, i]
    yi = points[1, i]
    zi = points[2, i]
    wi = points[3, i]
    ki = points[4, i]
    one = np.float32(1.0)
    f_sum = 0.0
    u_sum = 0.0
    v_sum = 0.0
    for other in range(centres.shape[1]):
        j = other * LEAF + t
        for c in range(6):
            tile[c, t] = points[c, j]
        cuda.syncthreads()
        x = xi + np.float32(centres[0, run] - centres[0, other])
        y = yi + np.float32(centres[1, run] - centres[1, other])
        z = zi + np.float32(centres[2, run] - centres[2, other])
        f = np.float32(0.0)
        u = np.float32(0.0)
        v = np.float32(0.0)
        for q in range(LEAF):
            dx = x - tile[0, q]
            dy = y - tile[1, q]
            dz = z - tile[2, q]
            r2 = dx * dx + dy * dy + dz * dz
            gi = wi * r2 + ki
            gj = tile[3, q] * r2 + tile[4, q]
            gij = gi * gj
            s = gi + gj
            p = one / (gij * s)
            mp = tile[5, q] * p
            a = mp * (gj * (p * s) + p * gij)
            f += mp
            u += a
            v += a * r2
        f_sum += f
        u_sum += u
        v_sum += v
        cuda.syncthreads()
    if i < n:
        out[0, i] = f_sum
        out[1, i] = u_sum
        out[2, i] = v_sum


def _pair_sums(coords, w, k, m):
    """``(3, n)`` device array of ``F``, ``U`` and ``W``, on the current stream."""
    n = coords.shape[0]
    nrun = (n + LEAF - 1) // LEAF
    padded = nrun * LEAF
    # the padding repeats the last point with the weight zero
    index = cp.minimum(cp.arange(padded), n - 1)
    r = coords[index].reshape(nrun, LEAF, 3)
    centres = r.mean(axis=1)
    points = cp.empty((6, padded), dtype=cp.float32)
    points[:3] = (r - centres[:, None, :]).reshape(padded, 3).T
    points[3] = w[index]
    points[4] = k[index]
    points[5] = m[index]
    points[5, n:] = 0.0
    centres = cp.ascontiguousarray(centres.T)
    out = cp.empty((3, n), dtype=cp.float64)
    nb_stream = cuda.external_stream(cp.cuda.get_current_stream().ptr)
    views = [cuda.as_cuda_array(a, sync=False) for a in (points, centres, out)]
    step = max(1, PAIRS_PER_LAUNCH // (LEAF * padded))
    for first in range(0, nrun, step):
        _pair_sums_kernel[min(step, nrun - first), LEAF, nb_stream](first, n, *views)
    return out


def nonlocal_correlation_cupy(coords, weights, rho, sigma, b, C, kernel='vv10'):
    """
    Device counterpart of :func:`pyfock.XC.nonlocal_correlation.nonlocal_correlation`: the same arguments and results
    as CuPy arrays, on the current stream.
    """
    if kernel not in ('vv10', 'rvv10'):
        raise ValueError(f"Unknown nonlocal correlation kernel {kernel!r}; use 'vv10' or 'rvv10'.")
    exc = cp.zeros(rho.shape[0])
    vrho = cp.zeros(rho.shape[0])
    vsigma = cp.zeros(rho.shape[0])
    keep = cp.flatnonzero(rho >= RHO_CUTOFF)
    n = int(keep.shape[0])
    if n == 0:
        return exc, vrho, vsigma
    r = rho[keep]
    s = sigma[keep] / (r * r)
    gap = C * s * s
    w = cp.sqrt(gap + 4.0 * np.pi / 3.0 * r)
    k = b * 1.5 * np.pi * (9.0 * np.pi) ** (-1.0 / 6.0) * r ** (1.0 / 6.0)
    dw_drho = (2.0 * np.pi / 3.0 - 2.0 * gap / r) / w
    dw_dsigma = C * s / (r * r * w)
    m = weights[keep] * r
    beta = nonlocal_beta(b)
    if kernel == 'vv10':
        F, U, W = _pair_sums(coords[keep], w, k, m)
        exc[keep] = beta - 0.75 * F
        vrho[keep] = beta - 1.5 * F + 1.5 * (U * k / 6.0 + W * r * dw_drho)
        vsigma[keep] = 1.5 * W * r * dw_dsigma
    else:
        t = k ** -1.5
        F, U, W = _pair_sums(coords[keep], w / k, cp.ones(n), m * t)
        exc[keep] = beta - 0.75 * t * F
        vrho[keep] = beta + t * (-1.125 * F + 1.5 * W * (r * dw_drho - w / 6.0) / k)
        vsigma[keep] = 1.5 * t * W * r * dw_dsigma / k
    return exc, vrho, vsigma
