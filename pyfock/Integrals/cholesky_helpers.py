"""
Parallel solves with a Cholesky factor (density fitting: the fitting coefficients
``c = V^-1 gamma`` with ``V = L L^T`` in every SCF iteration).

A triangular solve with a large factor reads the whole factor once and does two floating-point
operations per element read, so it is limited by the memory bandwidth; one thread reaches only a
fraction of what the memory system delivers to many threads. The solves here take the rows of the
factor a block at a time: the forward substitution forms the dot products of the rows of a block
with the solution above them, in parallel over (row, chunk of columns) pieces that are summed in a
fixed order, and then solves the diagonal block; the backward substitution solves a diagonal block
and subtracts the solved values, times their rows, from all values above them, in parallel over
pieces of columns. Every value is computed in an order that depends only on the block and chunk
sizes, so the result does not depend on the number of threads.

The factor is stored by rows (C-contiguous, lower triangle): the memory that LAPACK's ``potrf``
with ``uplo='U'`` leaves in the column-major view of a symmetric row-major matrix, so no copy is
needed.
"""
import numpy as np
from numba import njit, prange

__all__ = ['cho_solve_rows']

# reassociation lets the dot products vectorize; the order of every sum is still fixed by the code and
# the block and chunk sizes
_NB = dict(cache=True, nogil=True, error_model='numpy', fastmath={'reassoc', 'contract'})


@njit(parallel=True, **_NB)
def _row_dots(L, y, k0, k1, chunk, partial):
    """``partial[(r - k0) * nchunks + q] = sum_{c in chunk q} L[r, c] y[c]`` for the rows
    ``k0 <= r < k1`` and the chunks of the columns ``c < k0``, in parallel over all pieces."""
    nchunks = (k0 + chunk - 1) // chunk
    nitems = (k1 - k0) * nchunks
    for w in prange(nitems):
        r = k0 + w // nchunks
        q = w % nchunks
        c0 = q * chunk
        c1 = min(k0, c0 + chunk)
        row = L[r, c0:c1]
        ys = y[c0:c1]
        s = 0.0
        for t in range(c1 - c0):
            s += row[t] * ys[t]
        partial[w] = s


@njit(parallel=True, **_NB)
def _row_update(L, x, k0, k1, width):
    """``x[c] -= L[r, c] x[r]`` for the rows ``r = k1 - 1, ..., k0`` (in this order) and all
    ``c < k0``, in parallel over pieces of ``width`` columns."""
    npieces = (k0 + width - 1) // width
    for p in prange(npieces):
        c0 = p * width
        c1 = min(k0, c0 + width)
        xs = x[c0:c1]
        m = c1 - c0
        for r in range(k1 - 1, k0 - 1, -1):
            xr = x[r]
            row = L[r, c0:c1]
            for t in range(m):
                xs[t] -= row[t] * xr


@njit(**_NB)
def _cho_solve_rows(L, b, block, chunk, width):
    n = b.shape[0]
    x = b.copy()
    # forward: L y = b, the rows of a block at a time (dot products with the solution above them)
    nchunk_max = (n + chunk - 1) // chunk
    partial = np.empty(block * nchunk_max + 1)
    for k0 in range(0, n, block):
        k1 = min(n, k0 + block)
        if k0 > 0:
            nchunks = (k0 + chunk - 1) // chunk
            _row_dots(L, x, k0, k1, chunk, partial)
            for r in range(k0, k1):
                s = 0.0
                base = (r - k0) * nchunks
                for q in range(nchunks):
                    s += partial[base + q]
                x[r] -= s
        for r in range(k0, k1):
            row = L[r, k0:r]
            xs = x[k0:r]
            s = 0.0
            for t in range(r - k0):
                s += row[t] * xs[t]
            x[r] = (x[r] - s) / L[r, r]
    # backward: L^T x = y, the rows of a block at a time from the last one (each solved value is
    # subtracted, times its row of L, from the values above it)
    nblocks = (n + block - 1) // block
    for kb in range(nblocks - 1, -1, -1):
        k0 = kb * block
        k1 = min(n, k0 + block)
        for r in range(k1 - 1, k0 - 1, -1):
            x[r] /= L[r, r]
            xr = x[r]
            row = L[r, k0:r]
            xs = x[k0:r]
            for t in range(r - k0):
                xs[t] -= row[t] * xr
        if k0 > 0:
            _row_update(L, x, k0, k1, width)
    return x


def cho_solve_rows(L, b, block=128, chunk=256, width=128):
    """
    Solve ``L L^T x = b`` on the threads Numba currently uses, with the lower Cholesky factor
    stored by rows: ``L`` C-contiguous, its lower triangle (with the diagonal) is the factor, the
    upper triangle is not read.

    The blocking (``block`` rows of the factor at a time, dot products in pieces of ``chunk``
    columns) fixes the order of all sums; the pieces of ``width`` columns of the backward
    substitution only split the work (every value receives the same subtractions in the same
    order). The result is the same for every number of threads.
    """
    L = np.asarray(L)
    if not L.flags.c_contiguous:
        raise ValueError('L must be C-contiguous (the factor stored by rows).')
    b = np.ascontiguousarray(b, dtype=np.float64)
    return _cho_solve_rows(L, b, int(block), int(chunk), int(width))
