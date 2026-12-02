"""
GPU counterparts of the blockwise transformations of :class:`pyfock.Basis.Basis` between the Cartesian and
the spherical functions, on CuPy arrays and without the dense block-diagonal matrices ``C = cart2sph_basis()``
and ``C^+ = sph2cart_basis()``.

Notation (as in :mod:`pyfock.Basis`, see the overview above ``Basis.cart2sph_basis``): ``T_l =
Basis.cart2sph(l)`` holds the spherical functions of a shell in its Cartesian ones; ``C`` (nsph x ncart) and
``C^+`` (ncart x nsph) are block diagonal with ``T_l`` and ``pinv(T_l)``; ``C C^+ = 1`` but ``P = C^+ C`` is a
projector (identity for s and p shells; for d it removes xx + yy + zz), and ``pinv(T_l) != T_l^T`` from d on.

- :func:`cart2sph_operator_cupy`: ``C A C^T`` (nsph x nsph), integrals and operator matrices from the Cartesian
  to the spherical functions (CPU: ``Basis.cart2sph_operator_blockwise``).
- :func:`sph2cart_dmat_cupy`: ``C^T D C`` (ncart x ncart), density matrices and other coefficients from the
  spherical to the Cartesian functions; not the inverse of the above (CPU: ``Basis.sph2cart_dmat_blockwise``).
- :func:`spherical_projection_inplace_cupy`: ``P A P^T`` in place, a matrix of integrals reduced to its
  spherical part and kept in the Cartesian functions, ``C^+ (C A C^T) C^+^T`` (CPU:
  ``Basis.spherical_projection_inplace``).
- :func:`spherical_projection_diagonal_cupy`: ``diag(P A P^T)``, the Schwarz bounds of the spherical auxiliary
  functions (CPU: ``Basis.spherical_projection_diagonal``).

The rows, then the columns, of all shells of one angular momentum are gathered in chunks of at most
``max_chunk_bytes``, multiplied by the matrix of that angular momentum (batched GEMMs) and scattered to their
places: ``n * sum n_shell^2`` operations per side instead of the ``n^3`` of products with the dense matrices, and
at most twice ``max_chunk_bytes`` of device memory besides the input and the output. Unlike the CPU routines
the inputs need not be symmetric.
"""
import numpy as np

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

__all__ = ['spherical_projection_inplace_cupy', 'spherical_projection_diagonal_cupy', 'cart2sph_operator_cupy',
           'sph2cart_dmat_cupy', 'spherical_complement_add_inplace_cupy']

MAX_CHUNK_BYTES = 256 * 2**20


def _shell_chunks(first, m, ncol, max_chunk_bytes):
    """Device indices of the functions of chunks of the shells that start at ``first`` (``m`` functions each),
    as many shells per chunk as fit ``max_chunk_bytes`` with ``ncol`` columns."""
    per = max(1, int(max_chunk_bytes) // (8 * m * max(int(ncol), 1)))
    for s in range(0, first.size, per):
        yield cp.asarray((first[s:s + per, None] + np.arange(m)).ravel())


def _is_identity(M):
    return M.shape[0] == M.shape[1] and np.array_equal(M, np.eye(M.shape[0]))


def _rows(src, dst, M, src_first, dst_first, max_chunk_bytes):
    """``dst[rows of shell] = M @ src[rows of shell]`` for the shells that start at ``src_first`` in ``src`` and
    at ``dst_first`` in ``dst`` (``dst`` may be ``src`` when the rows coincide)."""
    m_out, m_in = M.shape
    ncol = src.shape[1]
    Md = None if _is_identity(M) else cp.asarray(M)
    m = max(m_in, m_out)
    for i, o in zip(_shell_chunks(src_first, m_in, ncol * m / m_in, max_chunk_bytes),
                    _shell_chunks(dst_first, m_out, ncol * m / m_out, max_chunk_bytes)):
        if Md is None:
            dst[o] = src[i]
        else:
            k = i.size // m_in
            dst[o] = cp.matmul(Md, src[i].reshape(k, m_in, ncol)).reshape(k * m_out, ncol)


def _cols(src, dst, M, src_first, dst_first, max_chunk_bytes):
    """``dst[:, columns of shell] = src[:, columns of shell] @ M^T`` (see :func:`_rows`)."""
    m_out, m_in = M.shape
    nrow = src.shape[0]
    Md = None if _is_identity(M) else cp.asarray(M)
    m = max(m_in, m_out)
    for i, o in zip(_shell_chunks(src_first, m_in, nrow * m / m_in, max_chunk_bytes),
                    _shell_chunks(dst_first, m_out, nrow * m / m_out, max_chunk_bytes)):
        if Md is None:
            dst[:, o] = src[:, i]
        else:
            k = i.size // m_in
            dst[:, o] = (src[:, i].reshape(nrow * k, m_in) @ Md.T).reshape(nrow, k * m_out)


def _projector_groups(basis):
    """``[(P_l, first Cartesian function of each shell)]`` for the d and higher shells of ``basis``."""
    offsets, sizes, index, projectors = basis.spherical_projector_tables()
    groups = []
    for p in range(projectors.shape[0]):
        sel = index == p
        if sel.any():
            n = int(sizes[sel][0])
            groups.append((projectors[p, :n, :n], offsets[sel]))
    return groups


def spherical_projection_inplace_cupy(A, basis, rows=True, columns=True, max_chunk_bytes=MAX_CHUNK_BYTES):
    """
    ``A <- P A P^T`` in place for a device matrix over the Cartesian functions of ``basis``: the matrix of
    integrals reduced to its spherical part and kept in the Cartesian functions, ``P A P^T = C^+ (C A C^T)
    C^+^T`` (``P = C^+ C``, per shell ``pinv(T_l) T_l``; only the d and higher shells are touched). The GPU
    counterpart of :meth:`pyfock.Basis.Basis.spherical_projection_inplace`; ``rows=False`` or ``columns=False``
    projects one side only. Not :func:`cart2sph_operator_cupy`, which returns the spherical matrix ``C A C^T``
    itself. Returns ``A``.
    """
    groups = _projector_groups(basis)
    if rows:
        for P, first in groups:
            _rows(A, A, P, first, first, max_chunk_bytes)
    if columns:
        for P, first in groups:
            _cols(A, A, P, first, first, max_chunk_bytes)
    return A


def spherical_complement_add_inplace_cupy(A, basis):
    """``A <- A + (1 - P)`` in place on the device (:meth:`pyfock.Basis.Basis.spherical_complement_add_inplace`):
    the null space of a projected matrix ``P V P^T`` filled with the identity, which makes the projected
    Coulomb metric of spherical auxiliary functions positive definite without changing the fit."""
    for P, first in _projector_groups(basis):
        n = int(P.shape[0])
        Q = cp.eye(n) - cp.asarray(P)
        idx = cp.asarray(first)[:, None] + cp.arange(n)[None, :]
        A[idx[:, :, None], idx[:, None, :]] += Q[None, :, :]
    return A


def spherical_projection_diagonal_cupy(A, basis):
    """``diag(P A P^T)`` (a new device vector; see :func:`spherical_projection_inplace_cupy`) from the diagonal
    shell blocks of ``A``, which is not changed: the GPU counterpart of
    :meth:`pyfock.Basis.Basis.spherical_projection_diagonal`."""
    d = cp.diagonal(A).astype(cp.float64, copy=True)
    for P, first in _projector_groups(basis):
        n = P.shape[0]
        Pd = cp.asarray(P)
        idx = cp.asarray(first[:, None] + np.arange(n))                # (shells, n)
        blocks = A[idx[:, :, None], idx[:, None, :]]                    # diagonal shell blocks
        d[idx] = (cp.matmul(Pd, blocks) * Pd).sum(axis=2)
    return d


def _transform_groups(basis):
    """``[(T_l, first Cartesian function, first spherical function of each shell)]`` per angular momentum."""
    _, _, _, _, cart_offsets, sph_offsets = basis._blockwise_transform_tables()
    ls = np.asarray(basis.shells, dtype=np.int64).reshape(-1) - 1
    from .Basis import Basis
    return [(Basis.cart2sph(int(l)), cart_offsets[ls == l], sph_offsets[ls == l]) for l in np.unique(ls)]


def _nsph(basis):
    return int(basis._blockwise_transform_tables()[2].sum())


def cart2sph_operator_cupy(A, basis, max_chunk_bytes=MAX_CHUNK_BYTES):
    """
    ``C A C^T``: a device matrix of integrals over the Cartesian functions of ``basis`` (an operator such as the
    Coulomb metric) transformed to the spherical functions, ``nsph x nsph`` (``A`` is not changed and need not
    be symmetric). The GPU counterpart of :meth:`pyfock.Basis.Basis.cart2sph_operator_blockwise`.

    Not to be confused with :func:`sph2cart_dmat_cupy` (``C^T D C``, density matrices in the opposite direction;
    not the inverse of this one) and :func:`spherical_projection_inplace_cupy` (``P A P^T``, the result of this
    one written back in the Cartesian functions). Device memory besides ``A`` and the result: one
    ``nsph x ncart`` intermediate and the chunks.
    """
    groups = _transform_groups(basis)
    nsph = _nsph(basis)
    B = cp.empty((nsph, A.shape[1]))
    for T, cart_first, sph_first in groups:
        _rows(A, B, T, cart_first, sph_first, max_chunk_bytes)
    out = cp.empty((nsph, nsph))
    for T, cart_first, sph_first in groups:
        _cols(B, out, T, cart_first, sph_first, max_chunk_bytes)
    return out


def sph2cart_dmat_cupy(D, basis, max_chunk_bytes=MAX_CHUNK_BYTES):
    """
    ``C^T D C``: a device density matrix (or other matrix of coefficients, e.g. the RI-exchange metric weights
    of the gradient) over the spherical functions of ``basis`` expressed in the Cartesian functions,
    ``ncart x ncart``, so that ``tr((C^T D C) A) = tr(D (C A C^T))`` (``D`` is not changed and need not be
    symmetric). The GPU counterpart of :meth:`pyfock.Basis.Basis.sph2cart_dmat_blockwise`.

    Not the inverse of :func:`cart2sph_operator_cupy`: ``C^T C`` is not the identity, so an operator does not go
    back to the Cartesian functions this way (that is ``C^+ A_sph C^+^T``; for ``A_sph = C A C^T`` see
    :func:`spherical_projection_inplace_cupy`).
    """
    groups = _transform_groups(basis)
    ncart = int(basis.bfs_nao)
    B = cp.empty((ncart, D.shape[1]))
    for T, cart_first, sph_first in groups:
        _rows(D, B, T.T, sph_first, cart_first, max_chunk_bytes)
    out = cp.empty((ncart, ncart))
    for T, cart_first, sph_first in groups:
        _cols(B, out, T.T, sph_first, cart_first, max_chunk_bytes)
    return out
