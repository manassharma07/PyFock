"""
The Harris step of subsystem DFT on the GPU.

The counterpart of :mod:`pyfock.Harris_Helper` with the same method (see there): the matrix of the whole system is
built from what the converged subsystem calculation already knows, and the sum of the occupied eigenvalues comes from
relaxing the occupied space of the subsystems.

Memory. All matrices stay on the device, and the symmetric ones are stored in pairs: a square of ``n (n + 1)`` numbers
holds the lower triangle of one matrix and, in the other triangle, that of a second one (:func:`_triangles`). This square
is the only array of the size of the basis: first it holds the Kohn-Sham and the overlap matrix, the transformation to
the orbitals of the subsystems overwrites it block by block, and at the end its first part holds the two matrices of the
unoccupied orbitals and the rest a pair of Cholesky factors.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
    from cupy_backends.cuda.libs import cublas as _cublas
    from cupy_backends.cuda.libs import cusolver as _cusolver
except ImportError:
    cp = None

from . import Integrals
from .Embedding_Helper_cupy import release_reserved_memory
from .Harris_Helper import _energy_groups, _NotApplicable
from .Integrals.eval_xc_whole_cupy import add_whole_system_xc_cupy
from .Integrals.intersubsystem_matrix import FittedPotential
from .Integrals.intersubsystem_matrix_cupy import add_intersubsystem_matrices_cupy

__all__ = ['harris_energy_of_subsystems_cupy', 'occupied_eigenvalue_sum_cupy']


def _nb(array):
    return cuda.as_cuda_array(array, sync=False)


# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------
@cuda.jit(cache=True)
def _set_blocks_kernel(A, flat, b0, ptr):
    """Lower triangles of the diagonal blocks of ``A`` from the flat blocks (one block of threads per subsystem)."""
    I = cuda.blockIdx.x
    a = b0[I]
    n = b0[I + 1] - a
    for x in range(cuda.threadIdx.x, n * n, cuda.blockDim.x):
        i = x // n
        j = x - i * n
        if j <= i:
            A[a + i, a + j] = flat[ptr[I] + x]


@cuda.jit(cache=True)
def _trace_blocks_kernel(A, flat, b0, ptr, out):
    """``out[I] = tr(D_I A_II)`` from the lower triangle of ``A``."""
    I = cuda.blockIdx.x
    a = b0[I]
    n = b0[I + 1] - a
    s = 0.0
    for x in range(cuda.threadIdx.x, n * n, cuda.blockDim.x):
        i = x // n
        j = x - i * n
        if j <= i:
            v = flat[ptr[I] + x] * A[a + i, a + j]
            s += v if i == j else 2.0 * v
    if s != 0.0:
        cuda.atomic.add(out, I, s)


@cuda.jit(cache=True)
def _shifted_kernel(V, shift, Q, second):
    """``H - shift M`` in single precision, in tiles of 32 x 32: ``V`` holds the triangles of ``H`` and ``M``, the result
    is the first or the second triangle of ``Q`` (see :func:`_factorize`)."""
    n = V.shape[0]
    j0 = cuda.blockIdx.x * 32
    i0 = cuda.blockIdx.y * 32
    if i0 < j0:
        return
    i = i0 + cuda.threadIdx.y
    j = j0 + cuda.threadIdx.x
    if i < n and j <= i:
        k = V[i, j] - shift * V[j, i + 1]
        if second:
            Q[i, j] = k
        else:
            Q[j, i + 1] = k


# ---------------------------------------------------------------------------------------
# Two symmetric matrices in one square
# ---------------------------------------------------------------------------------------
TILE = 4096                           # rows of a block of the products with a symmetric matrix
BATCH_BYTES = 256 * 1024 ** 2         # occupied orbitals that are treated at once, as rows of double precision
RESERVE = 3 * 1024 ** 3               # device memory that is left free for everything else when factors are stored


def _free_memory():
    """Free device memory in bytes, after the unused blocks of CuPy's pool have been given back."""
    cp.get_default_memory_pool().free_all_blocks()
    return int(cp.cuda.Device().mem_info[0])


def _triangles(W):
    """
    The two symmetric matrices in the square ``W`` of shape ``(n, n + 1)``, as views of shape ``(n, n)`` of which only the
    lower triangle belongs to the matrix: element ``(i, j)`` of the first one is ``W[i, j]`` and that of the second one
    ``W[j, i + 1]``.
    """
    return W[:, :-1], W[:, 1:].T


def _symmetric_block(A, a, b):
    """The diagonal block ``a:b`` of the symmetric matrix with the lower triangle ``A``, as a full matrix."""
    B = cp.tril(A[a:b, a:b])
    return B + cp.tril(B, -1).T


def _full(A):
    """The symmetric matrix with the lower triangle ``A`` as a full matrix."""
    n = int(A.shape[0])
    B = cp.empty((n, n))
    for a in range(0, n, TILE):
        b = min(n, a + TILE)
        B[a:b, :a] = A[a:b, :a]
        B[:a, a:b] = A[a:b, :a].T
        B[a:b, a:b] = _symmetric_block(A, a, b)
    return B


def _add_to_triangles(W, a, b, first, second):
    """Add the symmetric matrices ``first`` and ``second`` to the diagonal blocks ``a:b`` of the matrices in ``W``."""
    D = cp.zeros((b - a, b - a + 1))
    D[:, :-1] = cp.tril(first)
    D[:, 1:] += cp.triu(second)
    W[a:b, a:b + 1] += D


def _layout(x):
    """(whether the rows of the matrix ``x`` are contiguous, else its columns are; distance between two of them)"""
    size = x.itemsize
    if x.strides[1] == size:
        return True, max(x.strides[0] // size, x.shape[1])
    if x.strides[0] == size:
        return False, max(x.strides[1] // size, x.shape[0])
    raise ValueError('The rows or the columns of the matrix have to be contiguous.')


def _add_product(C, A, B, factor=1.0):
    """``C += factor A B`` in place for views of matrices with contiguous rows or columns."""
    m, n = C.shape
    k = A.shape[1]
    if 0 in (m, n, k):
        return
    rows, ldc = _layout(C)
    if not rows:                                             # C^T += B^T A^T
        C, A, B, m, n = C.T, B.T, A.T, n, m
    # the arrays with contiguous rows are the transposed ones for the library
    ra, lda = _layout(A)
    rb, ldb = _layout(B)
    handle = cp.cuda.device.get_cublas_handle()
    _cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
    mode = _cublas.getPointerMode(handle)
    _cublas.setPointerMode(handle, _cublas.CUBLAS_POINTER_MODE_HOST)
    op = {True: _cublas.CUBLAS_OP_N, False: _cublas.CUBLAS_OP_T}
    alpha, beta = np.array(factor, dtype=C.dtype), np.array(1.0, dtype=C.dtype)
    gemm = _cublas.dgemm if C.dtype == np.float64 else _cublas.sgemm
    try:
        gemm(handle, op[rb], op[ra], n, m, k, alpha.ctypes.data, B.data.ptr, ldb, A.data.ptr, lda, beta.ctypes.data,
             C.data.ptr, ldc)
    finally:
        _cublas.setPointerMode(handle, mode)


def _symmetric_product(P, A):
    """``P A`` for the symmetric matrix with the lower triangle ``A``."""
    n = int(A.shape[0])
    out = cp.zeros((P.shape[0], n))
    tile = TILE if P.shape[0] > 32 else TILE // 8            # (the diagonal blocks are copied: small ones for few rows)
    for a in range(0, n, tile):
        b = min(n, a + tile)
        _add_product(out[:, :a], P[:, a:b], A[a:b, :a])
        _add_product(out[:, a:b], P[:, :a], A[a:b, :a].T)
        _add_product(out[:, a:b], P[:, a:b], _symmetric_block(A, a, b))
    return out


# ---------------------------------------------------------------------------------------
# Cholesky factors in single precision
# ---------------------------------------------------------------------------------------
def _factorize(Q, second):
    """
    Cholesky factorization of a symmetric matrix in the square ``Q`` (float32, shape ``(n, n + 1)``), in its own memory.
    ``Q`` has room for two: element ``(i, j)``, ``i >= j``, of the first one is ``Q[j, i + 1]``, that of the second one
    ``Q[i, j]``. Returns False when the matrix is not positive definite.
    """
    n = int(Q.shape[0])
    handle = cp.cuda.device.get_cusolver_handle()
    _cusolver.setStream(handle, cp.cuda.get_current_stream().ptr)
    ptr, uplo = (Q.data.ptr, 1) if second else (Q.data.ptr + Q.itemsize, 0)         # column-major: upper, lower
    lwork = _cusolver.spotrf_bufferSize(handle, uplo, n, ptr, n + 1)
    work = cp.empty(max(int(lwork), 1), dtype=cp.float32)
    status = cp.zeros((), dtype=cp.int32)
    _cusolver.spotrf(handle, uplo, n, ptr, n + 1, work.data.ptr, int(lwork), status.data.ptr)
    return int(status) == 0


def _solve(factor, R):
    """``K^-1 R^T`` for the rows of ``R`` (any precision), as rows, in single precision; ``factor``: the square with the
    factor of ``K`` and which of the two it is (:func:`_factorize`)."""
    Q, second = factor
    n = int(Q.shape[0])
    X = cp.array(R, dtype=cp.float32, order='C')                       # rows of X: columns in column-major order
    handle = cp.cuda.device.get_cusolver_handle()
    _cusolver.setStream(handle, cp.cuda.get_current_stream().ptr)
    ptr, uplo = (Q.data.ptr, 1) if second else (Q.data.ptr + Q.itemsize, 0)
    status = cp.zeros((), dtype=cp.int32)
    _cusolver.spotrs(handle, uplo, n, int(X.shape[0]), ptr, n + 1, X.data.ptr, n, status.data.ptr)
    return X


class _ShiftedFactors:
    """
    The Cholesky factors of ``H - shift M`` for several shifts. ``room`` is a flat float32 array that may hold the first
    pair of them. When the device has no memory for all pairs, the last place is shared by the factors that have none,
    which are then computed again whenever they are needed.
    """

    def __init__(self, V, shifts, room):
        self.V = V
        self.shifts = [float(x) for x in shifts]
        self.count = 0
        n = int(V.shape[0])
        size = n * (n + 1)
        self.squares = [room[:size].reshape(n, n + 1)] if room is not None and room.shape[0] >= size else []
        while 2 * len(self.squares) < len(self.shifts):
            if self.squares and _free_memory() < 4 * size + RESERVE:
                break
            self.squares.append(cp.empty((n, n + 1), dtype=cp.float32))
        self.places = min(2 * len(self.squares), len(self.shifts))
        self.held = [None] * self.places
        for g in range(self.places):
            self[g]

    def __getitem__(self, g):
        """The factor of shift ``g`` for :func:`_solve`."""
        place = min(g, self.places - 1)
        factor = (self.squares[place // 2], bool(place % 2))
        if self.held[place] != g:
            self.held[place] = None
            t = (int(self.V.shape[0]) + 31) // 32
            _shifted_kernel[(t, t), (32, 32), cuda.external_stream(cp.cuda.get_current_stream().ptr)](
                _nb(self.V), self.shifts[g], _nb(factor[0]), factor[1])
            self.count += 1
            if not _factorize(*factor):
                raise _NotApplicable('an unoccupied level lies below the occupied ones')
            self.held[place] = g
        return factor


# ---------------------------------------------------------------------------------------
# Sum of the occupied eigenvalues
# ---------------------------------------------------------------------------------------
def _to_orbitals(W, runs, no, nv, max_bytes=128 * 1024 ** 2):
    """
    ``C^T F C`` and ``C^T S C`` for the two symmetric matrices in the square ``W`` (:func:`_triangles`) and the
    block-diagonal orbital coefficients ``C`` of the subsystems. Returns ``(Foo, Fov), (Soo, Sov), V, rest``: the blocks
    of the occupied and of the occupied and unoccupied orbitals, the square ``V`` with the two matrices of the unoccupied
    ones, and the unused rest of the memory of ``W`` as a flat array. ``V`` is in the memory of ``W``, which is
    overwritten: the blocks of rows are transformed in ascending order, and the orbitals are not more than the functions.

    ``runs``: consecutive subsystems with blocks of the same shape, as
    ``(first function, stack of C^T, occupied orbitals per block, first occupied row, first virtual row)``, the virtual
    rows counted from ``no``.
    """
    n = int(W.shape[0])
    matrices = _triangles(W)
    oo = [cp.zeros((no, no)) for _ in matrices]
    ov = [cp.zeros((no, nv)) for _ in matrices]
    done = []                                                     # runs, or parts of one, up to the current block
    for a, Ct, o, ro, rv in runs:
        ng, k, nf = Ct.shape
        rv -= no
        step = max(1, int(max_bytes // (8 * max(k, nf) * n)))
        for s in range(0, ng, step):
            e = min(ng, s + step)
            r0, r1 = a + s * nf, a + e * nf
            o0, o1 = ro + s * o, ro + e * o
            v0, v1 = rv + s * (k - o), rv + e * (k - o)
            columns = done + [(a, Ct[:e], o, ro, rv)]
            lower = []
            for A, Aoo, Aov in zip(matrices, oo, ov):
                X = cp.array(A[r0:r1, :r1], order='C')
                X[:, r0:] = _symmetric_block(A, r0, r1)
                T = cp.matmul(Ct[s:e], X.reshape(e - s, nf, r1))                          # (block, orbital, function)
                del X
                Tv = T[:, o:].reshape(v1 - v0, r1)
                To = T[:, :o].reshape(o1 - o0, r1)
                del T
                Y = cp.empty((v1 - v0, v1))
                for a2, C2, p2, ro2, rv2 in columns:
                    m2, k2, n2 = C2.shape
                    for part, occupied in ((Tv, False), (To, True)):
                        w = int(part.shape[0])
                        if w == 0:
                            continue
                        Z = cp.ascontiguousarray(part[:, a2:a2 + m2 * n2].T).reshape(m2, n2, w)
                        Z = cp.matmul(C2, Z)                                              # (block, orbital, row)
                        Zo = Z[:, :p2].reshape(m2 * p2, w)
                        Zv = Z[:, p2:].reshape(m2 * (k2 - p2), w)
                        co = slice(ro2, ro2 + m2 * p2)
                        cv = slice(rv2, rv2 + m2 * (k2 - p2))
                        if occupied:
                            Aoo[co, o0:o1] = Zo
                            Aoo[o0:o1, co] = Zo.T
                            Aov[o0:o1, cv] = Zv.T
                        else:
                            Aov[co, v0:v1] = Zo
                            Y[:, cv] = Zv.T
                        del Z, Zo, Zv
                lower.append(Y)
                del Tv, To, Y
            # both matrices of this block of rows have been read: their memory can be overwritten
            for A, Y in zip(matrices, lower):
                A[v0:v1, :v0] = Y[:, :v0]
            W[v0:v1, v0:v1 + 1] = 0.0
            _add_to_triangles(W, v0, v1, lower[0][:, v0:], lower[1][:, v0:].T)
            del lower
        done.append((a, Ct, o, ro, rv))
    # ---- rows of nv + 1 numbers instead of n + 1
    flat = W.reshape(-1)
    for a in range(0, nv, 1024):
        b = min(nv, a + 1024)
        flat[a * (nv + 1):b * (nv + 1)] = W[a:b, :nv + 1].copy().reshape(-1)
    size = nv * (nv + 1)
    return (oo[0], ov[0]), (oo[1], ov[1]), flat[:size].reshape(nv, nv + 1), flat[size:]


def _coefficient_runs(b0, coefficients, nocc):
    """The orbitals of the subsystems as stacks of equal shape (see :func:`_to_orbitals`)."""
    nsub = len(coefficients)
    no = int(nocc.sum())
    shape = [(c.shape[0], c.shape[1], int(o)) for c, o in zip(coefficients, nocc)]
    o0 = np.concatenate(([0], np.cumsum(nocc)))
    v0 = no + np.concatenate(([0], np.cumsum([s[1] - s[2] for s in shape])))
    runs = []
    I = 0
    while I < nsub:
        J = I
        while J < nsub and shape[J] == shape[I]:
            J += 1
        Ct = cp.asarray(np.stack([np.asarray(c, dtype=np.float64).T for c in coefficients[I:J]]))
        runs.append((int(b0[I]), Ct, shape[I][2], int(o0[I]), int(v0[I])))
        I = J
    return runs


def _diagonalize(matrices, no, info, lindep=1e-7):
    """Lowest eigenvalues of ``matrices = [F, S]`` (full matrices, the list is emptied) with cuSOLVER in the space of the
    eigenvectors of ``S`` with eigenvalues above ``lindep``."""
    t0 = timer()
    S = matrices.pop()
    F = matrices.pop()
    w, v = cp.linalg.eigh(S)
    keep = w > lindep
    X = v[:, keep] / cp.sqrt(w[keep])
    del v, w, S
    if X.shape[1] < no:
        raise ValueError('The basis has fewer independent functions than occupied orbitals.')
    Fo = X.T @ (F @ X)
    del X, F
    eps = cp.asnumpy(cp.linalg.eigvalsh(Fo)[:no + 1])
    info['solver'] = 'cuSOLVER'
    info['t_diagonalize'] = timer() - t0
    return 2.0 * float(np.sum(eps[:no])), (float(eps[no] - eps[no - 1]) if eps.shape[0] > no else None)


def _general_eigh(A, B, vectors=True):
    """Eigenvalues (and vectors) of ``A x = B x e`` for a well conditioned ``B``."""
    from cupyx.scipy.linalg import solve_triangular
    L = cp.linalg.cholesky(B)
    Y = solve_triangular(L, A, lower=True)
    A = solve_triangular(L, Y.T, lower=True)
    A = 0.5 * (A + A.T)
    if not vectors:
        return cp.linalg.eigvalsh(A)
    e, U = cp.linalg.eigh(A)
    return e, solve_triangular(L, U, lower=True, trans='T')


def _lowest_unoccupied(V2, hov, e0, MZ, factor, tol=1e-7, most=80):
    """:func:`pyfock.Harris_Helper._lowest_unoccupied` on the device; ``V2``: the square with ``H`` and ``M``."""
    nv = int(V2.shape[0])
    H, M = _triangles(V2)

    def apply(y):
        a = MZ @ y
        b = hov @ y
        return (_symmetric_product(y[None], H)[0] - b @ MZ - a @ hov + (e0 * a) @ MZ,
                _symmetric_product(y[None], M)[0] + a @ MZ)

    d = cp.diagonal(H) / cp.diagonal(M)
    y = cp.zeros(nv)
    y[cp.argsort(d)[:max(1, min(nv, 16))]] = 1.0
    y = _solve(factor, _symmetric_product(y[None], M))[0].astype(cp.float64)
    most = min(int(most), nv)
    V = cp.empty((most, nv))
    HV = cp.empty((most, nv))
    MV = cp.empty((most, nv))
    G = np.zeros((most, most))
    e = None
    for k in range(most):
        for _ in range(2 if k else 0):
            y = y - (MV[:k] @ y) @ V[:k]
        hy, my = apply(y)
        norm = 1.0 / cp.sqrt(cp.maximum(y @ my, 1e-300))
        V[k] = y * norm
        HV[k] = hy * norm
        MV[k] = my * norm
        g = cp.asnumpy(0.5 * (V[:k + 1] @ HV[k] + HV[:k + 1] @ V[k]))
        G[k, :k + 1] = g
        G[:k + 1, k] = g
        w, c = np.linalg.eigh(G[:k + 1, :k + 1])
        e_old, e = e, float(w[0])
        x = cp.asarray(c[:, 0])
        r = x @ HV[:k + 1] - e * (x @ MV[:k + 1])
        y = _solve(factor, r[None, :])[0].astype(cp.float64)
        # the change of the eigenvalue by the next vector is about r . y
        if e_old is not None and abs(e - e_old) < tol and abs(float(r @ y)) < tol:
            break
    return e


def occupied_eigenvalue_sum_cupy(matrices, b0, coefficients, nocc, tol_per_orbital=1e-10, direct_below=1000,
                                 max_iterations=40, nfunctions=None, info=None):
    """
    :func:`pyfock.Harris_Helper.occupied_eigenvalue_sum` on the device: ``matrices = [W]`` is the square with the
    Kohn-Sham and the overlap matrix (:func:`_triangles`), a CuPy array of shape ``(n, n + 1)`` (the list is emptied and
    the matrices are destroyed), ``coefficients`` are host arrays.

    ``nfunctions``: dimension of the space of the basis when it is smaller than that of the matrices (Cartesian
    matrices and the orbitals of a calculation with spherical functions). The eigenvalues are then those in the space
    of all orbitals of the subsystems.
    """
    info = {} if info is None else info
    n = int(matrices[0].shape[0])
    nocc = np.asarray(nocc, dtype=np.int64)
    no = int(nocc.sum())
    if n < no:
        raise ValueError('The basis has fewer functions than occupied orbitals.')
    nmo = np.array([c.shape[1] for c in coefficients], dtype=np.int64)
    nfunctions = n if nfunctions is None else int(nfunctions)
    nmo_all = int(nmo.sum())
    direct = n < int(direct_below) or np.any(nmo < nocc) or nmo_all != nfunctions or nocc.shape[0] < 2
    if direct and nfunctions == n:
        F, S = (_full(A) for A in _triangles(matrices.pop()))
        full = [F, S]
        del F, S
        return _diagonalize(full, no, info)
    t0 = timer()
    # ---- to the orbitals of the subsystems
    runs = _coefficient_runs(np.asarray(b0, dtype=np.int64), coefficients, nocc)
    n = nmo_all
    nv = n - no
    (Hoo, hov), (Soo, sov), V, rest = _to_orbitals(matrices.pop(), runs, no, nv)
    H, M = _triangles(V)
    del runs
    if direct:
        return _diagonalize([_joined(Hoo, hov, H), _joined(Soo, sov, M)], no, info)
    # ---- orthonormal occupied orbitals that diagonalize F among themselves, virtual ones projected
    e0, U = _general_eigh(Hoo, Soo)
    U = cp.ascontiguousarray(U)
    hov = cp.ascontiguousarray(U.T @ hov)
    sov = cp.ascontiguousarray(U.T @ sov)
    del U, Hoo, Soo
    es = e0[:, None] * sov
    hov -= es
    es *= 0.5
    es += hov
    for a in range(0, nv, TILE):
        b = min(nv, a + TILE)
        _add_product(H[a:b, :a], es[:, a:b].T, sov[:, :a], -1.0)
        _add_product(H[a:b, :a], sov[:, a:b].T, es[:, :a], -1.0)
        _add_product(M[a:b, :a], sov[:, a:b].T, sov[:, :a], -1.0)
        h = es[:, a:b].T @ sov[:, a:b]
        _add_to_triangles(V, a, b, -(h + h.T), -(sov[:, a:b].T @ sov[:, a:b]))
        del h
    del es, sov
    e0 = cp.asnumpy(e0)
    info['t_transform'] = timer() - t0
    try:
        return _relax(V, hov, e0, no * float(tol_per_orbital), int(max_iterations), info,
                      room=rest.view(cp.float32) if rest.size else None)
    except _NotApplicable as reason:
        info['fallback'] = str(reason)
    try:
        return _diagonalize([_joined(cp.diag(cp.asarray(e0)), hov, H), _joined(cp.eye(no), cp.zeros_like(hov), M)],
                            no, info)
    except cp.cuda.memory.OutOfMemoryError as error:
        raise MemoryError('The iterative solver of the Harris step stopped (' + info['fallback'] + '), and the device '
                          'has no memory to diagonalize the matrix of the whole system instead. The solver needs a gap '
                          'between the occupied and the unoccupied levels, which can close in large clusters. '
                          'harris_step = False gives the subsystem calculation without the step.') from error


def _joined(oo, ov, vv):
    """The full matrix from its blocks; ``vv``: lower triangle of the last one."""
    no, nv = (int(x) for x in ov.shape)
    A = cp.empty((no + nv, no + nv))
    A[:no, :no] = oo
    A[:no, no:] = ov
    A[no:, :no] = ov.T
    A[no:, no:] = _full(vv)
    return A


def _row_dot(a, b):
    """The scalar products of the rows of ``a`` and ``b`` in double precision."""
    return cp.einsum('ij,ij->i', a.astype(cp.float64, copy=False), b.astype(cp.float64, copy=False))


def _relax(V, hov, e0, tol, max_iterations, info, room=None):
    """
    The minimization of :func:`pyfock.Harris_Helper.occupied_eigenvalue_sum` (see ``_relax`` there). ``V``: the square
    with the matrices ``H`` and ``M`` of the unoccupied orbitals; ``room``: see :class:`_ShiftedFactors`.

    The coefficients ``Z``, ``Z H`` and ``Z M`` are kept in double precision. The search directions and the last
    residuals only decide how the minimum is reached and are stored in single precision; all other arrays of this size
    exist for a batch of orbitals at a time.
    """
    from cupyx.scipy.linalg import solve_triangular
    no, nv = (int(x) for x in hov.shape)
    H, M = _triangles(V)
    groups = _energy_groups(e0)
    shifts = [0.5 * (e0[a] + e0[b - 1]) for a, b in groups]
    batch = max(1, int(BATCH_BYTES // (8 * max(nv, 1))))
    parts = [(g, s, min(b, s + batch)) for g, (a, b) in enumerate(groups) for s in range(a, b, batch)]
    e0 = cp.asarray(e0)
    d = cp.arange(no)
    Z = cp.zeros((no, nv))
    HZ = cp.zeros((no, nv))
    MZ = cp.zeros((no, nv))
    P = cp.zeros((no, nv), dtype=cp.float32)
    R = cp.zeros((no, nv), dtype=cp.float32)
    t0 = timer()
    factors = _ShiftedFactors(V, shifts, room)               # (after the other arrays: it looks at the free memory)
    info['t_factor'] = timer() - t0
    t0 = timer()
    rd_old = None
    products = 0
    for it in range(int(max_iterations) + 1):
        A = Z @ hov.T
        A = A + A.T + Z @ HZ.T
        A[d, d] += e0
        B = Z @ MZ.T
        B[d, d] += 1.0
        A = 0.5 * (A + A.T)
        B = 0.5 * (B + B.T)
        L = cp.linalg.cholesky(B)
        E = cp.ascontiguousarray(solve_triangular(L, solve_triangular(L, A, lower=True), lower=True, trans='T'))
        band = 2.0 * float(cp.trace(E))
        # ---- residuals, their preconditioned form and the new directions
        rd = cp.empty(no)
        for g, a, b in parts:
            r = hov[a:b] + HZ[a:b]
            _add_product(r, E[:, a:b].T, MZ, -1.0)
            D = _solve(factors[g], r)
            cp.negative(D, out=D)
            rd[a:b] = _row_dot(r, D)
            if rd_old is None:
                P[a:b] = D
            else:
                old = rd_old[a:b]
                beta = cp.maximum(0.0, (rd[a:b] - _row_dot(R[a:b], D)) / cp.where(old == 0.0, 1.0, old))
                P[a:b] *= beta[:, None].astype(cp.float32)
                P[a:b] += D
            R[a:b] = r
        del r, D
        rd_h = cp.asnumpy(rd)
        missing = 2.0 * float(rd_h.sum())
        info.setdefault('history', []).append((band, missing))
        if abs(missing) < tol:
            break
        if it == int(max_iterations) or not np.isfinite(band):
            raise _NotApplicable('the iterations did not converge')
        # ---- orbitals that contribute less than their share of the tolerance keep their coefficients
        moving = np.abs(rd_h) > 0.05 * tol / no
        e = cp.diagonal(E)
        for g, a, b in parts:
            rows = np.flatnonzero(moving[a:b])
            if rows.size == 0:
                continue
            sel = slice(a, b) if rows.size == b - a else cp.asarray(a + rows)
            Pa = P[sel].astype(cp.float64)
            HP = _symmetric_product(Pa, H)
            MP = _symmetric_product(Pa, M)
            products += int(rows.size)
            curv = _row_dot(Pa, HP) - e[sel] * _row_dot(Pa, MP)
            if bool(cp.any(curv <= 0.0)):
                raise _NotApplicable('an unoccupied level lies below the occupied ones')
            step = (-_row_dot(R[sel], Pa) / curv)[:, None]
            HP *= step
            HZ[sel] += HP
            MP *= step
            MZ[sel] += MP
            Pa *= step
            Z[sel] += Pa
            del Pa, HP, MP
        rd_old = rd
    info['t_iterations'] = timer() - t0
    t0 = timer()
    del P, R, Z, HZ
    homo = float(_general_eigh(A, B, vectors=False)[-1])
    lumo = _lowest_unoccupied(V, hov, e0, MZ, factors[len(groups) - 1]) if nv > 0 else None
    info['t_gap'] = timer() - t0
    if lumo is not None and lumo <= homo:
        raise _NotApplicable('an unoccupied level lies below the occupied ones')
    info.update(solver='occupied space', iterations=it, matrix_products=products / no, groups=len(groups),
                factorizations=factors.count)
    return band + missing, (None if lumo is None else lumo - homo)


# ---------------------------------------------------------------------------------------
# The Harris energy
# ---------------------------------------------------------------------------------------
def _spherical_functions(basis):
    """Number of spherical functions of the shells of ``basis``."""
    return int(sum(2 * (int(sh) - 1) + 1 for sh in basis.shells))


def harris_energy_of_subsystems_cupy(mol, basis, b0, shell_groups, funcs, sgrid, D_flat, S_flat, H_flat, J_flat, coeff,
                                     fit_mol, auxbasis, E_fixed, coefficients, nocc, sao=False, exchange=None,
                                     ncores=1, verbose=False):
    """
    :func:`pyfock.Harris_Helper.harris_energy_of_subsystems` on the GPU. ``D_flat``, ``H_flat``, ``J_flat`` are flat
    CuPy arrays of the blocks, ``sgrid`` is a :class:`pyfock.Integrals.eval_xc_emb_cupy.SubsystemGridGPU`, and the
    host arrays ``coefficients`` are the orbitals of the subsystems in the Cartesian functions of ``basis``, also with
    ``sao``. ``exchange`` returns a host matrix.
    """
    tm = {}
    info = {}
    stream = cp.cuda.get_current_stream()
    nb_stream = cuda.external_stream(stream.ptr)
    n = int(basis.bfs_nao)
    b0 = np.asarray(b0, dtype=np.int64)
    nsub = b0.shape[0] - 1
    ptr = np.zeros(nsub + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.diff(b0) ** 2)
    b0_d, ptr_d = cp.asarray(b0), cp.asarray(ptr)
    # ---- overlap and all terms but exchange-correlation
    t0 = timer()
    release_reserved_memory()
    W = cp.zeros((n, n + 1))
    F, S = _triangles(W)
    potential = FittedPotential(auxbasis, cp.asnumpy(coeff), fit_mol.coordsBohrs, fit_mol.Zcharges, sao=sao)
    add_intersubsystem_matrices_cupy(basis, shell_groups, potential, S, F, ncores=ncores, info=info)
    if getattr(basis, 'has_ecp', False):
        F += cp.asarray(np.tril(Integrals.ecp_mat_symm(basis)))     # (the blocks of the subsystems are set below)
    S_flat = cp.ascontiguousarray(cp.asarray(S_flat, dtype=cp.float64))
    HJ = cp.asarray(H_flat) + cp.asarray(J_flat)
    _set_blocks_kernel[nsub, 128, nb_stream](_nb(S), _nb(S_flat), _nb(b0_d), _nb(ptr_d))
    _set_blocks_kernel[nsub, 128, nb_stream](_nb(F), _nb(HJ), _nb(b0_d), _nb(ptr_d))
    del HJ, S_flat
    stream.synchronize()
    tm['integrals'] = timer() - t0
    # ---- exchange-correlation
    t0 = timer()
    _, Exc = add_whole_system_xc_cupy(sgrid, D_flat, funcs, F)
    sgrid.free()
    stream.synchronize()
    tm['xc'] = timer() - t0
    if exchange is not None:
        t0 = timer()
        K = cp.asarray(exchange())
        tr = cp.zeros(nsub)
        _trace_blocks_kernel[nsub, 128, nb_stream](_nb(K), _nb(D_flat), _nb(b0_d), _nb(ptr_d), _nb(tr))
        Exc += -0.25 * funcs.exx * float(tr.sum())
        K = cp.tril(K)
        K *= 0.5 * funcs.exx
        F -= K
        del K
        tm['exchange'] = timer() - t0
    # ---- occupied eigenvalues
    t0 = timer()
    tr = cp.zeros(nsub)
    _trace_blocks_kernel[nsub, 128, nb_stream](_nb(F), _nb(D_flat), _nb(b0_d), _nb(ptr_d), _nb(tr))
    trace = float(tr.sum())
    matrices = [W]
    del F, S, W
    release_reserved_memory()
    band, gap = occupied_eigenvalue_sum_cupy(matrices, b0, coefficients, nocc, info=info,
                                             nfunctions=_spherical_functions(basis) if sao else n)
    stream.synchronize()
    tm['eigenvalues'] = timer() - t0
    functional = float(E_fixed) + Exc
    if verbose:
        print('Harris energy (GPU): Kohn-Sham matrix of the whole system (' + str(n) + ' basis functions) in '
              + format(sum(tm.values()), '.2f') + ' s (integrals between the subsystems '
              + format(tm['integrals'], '.2f') + ', exchange-correlation ' + format(tm['xc'], '.2f')
              + (', exact exchange ' + format(tm['exchange'], '.2f') if 'exchange' in tm else '')
              + ', eigenvalues ' + format(tm['eigenvalues'], '.2f') + ').', flush=True)
    return {'harris': functional + band - trace, 'functional': functional, 'band': band, 'gap': gap, 'timings': tm,
            'info': info}
