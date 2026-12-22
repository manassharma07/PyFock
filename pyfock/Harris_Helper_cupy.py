"""
The Harris step of subsystem DFT on the GPU.

The counterpart of :mod:`pyfock.Harris_Helper` with the same method (see there): the matrix of the whole system is
built from what the converged subsystem calculation already knows, and the sum of the occupied eigenvalues comes from
relaxing the occupied space of the subsystems. All matrices stay on the device; at most three of the size of the
basis are needed at a time.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
    from cupy import cublas
    from cupy_backends.cuda.libs import cusolver as _cusolver
except ImportError:
    cp = None

from . import Integrals
from .Harris_Helper import _energy_groups, _NotApplicable
from .Integrals.eval_xc_whole_cupy import add_whole_system_xc_cupy
from .Integrals.intersubsystem_matrix import FittedPotential
from .Integrals.intersubsystem_matrix_cupy import add_intersubsystem_matrices_cupy

__all__ = ['harris_energy_of_subsystems_cupy', 'occupied_eigenvalue_sum_cupy']


def _nb(array):
    return cuda.as_cuda_array(array, sync=False)


def _release_reserved_memory():
    """
    Give the device memory back that no array uses: the stacks of the kernels and the unused blocks of CuPy's pool.

    The driver reserves the stack of the most demanding kernel for every thread the device can hold and keeps it: 4 GB
    on an A100 after the nuclear attraction integrals, 11 GB after a grid with ``partition_radius``. Setting the limit
    of the stack to CUDA's initial value frees that memory; a kernel that needs more gets it when it is launched. The
    unused blocks of the pool are freed too, because that launch fails when the pool holds all the remaining memory.
    """
    runtime = cp.cuda.runtime
    runtime.deviceSynchronize()
    if runtime.deviceGetLimit(runtime.cudaLimitStackSize) > 1024:
        runtime.deviceSetLimit(runtime.cudaLimitStackSize, 1024)
    cp.get_default_memory_pool().free_all_blocks()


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
def _mirror_lower_kernel(A):
    """Copy the lower triangle to the upper one, in tiles of 32 x 32."""
    n = A.shape[0]
    j0 = cuda.blockIdx.x * 32
    i0 = cuda.blockIdx.y * 32
    if i0 < j0:
        return
    i = i0 + cuda.threadIdx.y
    j = j0 + cuda.threadIdx.x
    if i < n and j < i:
        A[j, i] = A[i, j]


def _mirror_lower(A, stream):
    t = (int(A.shape[0]) + 31) // 32
    if t:
        _mirror_lower_kernel[(t, t), (32, 32), stream](_nb(A))


# ---------------------------------------------------------------------------------------
# Cholesky factors in single precision
# ---------------------------------------------------------------------------------------
def _factorize(K):
    """Cholesky factorization of the symmetric matrix ``K`` (float32, C-contiguous) in its own memory. Returns False
    when it is not positive definite. The factor is the lower triangle of the column-major view of ``K``."""
    n = int(K.shape[0])
    handle = cp.cuda.device.get_cusolver_handle()
    _cusolver.setStream(handle, cp.cuda.get_current_stream().ptr)
    uplo = 0                                   # lower, column-major
    lwork = _cusolver.spotrf_bufferSize(handle, uplo, n, K.data.ptr, n)
    work = cp.empty(max(int(lwork), 1), dtype=cp.float32)
    status = cp.zeros((), dtype=cp.int32)
    _cusolver.spotrf(handle, uplo, n, K.data.ptr, n, work.data.ptr, int(lwork), status.data.ptr)
    return int(status) == 0


def _solve(K, R):
    """``K^-1 R^T`` for the rows of ``R`` (any precision), as rows, in single precision; ``K`` from :func:`_factorize`."""
    n = int(K.shape[0])
    X = cp.ascontiguousarray(R).astype(cp.float32, copy=True)          # rows of X: columns in column-major order
    handle = cp.cuda.device.get_cusolver_handle()
    _cusolver.setStream(handle, cp.cuda.get_current_stream().ptr)
    status = cp.zeros((), dtype=cp.int32)
    _cusolver.spotrs(handle, 0, n, int(X.shape[0]), K.data.ptr, n, X.data.ptr, n, status.data.ptr)
    return X


# ---------------------------------------------------------------------------------------
# Sum of the occupied eigenvalues
# ---------------------------------------------------------------------------------------
def _to_orbitals(matrices, runs, nmo_total, max_bytes=512 * 1024 ** 2):
    """
    ``C^T A C`` for the block-diagonal orbital coefficients ``C`` of the subsystems, the occupied orbitals of all
    subsystems first. ``A`` is the last matrix of the list ``matrices``, symmetric, and removed from the list, so that
    its memory is free for the second half. ``runs``: consecutive subsystems with blocks of the same shape, as
    ``(first function, stack of C^T, occupied orbitals per block, first occupied row, first virtual row)``.
    """
    pool = cp.get_default_memory_pool()
    A = matrices.pop()

    def rows(X, transposed):
        """``C^T X`` (or ``C^T X^T``), sorted."""
        m = X.shape[0] if transposed else X.shape[1]
        Y = cp.empty((nmo_total, m))
        for a, Ct, o, ro, rv in runs:
            ng, k, n = Ct.shape
            step = max(1, int(max_bytes // (8 * max(k, n) * m)))
            for s in range(0, ng, step):
                e = min(ng, s + step)
                part = X[:, a + s * n:a + e * n].T if transposed else X[a + s * n:a + e * n]
                T = cp.matmul(Ct[s:e], cp.ascontiguousarray(part).reshape(e - s, n, m))
                Y[ro + s * o:ro + e * o] = T[:, :o].reshape(-1, m)
                Y[rv + s * (k - o):rv + e * (k - o)] = T[:, o:].reshape(-1, m)
        return Y
    # the pool cuts small arrays out of the blocks of freed matrices, which then cannot be given back: free them first
    Y = rows(A, False)
    del A
    pool.free_all_blocks()
    B = rows(Y, True)
    del Y
    pool.free_all_blocks()
    return B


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


def _diagonalize(F, S, no, info, lindep=1e-7):
    """Lowest eigenvalues with cuSOLVER in the space of the eigenvectors of ``S`` with eigenvalues above
    ``lindep``."""
    t0 = timer()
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


def _lowest_unoccupied(H, M, hov, e0, MZ, factor, tol=1e-7, most=80):
    """:func:`pyfock.Harris_Helper._lowest_unoccupied` on the device."""
    nv = int(H.shape[0])

    def apply(y):
        a = MZ @ y
        b = hov @ y
        return H @ y - b @ MZ - a @ hov + (e0 * a) @ MZ, M @ y + a @ MZ

    d = cp.diagonal(H) / cp.diagonal(M)
    y = cp.zeros(nv)
    y[cp.argsort(d)[:max(1, min(nv, 16))]] = 1.0
    y = _solve(factor, (M @ y)[None, :])[0].astype(cp.float64)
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
    :func:`pyfock.Harris_Helper.occupied_eigenvalue_sum` on the device: ``matrices = [F, S]`` are CuPy arrays (the
    lower triangles are used, the list is emptied and the matrices are destroyed), ``coefficients`` host arrays.

    ``nfunctions``: dimension of the space of the basis when it is smaller than that of the matrices (Cartesian
    matrices and the orbitals of a calculation with spherical functions). The eigenvalues are then those in the space
    of all orbitals of the subsystems.
    """
    info = {} if info is None else info
    stream = cp.cuda.get_current_stream()
    nb_stream = cuda.external_stream(stream.ptr)
    n = int(matrices[0].shape[0])
    nocc = np.asarray(nocc, dtype=np.int64)
    no = int(nocc.sum())
    if n < no:
        raise ValueError('The basis has fewer functions than occupied orbitals.')
    for A in matrices:
        _mirror_lower(A, nb_stream)
    nmo = np.array([c.shape[1] for c in coefficients], dtype=np.int64)
    del A
    nfunctions = n if nfunctions is None else int(nfunctions)
    nmo_all = int(nmo.sum())
    direct = n < int(direct_below) or np.any(nmo < nocc) or nmo_all != nfunctions or nocc.shape[0] < 2
    if direct and nfunctions == n:
        S = matrices.pop()
        return _diagonalize(matrices.pop(), S, no, info)
    t0 = timer()
    # ---- to the orbitals of the subsystems
    runs = _coefficient_runs(np.asarray(b0, dtype=np.int64), coefficients, nocc)
    if direct:
        S = _to_orbitals(matrices, runs, nmo_all)
        return _diagonalize(_to_orbitals(matrices, runs, nmo_all), S, no, info)
    n = nmo_all

    def split():
        B = _to_orbitals(matrices, runs, n)
        return B[:no, :no].copy(), B[:no, no:].copy(), B[no:, no:].copy()

    pool = cp.get_default_memory_pool()
    Soo, sov, M = split()
    pool.free_all_blocks()
    Hoo, hov, H = split()
    pool.free_all_blocks()
    del runs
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
    cublas.gemm('T', 'N', es, sov, out=H, alpha=-1.0, beta=1.0)
    cublas.gemm('T', 'N', sov, es, out=H, alpha=-1.0, beta=1.0)
    cublas.gemm('T', 'N', sov, sov, out=M, alpha=-1.0, beta=1.0)
    del es, sov
    pool.free_all_blocks()
    e0 = cp.asnumpy(e0)
    info['t_transform'] = timer() - t0
    try:
        return _relax(H, M, hov, e0, no * float(tol_per_orbital), int(max_iterations), info)
    except _NotApplicable as reason:
        info['fallback'] = str(reason)
    A = cp.zeros((n, n))
    B = cp.zeros((n, n))
    d = cp.arange(no)
    A[d, d] = cp.asarray(e0)
    B[d, d] = 1.0
    A[no:, :no] = hov.T
    A[:no, no:] = hov
    A[no:, no:] = H
    del H
    B[no:, no:] = M
    del M
    return _diagonalize(A, B, no, info)


def _relax(H, M, hov, e0, tol, max_iterations, info):
    """The minimization of :func:`pyfock.Harris_Helper.occupied_eigenvalue_sum` (see ``_relax`` there)."""
    from cupyx.scipy.linalg import solve_triangular
    no, nv = (int(x) for x in hov.shape)
    t0 = timer()
    shifted = cp.ElementwiseKernel('float64 h, float64 m, float64 s', 'float32 k', 'k = (float)(h - s * m)',
                                   'pyfock_shifted')
    groups = _energy_groups(e0)
    factors = []
    for a, b in groups:
        K = cp.empty((nv, nv), dtype=cp.float32)
        shifted(H, M, 0.5 * (e0[a] + e0[b - 1]), K)
        if not _factorize(K):
            raise _NotApplicable('an unoccupied level lies below the occupied ones')
        factors.append(K)
    info['t_factor'] = timer() - t0
    t0 = timer()

    def precondition(R):
        D = cp.empty_like(R)
        for (a, b), K in zip(groups, factors):
            D[a:b] = -_solve(K, R[a:b])
        return D

    e0 = cp.asarray(e0)
    d = cp.arange(no)
    Z = cp.zeros((no, nv))
    HZ = cp.zeros((no, nv))
    MZ = cp.zeros((no, nv))
    P = None
    R_old = rd_old = None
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
        E = solve_triangular(L, solve_triangular(L, A, lower=True), lower=True, trans='T')
        band = 2.0 * float(cp.trace(E))
        R = hov + HZ
        R -= E.T @ MZ
        D = precondition(R)
        rd = cp.einsum('ij,ij->i', R, D)
        rd_h = cp.asnumpy(rd)
        missing = 2.0 * float(rd_h.sum())
        info.setdefault('history', []).append((band, missing))
        if abs(missing) < tol:
            break
        if it == int(max_iterations) or not np.isfinite(band):
            raise _NotApplicable('the iterations did not converge')
        if P is None:
            P = D.copy()
        else:
            change = rd - cp.einsum('ij,ij->i', R_old, D)
            beta = cp.maximum(0.0, change / cp.where(rd_old == 0.0, 1.0, rd_old))
            P *= beta[:, None]
            P += D
        # orbitals that contribute less than their share of the tolerance keep their coefficients
        rows = np.flatnonzero(np.abs(rd_h) > 0.05 * tol / no)
        sel = slice(None) if rows.size == no else cp.asarray(rows)
        Pa = P[sel]
        HP = Pa @ H
        MP = Pa @ M
        products += int(rows.size)
        curv = cp.einsum('ij,ij->i', Pa, HP) - cp.diagonal(E)[sel] * cp.einsum('ij,ij->i', Pa, MP)
        if bool(cp.any(curv <= 0.0)):
            raise _NotApplicable('an unoccupied level lies below the occupied ones')
        step = (-cp.einsum('ij,ij->i', R[sel], Pa) / curv)[:, None]
        Z[sel] += step * Pa
        HP *= step
        HZ[sel] += HP
        MP *= step
        MZ[sel] += MP
        del Pa, HP, MP
        R_old, rd_old = R, rd
    info['t_iterations'] = timer() - t0
    t0 = timer()
    del P, D, R, R_old, Z, HZ
    homo = float(_general_eigh(A, B, vectors=False)[-1])
    lumo = _lowest_unoccupied(H, M, hov, e0, MZ, factors[-1]) if nv > 0 else None
    info['t_gap'] = timer() - t0
    if lumo is not None and lumo <= homo:
        raise _NotApplicable('an unoccupied level lies below the occupied ones')
    info.update(solver='occupied space', iterations=it, matrix_products=products / no, groups=len(groups))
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
    _release_reserved_memory()
    S = cp.zeros((n, n))
    F = cp.zeros((n, n))
    potential = FittedPotential(auxbasis, cp.asnumpy(coeff), fit_mol.coordsBohrs, fit_mol.Zcharges, sao=sao)
    add_intersubsystem_matrices_cupy(basis, shell_groups, potential, S, F, ncores=ncores, info=info)
    if getattr(basis, 'has_ecp', False):
        F += cp.asarray(Integrals.ecp_mat_symm(basis))              # (the blocks of the subsystems are set below)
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
    sgrid.release()
    stream.synchronize()
    tm['xc'] = timer() - t0
    if exchange is not None:
        t0 = timer()
        K = cp.asarray(exchange())
        tr = cp.zeros(nsub)
        _trace_blocks_kernel[nsub, 128, nb_stream](_nb(K), _nb(D_flat), _nb(b0_d), _nb(ptr_d), _nb(tr))
        Exc += -0.25 * funcs.exx * float(tr.sum())
        K *= 0.5 * funcs.exx
        F -= K
        del K
        tm['exchange'] = timer() - t0
    # ---- occupied eigenvalues
    t0 = timer()
    tr = cp.zeros(nsub)
    _trace_blocks_kernel[nsub, 128, nb_stream](_nb(F), _nb(D_flat), _nb(b0_d), _nb(ptr_d), _nb(tr))
    trace = float(tr.sum())
    matrices = [F, S]
    del F, S
    _release_reserved_memory()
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
