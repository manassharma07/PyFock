"""
Exchange-correlation matrix of the whole system for a sum of subsystem densities on the GPU.

The counterpart of :mod:`pyfock.Integrals.eval_xc_whole`. The density comes from the diagonal blocks of the density
matrix (the kernel of the subsystem pass of :mod:`pyfock.Integrals.eval_xc_emb_cupy`), so no part of the density
matrix of the whole system is gathered. The potential matrix couples all functions of a leaf: one batched matrix
product per leaf, added to the lower triangle of an existing matrix.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except ImportError:
    cp = None

from . import eval_xc_4_cuda_kernels as K4
from . import eval_xc_4_cupy_module as X4
from . import eval_xc_emb_cuda_kernels as KE
from .eval_xc_emb_cupy import (MAX_OOM_RETRIES, MIN_BATCH_BYTES, RHO_CUT, _RHO_FLOOR, _density_args, _eval_ao_fm,
                               _fast_sum, _nb, gpu_functionals, xc_on_points)

__all__ = ['add_whole_system_xc_cupy']


# ---------------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------------
@cuda.jit(cache=True)
def _sum_entries_kernel(c_leaves, leaf_k, pt_lo, ent_ptr, ent_poff, ts, tau):
    """``tau`` of the total density: the sum over the subsystems of every point (one block per chunk leaf)."""
    b = cuda.blockIdx.x
    leaf = c_leaves[b]
    for kk in range(cuda.threadIdx.x, leaf_k[leaf], cuda.blockDim.x):
        s = 0.0
        for e in range(ent_ptr[b], ent_ptr[b + 1]):
            s += ts[ent_poff[e] + kk]
        tau[pt_lo[leaf] + kk] = s


def _make_factors_kernel(FAM):
    """
    The two factors of the potential matrix ``M = A^T B`` of every leaf: ``A_0 = chi`` and
    ``B_0 = f0 chi + f . grad chi``; for a meta-GGA also ``A_c = d_c chi`` and ``B_c = ft d_c chi``. ``ao``: the basis
    functions in the function-major layout (:func:`~pyfock.Integrals.eval_xc_emb_cuda_kernels._make_ao_fm_kernel`).
    Function ``j`` of chunk leaf ``b`` is the column ``nda * (off_b + j * kpad)`` of ``A`` and ``B`` with the
    components one after the other; the rows of the padding are zero. Blocks of 32 points and 32 functions, the lanes
    over the points.
    """
    @cuda.jit(cache=True)
    def kernel(ao, nd, nda, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_k, leaf_nbf, pt_lo, fac, A, B):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        t = tile - tile_ptr[b]
        kpad = c_kpad[b]
        npad = c_npad[b]
        ntj = (npad + 31) // 32
        kt = t // ntj
        j0 = (t - kt * ntj) * 32
        kk = kt * 32 + cuda.threadIdx.x % 32
        if kk >= kpad:
            return
        leaf = c_leaves[b]
        n = leaf_nbf[leaf]
        stride = kpad * npad
        live = kk < leaf_k[leaf]
        f0 = 0.0
        fx = 0.0
        fy = 0.0
        fz = 0.0
        ft = 0.0
        if live:
            g = pt_lo[leaf] + kk
            f0 = fac[0, g]
            if FAM >= 2:
                fx = fac[1, g]
                fy = fac[2, g]
                fz = fac[3, g]
            if FAM == 4:
                ft = fac[4, g]
        for j in range(j0 + cuda.threadIdx.x // 32, j0 + 32, cuda.blockDim.x // 32):
            if j >= n:
                break
            o = nda * (c_off[b] + j * kpad) + kk
            if not live:
                for c in range(nda):
                    A[o + c * kpad] = 0.0
                    B[o + c * kpad] = 0.0
                continue
            i = nd * c_off[b] + j * kpad + kk
            v = ao[i]
            A[o] = v
            s = f0 * v
            if FAM >= 2:
                x = ao[i + stride]
                y = ao[i + 2 * stride]
                z = ao[i + 3 * stride]
                s += fx * x + fy * y + fz * z
                if FAM == 4:
                    A[o + kpad] = x
                    A[o + 2 * kpad] = y
                    A[o + 3 * kpad] = z
                    B[o + kpad] = ft * x
                    B[o + 2 * kpad] = ft * y
                    B[o + 3 * kpad] = ft * z
            B[o] = s
    return kernel


_factors_kernel = {fam: _make_factors_kernel(fam) for fam in (1, 2, 4)}


@cuda.jit(cache=True)
def _scatter_lower_kernel(M, tile_leaf, tile_ptr, c_leaves, c_npad, c_offnn, leaf_bf_ptr, leaf_bf, leaf_nbf, cutoff, F):
    """``F[bf_j, bf_i] += M[i, j] + M[j, i]`` for ``i <= j`` and every leaf of the chunk (the functions of a leaf are
    in increasing order, so this is the lower triangle); contributions below ``cutoff`` are left out. Tiles as in
    :func:`~pyfock.Integrals.eval_xc_4_cuda_kernels.scatter_upper_kernel`."""
    tile = cuda.blockIdx.x
    b = tile_leaf[tile]
    t = tile - tile_ptr[b]
    npad = c_npad[b]
    ntj = (npad + 31) // 32
    it = t // ntj
    i = it * 8 + cuda.threadIdx.y
    j = (t - it * ntj) * 32 + cuda.threadIdx.x
    leaf = c_leaves[b]
    n = leaf_nbf[leaf]
    if i < n and j < n and i <= j:
        base = c_offnn[b]
        p = leaf_bf_ptr[leaf]
        val = M[base + i * npad + j] + M[base + j * npad + i]
        if abs(val) > cutoff:
            cuda.atomic.add(F, (leaf_bf[p + j], leaf_bf[p + i]), val)


# ---------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------
def add_whole_system_xc_cupy(sg, D_flat, funcs, F, cutoff=1e-12, cp_stream=None, timings=None):
    """
    Exchange-correlation energy and matrix of the sum of the subsystem densities on the GPU.

    Parameters
    ----------
    sg : SubsystemGridGPU
        Grid partition and subsystem layout (:class:`pyfock.Integrals.eval_xc_emb_cupy.SubsystemGridGPU`).
    D_flat : array
        The density matrices of the subsystems (flat layout of ``sg``; host or device).
    funcs : EmbeddingFunctionals
        The functional of the whole system is the one of the subsystems.
    F : (nbf, nbf) cupy.ndarray
        The lower triangle of the exchange-correlation matrix is added to it (float64).
    cutoff : float
        Smaller contributions of a leaf to a matrix element are neglected.
    timings : dict, optional
        Filled with the wall time of every phase (the stream is synchronized after each).

    Returns
    -------
    (float, float)
        The number of electrons and the (semilocal) exchange-correlation energy.
    """
    cap = sg.max_batch_bytes
    # number of leaves whose contributions are complete, electrons and energy of these leaves
    state = {'leaves': 0, 'sums': cp.zeros(2)}
    attempt = 0
    try:
        while True:
            try:
                _whole_pass(sg, D_flat, funcs, F, cutoff, cp_stream, timings, state)
                break
            except cp.cuda.memory.OutOfMemoryError:
                # a chunk changes the matrix in its last step only: go on after the last complete one, in smaller chunks
                attempt += 1
                largest = min(sg.max_batch_bytes, max(sg._chunk_bytes.values(), default=sg.max_batch_bytes))
                if attempt > MAX_OOM_RETRIES or largest <= MIN_BATCH_BYTES:
                    raise
                sg.release()
                sg.max_batch_bytes = max(MIN_BATCH_BYTES, largest // 2)
                cp.get_default_memory_pool().free_all_blocks()
    finally:
        sg.max_batch_bytes = cap
    nelec, exc = (float(x) for x in cp.asnumpy(state['sums']))
    return nelec, exc


def _whole_pass(sg, D_flat, funcs, F, cutoff, cp_stream, timings, state):
    """The chunks of leaves of :func:`add_whole_system_xc_cupy` after the first ``state['leaves']`` ones."""
    t_start = timer()
    f8 = np.dtype(np.float64)
    gf = gpu_functionals(funcs)
    fam = gf.fam_s
    nd = 1 if fam == 1 else 4
    nda = 4 if fam == 4 else 1
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = X4._Timer(stream, timings is not None)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = sg.gp
        nb = gp.nb
        D = cp.ascontiguousarray(cp.asarray(D_flat, dtype=cp.float64))
        if D.shape[0] != sg.size:
            raise ValueError('D_flat has the wrong length.')
        first = state['leaves']
        chunks = sg.chunks(nd, 8, pairs=fam == 4, fam=fam, whole=True, first=first)
        sg.reserve(('whole', nd, fam, first))
        dens = KE.sub_density_kernel[(f8, fam, 1 if fam == 4 else 0)]
        rho_bg = _nb(cp.zeros(1))
        grad_bg = _nb(cp.zeros((3, 1)))
        dummy1 = cp.zeros(1)
        dummy3 = cp.zeros((3, 1))
        t0 = mark('setup', t_start)
        for sc in chunks:
            ch = sc.ch
            t0 = timer()
            pts = gp.chunk_points(ch)
            lo_local = ch.nb['leaf_lo_local']
            n_c = pts['n']
            ao = cp.empty(nd * ch.total_kn)
            A = cp.empty(nda * ch.total_kn)
            B = cp.empty(nda * ch.total_kn)
            M = cp.empty(ch.total_nn)
            _eval_ao_fm(gp, ch, f8, nd, ao, nb_stream)
            t0 = mark('ao', t0)
            # ---- density of the subsystem blocks
            rho = cp.empty(n_c)
            grad = cp.empty((3, n_c)) if fam >= 2 else dummy3
            rs = gs = ts = None
            if fam == 4:
                rs, gs, ts = cp.empty(sc.npairs), cp.empty((3, sc.npairs)), cp.empty(sc.npairs)
            dens[ch.count, KE.DENS_THREADS, nb_stream](
                *_density_args(sg, sc, ao, nd, D, lo_local, False, rho_bg, grad_bg, rho, grad,
                               dummy1 if rs is None else rs, dummy3 if gs is None else gs, dummy1 if ts is None else ts))
            tau = None
            if fam == 4:
                tau = cp.empty(n_c)
                _sum_entries_kernel[ch.count, KE.DENS_THREADS, nb_stream](
                    ch.nb['leaves'], nb['leaf_k'], lo_local, sc.nb['ent_ptr'], sc.nb['ent_poff'], _nb(ts), _nb(tau))
            del rs, gs, ts
            t0 = mark('density', t0)
            # ---- functional and the factors of the potential
            w = pts['weights']
            live = rho > RHO_CUT
            sigma = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2] if fam >= 2 else None
            e, vr, vs, vt = xc_on_points(gf.comps_s, cp.maximum(rho, _RHO_FLOOR), sigma=sigma, tau=tau)
            sums = cp.stack((_fast_sum(w * rho), _fast_sum(cp.where(live, w * rho * e, 0.0))))
            w = cp.where(live, w, 0.0)
            fac = cp.zeros((5, n_c))
            fac[0] = 0.5 * w * cp.where(live, vr, 0.0)
            if fam >= 2:
                fac[1:4] = 2.0 * w * cp.where(live, vs, 0.0) * grad
            if fam == 4:
                fac[4] = 0.25 * w * cp.where(live, vt, 0.0)
            del rho, grad, tau, sigma, e, vr, vs, vt, live, w
            t0 = mark('functional', t0)
            # ---- potential matrix of every leaf
            _factors_kernel[fam][ch.ntiles['ao32'], 128, nb_stream](
                _nb(ao), nd, nda, *ch.tiles('ao32'), *ch.leaf_args(), nb['leaf_k'], nb['leaf_nbf'], lo_local, _nb(fac),
                _nb(A), _nb(B))
            t0 = mark('factors', t0)
            X4.gemm_runs(ch, 'T', 'N',
                         lambda kp, n_: (n_, n_, nda * kp, nda * kp, nda * kp, n_, nda * kp * n_, nda * kp * n_, n_ * n_),
                         B, 0, nda, 'kn', A, 0, nda, 'kn', M, 1, 'nn', f8)
            t0 = mark('products', t0)
            _scatter_lower_kernel[ch.ntiles['sq'], K4.SQ_TILE, nb_stream](
                _nb(M), *ch.tiles('sq'), *ch.leaf_args(False), nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'],
                float(cutoff), _nb(F))
            state['sums'] += sums
            state['leaves'] += ch.count
            t0 = mark('scatter', t0)
            del ao, A, B, M, fac
        stream.synchronize()
    if timings is not None:
        mark.timings['total'] = timer() - t_start
        mark.timings['chunks'] = len(chunks)
        for k, val in mark.timings.items():
            timings[k] = timings.get(k, 0.0) + val
