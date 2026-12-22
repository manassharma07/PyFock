"""
Exchange-correlation matrix of the whole system for a density that is a sum of subsystem densities.

The density matrix is block-diagonal, so the density on the grid only needs the functions of one
subsystem at a time (as in :func:`pyfock.Integrals.eval_xc_emb.eval_subsystems`), which costs much
less than the potential matrix. That matrix couples all functions of a leaf, whatever subsystem
they belong to. It is added to the lower triangle of an existing matrix: the macro blocks of the
grid partition are processed in batches, so that the memory for their contributions stays bounded
however large the system is.
"""
import math

import numba
import numpy as np
from numba import njit, prange
from threadpoolctl import threadpool_limits

from .eval_xc_3_helpers import _xc_native_eval
from .eval_xc_emb_helpers import (_NB, AO_WORK_ROWS, RHO_CUT, _add_row_products, _eval_ao_seg, _leaf_segments,
                                  _rows_times)
from .parallel_helpers import fetch_increment

__all__ = ['add_whole_system_xc']

ROWS = 48
"""Rows of a leaf's matrix that are evaluated together."""


@njit(**_NB)
def _magnitudes(A, B, n, k, size):
    """``size`` with ``|sum_kk A[i, kk] B[j, kk]| <= size[i] size[j]`` and the functions by decreasing ``size``."""
    a_max = 0.0
    b_max = 0.0
    an = np.empty(n)
    bn = np.empty(n)
    for i in range(n):
        s = 0.0
        t = 0.0
        a = A[i]
        b = B[i]
        for kk in range(k):
            s += a[kk] * a[kk]
            t += b[kk] * b[kk]
        an[i] = math.sqrt(s)
        bn[i] = math.sqrt(t)
        a_max = max(a_max, an[i])
        b_max = max(b_max, bn[i])
    if a_max == 0.0 or b_max == 0.0:
        size[:n] = 0.0
        return np.arange(n)
    # |A_i| |B_j| <= size_i size_j for the larger of the two scaled norms
    r = math.sqrt(b_max / a_max)
    for i in range(n):
        size[i] = max(an[i] * r, bn[i] / r)
    return np.argsort(-size[:n])


@njit(**_NB)
def _leaf_products(A, B, n, k, order, size, cutoff, two_sided, As, Bs, M_buf, ridx, V):
    """
    Add ``M + M^T`` (``two_sided``) or ``M``, with ``M = A B^T``, to the lower triangle of the macro block.
    The functions are taken in the order of decreasing magnitude ``size`` (``|M_ij| <= size_i size_j``), so
    that the products above ``cutoff`` form a staircase, which is evaluated in rows of blocks.
    """
    for i in range(n):
        a = A[order[i]]
        b = B[order[i]]
        x = As[i]
        y = Bs[i]
        for kk in range(k):
            x[kk] = a[kk]
            y[kk] = b[kk]
    m = n
    for i0 in range(0, n, ROWS):
        i1 = min(n, i0 + ROWS)
        while m > 0 and size[order[m - 1]] * size[order[i0]] < cutoff:
            m -= 1
        if m == 0:
            break
        nr = i1 - i0
        M = M_buf[:nr * m].reshape(nr, m)
        np.dot(As[i0:i1], Bs[:m].T, M)
        for i in range(nr):
            gi = ridx[order[i0 + i]]
            for j in range(m):
                gj = ridx[order[j]]
                if gi >= gj:
                    V[gi, gj] += M[i, j]
                    if two_sided and gi == gj:
                        V[gi, gj] += M[i, j]
                elif two_sided:
                    V[gj, gi] += M[i, j]


@njit(parallel=True, **_NB)
def _whole_kernel(nd, fam, cutoff, coords, weights, D_flat, sub_ptr, sub_n, sh_sub, sh_loc,
                  sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale,
                  leaf_lo, leaf_hi, leaf_sh_ptr, leaf_sh, macro_leaf_lo, macro_leaf_hi, macro_sh_ptr, macro_sh,
                  macro_bf_ptr, blocks, slot, fids, coefs, V_store, acc, max_k, max_nb, max_nbM, max_seg, max_segn,
                  nthreads):
    """Density, functional and potential of the macro blocks ``blocks``; the lower triangle of the
    contribution of ``blocks[x]`` is stored by rows from ``V_store[slot[x]]``."""
    nsh = sh_coords.shape[0]
    counter = np.zeros(1, dtype=np.int64)
    for t in prange(nthreads):
        ao_buf = np.empty(nd * max_k * max_nb)
        B_buf = np.empty(max_k * max_nb)
        F_buf = np.empty((max_segn, max_k))
        Ds = np.empty((max_segn, max_segn))
        As_buf = np.empty(max_k * max_nb)
        Bs_buf = np.empty(max_k * max_nb)
        M_buf = np.empty(ROWS * max_nb)
        size = np.empty(max_nb)
        V_M = np.empty((max_nbM, max_nbM))
        wk = np.empty((AO_WORK_ROWS, max_k))
        kv = np.empty((13, max_k))
        pos_in_macro = np.empty(nsh, dtype=np.int64)
        ridx = np.empty(max_nb, dtype=np.int64)
        loc = np.empty(max_segn, dtype=np.int64)
        seg = np.empty((4, max_seg), dtype=np.int64)
        rho = kv[0]
        sigma = kv[1]
        tau = kv[2]
        gx = kv[3]
        gy = kv[4]
        gz = kv[5]
        e = kv[6]
        vrho = kv[7]
        vsigma = kv[8]
        vtau = kv[9]
        while True:
            x = fetch_increment(counter)
            if x >= blocks.shape[0]:
                break
            ib = blocks[x]
            nbM = macro_bf_ptr[ib + 1] - macro_bf_ptr[ib]
            o = 0
            for q in range(macro_sh_ptr[ib], macro_sh_ptr[ib + 1]):
                pos_in_macro[macro_sh[q]] = o
                o += sh_nbf[macro_sh[q]]
            for i in range(nbM):
                for j in range(i + 1):
                    V_M[i, j] = 0.0
            nel = 0.0
            exc = 0.0
            for il in range(macro_leaf_lo[ib], macro_leaf_hi[ib]):
                lo = leaf_lo[il]
                k = leaf_hi[il] - lo
                q0 = leaf_sh_ptr[il]
                nshb = leaf_sh_ptr[il + 1] - q0
                n = 0
                for q in range(q0, q0 + nshb):
                    s = leaf_sh[q]
                    for c in range(sh_nbf[s]):
                        ridx[n] = pos_in_macro[s] + c
                        n += 1
                if n == 0 or k == 0:
                    continue
                ao = ao_buf[:nd * n * k].reshape(nd, n, k)
                _eval_ao_seg(coords, lo, k, leaf_sh, q0, nshb, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef,
                             sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, ao, wk)
                # ---- density of every subsystem on the leaf
                for c in range(6):
                    for kk in range(k):
                        kv[c, kk] = 0.0
                nseg = _leaf_segments(leaf_sh, q0, nshb, sh_sub, sh_nbf, seg[0], seg[1], seg[2], seg[3])
                f0 = 0
                for g in range(nseg):
                    I = seg[0, g]
                    m = seg[3, g]
                    c = 0
                    for q in range(seg[1, g], seg[1, g] + seg[2, g]):
                        for i in range(sh_nbf[leaf_sh[q]]):
                            loc[c] = sh_loc[leaf_sh[q]] + i
                            c += 1
                    d0 = sub_ptr[I]
                    ns = sub_n[I]
                    for i in range(m):
                        row = d0 + loc[i] * ns
                        for j in range(m):
                            Ds[i, j] = D_flat[row + loc[j]]
                    _rows_times(Ds, ao[0, f0:f0 + m], F_buf, m, k)
                    _add_row_products(F_buf, ao[0, f0:f0 + m], rho, m, k)
                    if nd == 4:
                        _add_row_products(F_buf, ao[1, f0:f0 + m], gx, m, k)
                        _add_row_products(F_buf, ao[2, f0:f0 + m], gy, m, k)
                        _add_row_products(F_buf, ao[3, f0:f0 + m], gz, m, k)
                    if fam == 4:
                        for c in range(1, 4):
                            _rows_times(Ds, ao[c, f0:f0 + m], F_buf, m, k)
                            _add_row_products(F_buf, ao[c, f0:f0 + m], tau, m, k)
                    f0 += m
                for kk in range(k):
                    gx[kk] *= 2.0
                    gy[kk] *= 2.0
                    gz[kk] *= 2.0
                    tau[kk] *= 0.5
                    sigma[kk] = gx[kk] * gx[kk] + gy[kk] * gy[kk] + gz[kk] * gz[kk]
                    if rho[kk] <= RHO_CUT:
                        rho[kk] = 0.0
                # ---- functional
                _xc_native_eval(fids, coefs, rho[:k], sigma[:k], tau[:k], e[:k], vrho[:k], vsigma[:k], vtau[:k])
                for kk in range(k):
                    w = weights[lo + kk]
                    if rho[kk] > 0.0:
                        nel += w * rho[kk]
                        exc += w * rho[kk] * e[kk]
                        vrho[kk] *= 0.5 * w
                        s2 = 2.0 * w * vsigma[kk]
                        gx[kk] *= s2
                        gy[kk] *= s2
                        gz[kk] *= s2
                        vtau[kk] *= 0.25 * w
                    else:
                        vrho[kk] = 0.0
                        gx[kk] = 0.0
                        gy[kk] = 0.0
                        gz[kk] = 0.0
                        vtau[kk] = 0.0
                # ---- potential: M + M^T with M = A B^T
                B = B_buf[:n * k].reshape(n, k)
                As = As_buf[:n * k].reshape(n, k)
                Bs = Bs_buf[:n * k].reshape(n, k)
                if nd == 1:
                    for j in range(n):
                        Bj = B[j]
                        a0 = ao[0, j]
                        for kk in range(k):
                            Bj[kk] = vrho[kk] * a0[kk]
                else:
                    for j in range(n):
                        Bj = B[j]
                        a0 = ao[0, j]
                        a1 = ao[1, j]
                        a2 = ao[2, j]
                        a3 = ao[3, j]
                        for kk in range(k):
                            Bj[kk] = vrho[kk] * a0[kk] + gx[kk] * a1[kk] + gy[kk] * a2[kk] + gz[kk] * a3[kk]
                order = _magnitudes(ao[0], B, n, k, size)
                _leaf_products(ao[0], B, n, k, order, size, cutoff, True, As, Bs, M_buf, ridx, V_M)
                if fam == 4:
                    for c in range(1, 4):
                        for j in range(n):
                            Bj = B[j]
                            a1 = ao[c, j]
                            for kk in range(k):
                                Bj[kk] = 2.0 * vtau[kk] * a1[kk]
                        order = _magnitudes(ao[c], B, n, k, size)
                        _leaf_products(ao[c], B, n, k, order, size, cutoff, False, As, Bs, M_buf, ridx, V_M)
            p = slot[x]
            for i in range(nbM):
                row = V_M[i]
                for j in range(i + 1):
                    V_store[p + j] = row[j]
                p += i + 1
            acc[ib, 0] = nel
            acc[ib, 1] = exc


@njit(parallel=True, **_NB)
def _add_macro_blocks(V_store, slot, blocks, macro_bf_ptr, macro_bf, F, band):
    """``F[i, j] += `` the contributions of the macro blocks, ``i >= j``; every band of rows is
    written by one thread, in the order of the blocks."""
    n = F.shape[0]
    nbands = band.shape[0] - 1
    for b in prange(nbands):
        for x in range(blocks.shape[0]):
            p0 = macro_bf_ptr[blocks[x]]
            seg = macro_bf[p0:macro_bf_ptr[blocks[x] + 1]]
            i0 = np.searchsorted(seg, band[b])
            i1 = np.searchsorted(seg, band[b + 1])
            for i in range(i0, i1):
                row = F[seg[i]]
                p = slot[x] + i * (i + 1) // 2
                for j in range(i + 1):
                    row[seg[j]] += V_store[p + j]


def add_whole_system_xc(sgrid, D_flat, funcs, F, ncores=1, max_memory_gb=1.0, cutoff=1e-10):
    """
    Exchange-correlation energy and matrix of the sum of the subsystem densities.

    Parameters
    ----------
    sgrid : SubsystemGrid
        Grid partition and subsystem layout (:class:`pyfock.Integrals.eval_xc_emb.SubsystemGrid`).
    D_flat : ndarray
        The density matrices of the subsystems (:meth:`SubsystemGrid.pack`).
    funcs : EmbeddingFunctionals
        The functional of the whole system is ``funcs.fids_s``.
    F : (nbf, nbf) ndarray
        The lower triangle of the exchange-correlation matrix is added to it.
    max_memory_gb : float
        Memory for the contributions of the macro blocks of one batch.
    cutoff : float
        Products of two functions whose contribution from one leaf is smaller are neglected.

    Returns
    -------
    (float, float)
        The number of electrons and the (semilocal) exchange-correlation energy.
    """
    plan = sgrid.plan
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    sd = plan.shell
    nd = 1 if funcs.fam_s == 1 else 4
    nbf = int(plan.nbf)
    acc = np.zeros((plan.nmacro, 2))
    if plan.nmacro == 0:
        return 0.0, 0.0
    size = plan.macro_nbf.astype(np.int64) * (plan.macro_nbf.astype(np.int64) + 1) // 2
    # batches of consecutive (neighbouring) macro blocks, at least a few per thread
    per_batch = max(int(max_memory_gb * 1e9 / 8.0 / max(1.0, float(size.mean()))), 4 * nthreads)
    nbatch = max(1, int(np.ceil(plan.nmacro / per_batch)))
    cuts = np.linspace(0, plan.nmacro, nbatch + 1).astype(np.int64)
    cost = plan._macro_gemm + 60.0 * plan._macro_lin
    V_store = np.empty(max(int(size[a:b].sum()) for a, b in zip(cuts[:-1], cuts[1:])))
    # bands of rows with equal parts of the lower triangle
    nbands = max(1, min(nbf, 4 * nthreads))
    band = np.unique(np.round(nbf * np.sqrt(np.arange(nbands + 1) / nbands)).astype(np.int64))
    with threadpool_limits(limits=1, user_api='blas'):
        for a, b in zip(cuts[:-1], cuts[1:]):
            blocks = a + np.argsort(-cost[a:b], kind='stable').astype(np.int64)
            slot = np.zeros(blocks.shape[0] + 1, dtype=np.int64)
            slot[1:] = np.cumsum(size[blocks])
            _whole_kernel(nd, funcs.fam_s, float(cutoff), plan.coords, plan.weights, D_flat, sgrid.sub_ptr, sgrid.sub_n,
                          sgrid.sh_sub, sgrid.sh_loc, sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'],
                          sd['sh_expnts'], sgrid.sh_coef, sd['sh_bf0'], sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'],
                          sgrid.bf_scale, plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                          plan.macro_leaf_lo, plan.macro_leaf_hi, plan.macro_sh_ptr, plan.macro_sh, plan.macro_bf_ptr,
                          blocks, slot, funcs.fids_s, funcs.coefs_s, V_store, acc, plan.max_k, plan.max_nb,
                          plan.max_nbM, sgrid.max_seg, sgrid.max_segn, nthreads)
            _add_macro_blocks(V_store, slot, blocks, plan.macro_bf_ptr, plan.macro_bf, F, band)
    return float(acc[:, 0].sum()), float(acc[:, 1].sum())
