"""
CUDA kernels of the GPU grid terms of subsystem DFT and frozen-density embedding
(:mod:`pyfock.Integrals.eval_xc_emb_cupy` documents the algorithm and drives them).

The grid is partitioned by the plan of the CPU algorithm 3 (k-d tree leaves with their shell lists). The
basis functions of a chunk of leaves are evaluated in a *function-major* layout: component ``d``, function
``j``, point ``k`` of chunk leaf ``b`` at ``nd * off_b + d * kpad * npad + j * kpad + k`` (the leaf padded
to ``kpad x npad``, as in the GPU algorithm 4, whose AO kernel :func:`_make_ao_fm_kernel` follows).

In subsystem DFT (monomolecular basis expansion) the density matrix is block-diagonal in the subsystems,
and the function list of a leaf is sorted by subsystem: it is a sequence of *segments*, the functions of one
subsystem each (columns ``c0 .. c0 + n`` of the leaf). An *entry* is one segment of one leaf of a chunk;
its *pairs* are its (entry, point) combinations, stored contiguously (pair ``p0_e + k`` for point ``k`` of
the leaf). The kernels:

* :data:`ao_fm_kernel` - the basis functions (and gradients) of the leaves of a chunk, function-major.
* :data:`sub_density_kernel` - one block per leaf, one thread per point: for every segment of the leaf
  the density of that subsystem, ``rho_I = sum_ij chi_i D^I_ij chi_j`` (and its gradient, and tau for a
  meta-GGA), so the products cost ``sum_I n_I^2`` per point instead of ``(sum_I n_I)^2``; the subsystem
  densities go to the pair arrays, their sum (in a fixed order) to the point arrays.
* :data:`pair_kernel` - one block per leaf, one thread per point, the segments in order: the subsystem's
  own terms at its pairs (the kinetic functional where ``rho_I > rho_sub``, the subsystem minus the
  non-additive xc functional already evaluated where ``rho_I > rho_xc``), the factors of the potential
  (``f0 = w/2 (v_rho,t + v_rho,I)``, ``f = 2 w (v_sigma,t grad rho_t + v_sigma,I grad rho_I)``,
  ``ft = w v_tau,I / 4``) applied to the segment's functions (``Bm``), and the segment's energy terms.
* :data:`sub_potential_kernel` - one block per leaf, its threads over the elements ``(i, j)`` of the blocks
  of all segments of the leaf: ``M_ij = sum_k chi_ik Bm_jk`` over the leaf's points, added to the
  subsystem's block of the (unsymmetrized) potential with an atomic addition.
* :func:`symmetrize_blocks_kernel` - ``V_I = M_I + M_I^T`` for every subsystem block.
* :func:`emb_factors_kernel` - the factors of the potential of one density on a frozen background (FDE).

They live in their own module so that Numba's on-disk cache of the compiled kernels survives edits of
the driver.
"""
import math

import numpy as np
import numba
from numba import cuda

from pyfock.XC.kinetic_cuda import kedf_sum
from . import eval_xc_4_cuda_kernels as K4

__all__ = ['ao_fm_kernel', 'sub_density_kernel', 'pair_kernel', 'sub_potential_kernel', 'symmetrize_blocks_kernel',
           'emb_factors_kernel', 'DENS_THREADS', 'POT_THREADS', 'PAIR_THREADS']

DENS_THREADS = 128   # threads of the density kernel (one block per leaf, one thread per point)
POT_THREADS = 128    # threads of the potential kernel (one block per leaf, threads over the elements)
PAIR_THREADS = 128   # threads of the pair kernel


def _make_ao_fm_kernel(T, ND, NW):
    """Values (``ND = 1``) or values and gradients (``ND = 4``) of the basis functions of the leaves of a chunk
    in the *function-major* layout of these kernels: component ``d``, function ``j``, point ``k`` of chunk
    leaf ``b`` at ``ND * off_b + d * kpad * npad + j * kpad + k``. The arithmetic and the tiles (32 points x
    32 functions, warps over the runs of shells of a tile, lanes over the points, the radial part once per
    shell and point) are those of the shell-warp kernel of algorithm 4
    (:func:`pyfock.Integrals.eval_xc_4_cuda_kernels._make_ao_shell_kernel`), but every lane writes its own
    point, so the writes of a warp are consecutive without a pass through shared memory. Only the valid
    points and functions are written (the padding is never read)."""
    zero = T(0.0)
    two = T(2.0)
    ipow = K4._ipow_factory(T)
    dist = K4._distance_factory(T)
    expcut = T(46.0)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(coords, rel_pts, rel_bf, rcut2_f32, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo,
               leaf_k, leaf_bf_ptr, leaf_bf, leaf_nbf, bf_shell, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef,
               bf_lmn, bf_ratio, out):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        t = tile - tile_ptr[b]
        kpad = c_kpad[b]
        npad = c_npad[b]
        ntj = (npad + 31) // 32
        kt = t // ntj
        k0 = kt * 32
        j0 = (t - kt * ntj) * 32
        leaf = c_leaves[b]
        nfun = leaf_nbf[leaf] - j0
        if nfun > 32:
            nfun = 32
        npts = leaf_k[leaf]
        lane = cuda.threadIdx.x % 32
        warp = cuda.threadIdx.x // 32
        qbase = leaf_bf_ptr[leaf] + j0
        sl = -1
        if lane < nfun:
            sl = bf_shell[leaf_bf[qbase + lane]]
        sp = cuda.shfl_up_sync(0xffffffff, sl, 1)
        starts = cuda.ballot_sync(0xffffffff, lane < nfun and (lane == 0 or sl != sp))
        kk = k0 + lane
        live = kk < npts
        g = 0
        if live:
            g = leaf_lo[leaf] + kk
        stride = kpad * npad
        base = ND * c_off[b] + j0 * kpad + kk
        m = numba.int64(starts) & 0xFFFFFFFF
        r = 0
        while m != 0:
            f0 = cuda.ffs(m) - 1
            m = m & (m - 1)
            f1 = nfun
            if m != 0:
                f1 = cuda.ffs(m) - 1
            if r % NW == warp and live:
                i0 = leaf_bf[qbase + f0]
                s = bf_shell[i0]
                ddx, ddy, ddz, dr2, inside = dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g,
                                                  qbase + f0, s)
                if inside:
                    dx = T(ddx)
                    dy = T(ddy)
                    dz = T(ddz)
                    r2 = T(dr2)
                    R = zero
                    R2 = zero
                    for p in range(sh_nprim[s]):
                        a = sh_expnts[s, p]
                        tt = a * r2
                        if tt < expcut:
                            cpv = sh_coef[s, p] * math.exp(-tt)
                            R += cpv
                            R2 += a * cpv
                    for f in range(f0, f1):
                        i = i0 + (f - f0)
                        cr = bf_ratio[i]
                        l = bf_lmn[i, 0]
                        mm = bf_lmn[i, 1]
                        n = bf_lmn[i, 2]
                        xl = ipow(dx, l)
                        ym = ipow(dy, mm)
                        zn = ipow(dz, n)
                        P = xl * ym * zn
                        o = base + f * kpad
                        out[o] = cr * (P * R)
                        if ND == 4:
                            Px = zero
                            Py = zero
                            Pz = zero
                            if l > 0:
                                Px = T(l) * ipow(dx, l - 1) * ym * zn
                            if mm > 0:
                                Py = T(mm) * xl * ipow(dy, mm - 1) * zn
                            if n > 0:
                                Pz = T(n) * xl * ym * ipow(dz, n - 1)
                            out[o + stride] = cr * (Px * R - two * dx * P * R2)
                            out[o + 2 * stride] = cr * (Py * R - two * dy * P * R2)
                            out[o + 3 * stride] = cr * (Pz * R - two * dz * P * R2)
                else:
                    for f in range(f0, f1):
                        o = base + f * kpad
                        for d in range(ND):
                            out[o + d * stride] = zero
            r += 1
    return kernel


def _make_sub_density_kernel(T, FAM, PAIRS):
    """Densities of the subsystems at the points of a chunk (see the module documentation): one block per
    chunk leaf, one thread per point, the entries (segments) of the leaf in order. ``FAM`` 1: density only,
    2: and its gradient, 4: and tau (per subsystem). ``PAIRS`` 0 writes only the total density (grid
    pruning). ``pt_lo[leaf] + k`` is the position of point ``k`` of a plan leaf in the point arrays (the
    chunk's own order, or plan order). ``has_bg`` adds a frozen density (plan order) to the total. The basis
    functions are in the function-major layout of :func:`_make_ao_fm_kernel`; ``D`` holds the subsystem
    blocks (flat), read through the subsystem-local index of every column of the leaf (``col_loc``)."""
    zero = T(0.0)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(ao, nd, c_leaves, c_kpad, c_npad, c_off, leaf_k, leaf_lo, leaf_bf_ptr, col_loc,
               ent_ptr, ent_sub, ent_c0, ent_n, ent_poff, sub_ptr, sub_n, D, pt_lo, has_bg, rho_bg, grad_bg,
               rho_t, grad_t, rs, gs, ts):
        b = cuda.blockIdx.x
        leaf = c_leaves[b]
        k = leaf_k[leaf]
        kpad = c_kpad[b]
        stride = kpad * c_npad[b]
        base_l = nd * c_off[b]
        q0 = leaf_bf_ptr[leaf]
        e0 = ent_ptr[b]
        e1 = ent_ptr[b + 1]
        for kk in range(cuda.threadIdx.x, k, cuda.blockDim.x):
            r_t = 0.0
            x_t = 0.0
            y_t = 0.0
            z_t = 0.0
            for e in range(e0, e1):
                I = ent_sub[e]
                c0 = ent_c0[e]
                n = ent_n[e]
                base = sub_ptr[I]
                nI = sub_n[I]
                qc = q0 + c0
                a = base_l + c0 * kpad + kk
                a0 = zero
                ax = zero
                ay = zero
                az = zero
                at = zero
                for j in range(n):
                    drow = base + col_loc[qc + j] * nI
                    f = zero
                    hx = zero
                    hy = zero
                    hz = zero
                    for i in range(n):
                        dij = D[drow + col_loc[qc + i]]
                        ai = a + i * kpad
                        f += ao[ai] * dij
                        if FAM == 4:
                            hx += ao[ai + stride] * dij
                            hy += ao[ai + 2 * stride] * dij
                            hz += ao[ai + 3 * stride] * dij
                    aj = a + j * kpad
                    a0 += f * ao[aj]
                    if FAM >= 2:
                        ax += f * ao[aj + stride]
                        ay += f * ao[aj + 2 * stride]
                        az += f * ao[aj + 3 * stride]
                    if FAM == 4:
                        at += hx * ao[aj + stride] + hy * ao[aj + 2 * stride] + hz * ao[aj + 3 * stride]
                s0 = numba.float64(a0)
                if PAIRS == 1:
                    p = ent_poff[e] + kk
                    rs[p] = s0
                    if FAM >= 2:
                        gs[0, p] = 2.0 * numba.float64(ax)
                        gs[1, p] = 2.0 * numba.float64(ay)
                        gs[2, p] = 2.0 * numba.float64(az)
                    if FAM == 4:
                        ts[p] = 0.5 * numba.float64(at)
                r_t += s0
                if FAM >= 2:
                    x_t += 2.0 * numba.float64(ax)
                    y_t += 2.0 * numba.float64(ay)
                    z_t += 2.0 * numba.float64(az)
            if has_bg:
                gb = leaf_lo[leaf] + kk
                r_t += rho_bg[gb]
                if FAM >= 2:
                    x_t += grad_bg[0, gb]
                    y_t += grad_bg[1, gb]
                    z_t += grad_bg[2, gb]
            g = pt_lo[leaf] + kk
            rho_t[g] = r_t
            if FAM >= 2:
                grad_t[0, g] = x_t
                grad_t[1, g] = y_t
                grad_t[2, g] = z_t
    return kernel


@cuda.jit(device=True, inline=True, cache=True)
def _block_sum4(a, b, c, d, sh):
    """Sums of ``a, b, c, d`` over the threads of the block (blockDim.x a multiple of 32, at most 1024),
    valid in thread 0; ``sh`` is shared scratch of shape ``(4, 32)``."""
    lane = cuda.threadIdx.x % 32
    warp = cuda.threadIdx.x // 32
    o = 16
    while o > 0:
        a += cuda.shfl_down_sync(0xffffffff, a, o)
        b += cuda.shfl_down_sync(0xffffffff, b, o)
        c += cuda.shfl_down_sync(0xffffffff, c, o)
        d += cuda.shfl_down_sync(0xffffffff, d, o)
        o //= 2
    if lane == 0:
        sh[0, warp] = a
        sh[1, warp] = b
        sh[2, warp] = c
        sh[3, warp] = d
    cuda.syncthreads()
    nw = cuda.blockDim.x // 32
    if warp == 0:
        a = sh[0, lane] if lane < nw else 0.0
        b = sh[1, lane] if lane < nw else 0.0
        c = sh[2, lane] if lane < nw else 0.0
        d = sh[3, lane] if lane < nw else 0.0
        o = 16
        while o > 0:
            a += cuda.shfl_down_sync(0xffffffff, a, o)
            b += cuda.shfl_down_sync(0xffffffff, b, o)
            c += cuda.shfl_down_sync(0xffffffff, c, o)
            d += cuda.shfl_down_sync(0xffffffff, d, o)
            o //= 2
    return a, b, c, d


def _make_pair_kernel(T, FAM, HAS_XC):
    """The subsystem's own terms, the potential factors and the energy terms of every pair of a chunk (one
    block per chunk leaf, one thread per point, the leaf's entries in order; see the module documentation),
    and the factors applied to the entry's basis functions: ``Bm`` (function-major, ``nda`` components, the
    entry's columns) with ``Bm_0 = f0 chi + f . grad chi`` and, for a meta-GGA, ``Bm_c = ft d_c chi``, so that
    the potential block of the entry is ``chi^T Bm_0 + sum_c (d_c chi)^T Bm_c`` (:func:`sub_potential_kernel`).

    ``FAM``: 1 LDA, 2 GGA, 4 meta-GGA. ``HAS_XC``: the subsystem and non-additive xc functionals differ, and
    ``vrx, vsx, vtx`` (the difference of their derivatives) and ``exs, exn`` (their energies per particle)
    hold the values at the pairs where they were evaluated (zero elsewhere). ``ent_acc[e]`` (zero on entry)
    receives the electrons, the subsystem xc energy, the non-additive xc energy and the kinetic-functional
    energy of the entry's density (a warp reduction per entry and group of 32 points, then an atomic
    addition per warp)."""

    @cuda.jit(fastmath=True, cache=True)
    def kernel(ent_ptr, ent_poff, ent_c0, ent_n, c_leaves, c_kpad, c_npad, c_off, leaf_k, pt_lo, weights, rs, gs,
               vr_t, vs_t, grad_t, vrx, vsx, vtx, exs, exn, kforms, kparams, kcoefs, nk, rho_sub, ao, nd, nda, bm,
               ent_acc):
        b = cuda.blockIdx.x
        leaf = c_leaves[b]
        k = leaf_k[leaf]
        kpad = c_kpad[b]
        stride = kpad * c_npad[b]
        a_l = nd * c_off[b]
        b_l = nda * c_off[b]
        g0 = pt_lo[leaf]
        e0 = ent_ptr[b]
        e1 = ent_ptr[b + 1]
        for kb in range(0, k, cuda.blockDim.x):
            kk = kb + cuda.threadIdx.x
            live = kk < k
            w = 0.0
            vrt = 0.0
            vst = 0.0
            tx = 0.0
            ty = 0.0
            tz = 0.0
            if live:
                g = g0 + kk
                w = weights[g]
                vrt = vr_t[g]
                if FAM >= 2:
                    vst = vs_t[g]
                    tx = grad_t[0, g]
                    ty = grad_t[1, g]
                    tz = grad_t[2, g]
            for e in range(e0, e1):
                s_nel = 0.0
                s_es = 0.0
                s_en = 0.0
                s_ek = 0.0
                if live:
                    p = ent_poff[e] + kk
                    r = rs[p]
                    s_nel = w * r
                    gx = 0.0
                    gy = 0.0
                    gz = 0.0
                    sig = 0.0
                    if FAM >= 2:
                        gx = gs[0, p]
                        gy = gs[1, p]
                        gz = gs[2, p]
                        sig = gx * gx + gy * gy + gz * gz
                    vra = 0.0
                    vsa = 0.0
                    vta = 0.0
                    if nk > 0 and r > rho_sub:
                        ek, vrk, vsk = kedf_sum(kforms, kparams, kcoefs, r, sig)
                        s_ek = w * r * ek
                        vra -= vrk
                        vsa -= vsk
                    if HAS_XC:
                        vra += vrx[p]
                        if FAM >= 2:
                            vsa += vsx[p]
                        if FAM == 4:
                            vta = vtx[p]
                        s_es = w * r * exs[p]
                        s_en = w * r * exn[p]
                    f0 = T(0.5 * w * (vrt + vra))
                    fx = T(0.0)
                    fy = T(0.0)
                    fz = T(0.0)
                    if FAM >= 2:
                        w2 = 2.0 * w
                        fx = T(w2 * (vst * tx + vsa * gx))
                        fy = T(w2 * (vst * ty + vsa * gy))
                        fz = T(w2 * (vst * tz + vsa * gz))
                    ft = T(0.25 * w * vta)
                    c0 = ent_c0[e]
                    n = ent_n[e]
                    ai = a_l + c0 * kpad + kk
                    bi = b_l + c0 * kpad + kk
                    for j in range(n):
                        v = f0 * ao[ai]
                        if FAM >= 2:
                            v += fx * ao[ai + stride] + fy * ao[ai + 2 * stride] + fz * ao[ai + 3 * stride]
                        bm[bi] = v
                        if FAM == 4:
                            bm[bi + stride] = ft * ao[ai + stride]
                            bm[bi + 2 * stride] = ft * ao[ai + 2 * stride]
                            bm[bi + 3 * stride] = ft * ao[ai + 3 * stride]
                        ai += kpad
                        bi += kpad
                # per warp, then one atomic addition per warp and term (ent_acc is zero on entry)
                o = 16
                while o > 0:
                    s_nel += cuda.shfl_down_sync(0xffffffff, s_nel, o)
                    s_es += cuda.shfl_down_sync(0xffffffff, s_es, o)
                    s_en += cuda.shfl_down_sync(0xffffffff, s_en, o)
                    s_ek += cuda.shfl_down_sync(0xffffffff, s_ek, o)
                    o //= 2
                if cuda.threadIdx.x % 32 == 0 and kb + cuda.threadIdx.x < k:
                    cuda.atomic.add(ent_acc, (e, 0), s_nel)
                    if HAS_XC:
                        cuda.atomic.add(ent_acc, (e, 1), s_es)
                        cuda.atomic.add(ent_acc, (e, 2), s_en)
                    if nk > 0:
                        cuda.atomic.add(ent_acc, (e, 3), s_ek)
    return kernel


def _make_sub_potential_kernel(T, FAM):
    """The potential blocks of the entries of a chunk: one block of threads per chunk leaf, its threads over
    the elements ``(i, j)`` of the blocks of all entries of the leaf (``ent_elem``: running count of the
    elements ``n^2`` of the chunk's entries), every element summed over the leaf's points,
    ``M_ij = sum_k chi_ik Bm_jk`` (plus ``sum_c d_c chi_ik Bm_c,jk`` for a meta-GGA) and added to the
    subsystem's block of ``Vu`` with an atomic addition (``V = M + M^T`` is formed at the end)."""

    @cuda.jit(fastmath=True, cache=True)
    def kernel(ao, nd, bm, nda, c_leaves, c_kpad, c_npad, c_off, leaf_k, leaf_bf_ptr, col_loc, ent_ptr, ent_elem,
               ent_sub, ent_c0, ent_n, sub_ptr, sub_n, Vu):
        b = cuda.blockIdx.x
        leaf = c_leaves[b]
        k = leaf_k[leaf]
        kpad = c_kpad[b]
        stride = kpad * c_npad[b]
        a_base = nd * c_off[b]
        b_base = nda * c_off[b]
        q0 = leaf_bf_ptr[leaf]
        e0 = ent_ptr[b]
        e1 = ent_ptr[b + 1]
        x0 = ent_elem[e0]
        nelem = ent_elem[e1] - x0
        e = e0
        for x in range(cuda.threadIdx.x, nelem, cuda.blockDim.x):
            xg = x0 + x
            while ent_elem[e + 1] <= xg:
                e += 1
            n = ent_n[e]
            loc = xg - ent_elem[e]
            i = loc // n
            j = loc - i * n
            c0 = ent_c0[e]
            ai = a_base + (c0 + i) * kpad
            bj = b_base + (c0 + j) * kpad
            acc = T(0.0)
            for kk in range(k):
                acc += ao[ai + kk] * bm[bj + kk]
            if FAM == 4:
                for c in range(1, 4):
                    aic = ai + c * stride
                    bjc = bj + c * stride
                    for kk in range(k):
                        acc += ao[aic + kk] * bm[bjc + kk]
            I = ent_sub[e]
            qc = q0 + c0
            cuda.atomic.add(Vu, sub_ptr[I] + col_loc[qc + i] * sub_n[I] + col_loc[qc + j], numba.float64(acc))
    return kernel


@cuda.jit(cache=True)
def symmetrize_blocks_kernel(Vu, sub_ptr, sub_n, V):
    """``V_I = M_I + M_I^T`` for the block of every subsystem ``I`` (one block of threads per subsystem)."""
    I = cuda.blockIdx.x
    n = sub_n[I]
    base = sub_ptr[I]
    for x in range(cuda.threadIdx.x, n * n, cuda.blockDim.x):
        a = x // n
        c = x - a * n
        V[base + x] = Vu[base + x] + Vu[base + c * n + a]


@cuda.jit(cache=True)
def emb_factors_kernel(n, fam, w, vr_t, vs_t, vt_a, grad_t, vr_a, vs_a, grad_a, use_a, fac):
    """Factors of the embedded potential at the points of a chunk (FDE, :func:`eval_embedded_cupy`):
    ``f0 = w/2 (vr_t + vr_a)``, ``f = 2 w (vs_t grad rho_t + vs_a grad rho_a)``, ``gt = w vt_a / 4``
    (``use_a`` False leaves out the active terms)."""
    g = cuda.grid(1)
    if g >= n:
        return
    ww = w[g]
    a = vr_t[g]
    if use_a:
        a += vr_a[g]
    fac[0, g] = 0.5 * ww * a
    if fam >= 2:
        st = vs_t[g]
        sa = vs_a[g] if use_a else 0.0
        w2 = 2.0 * ww
        fac[1, g] = w2 * (st * grad_t[0, g] + sa * grad_a[0, g])
        fac[2, g] = w2 * (st * grad_t[1, g] + sa * grad_a[1, g])
        fac[3, g] = w2 * (st * grad_t[2, g] + sa * grad_a[2, g])
    if fam == 4:
        fac[4, g] = 0.25 * ww * vt_a[g] if use_a else 0.0


# ---------------------------------------------------------------------------------------------------
# variants by precision of the AO arrays and family (compiled at their first launch)
# ---------------------------------------------------------------------------------------------------
_F64 = np.dtype(np.float64)
_F32 = np.dtype(np.float32)
_TYPES = ((_F64, numba.float64), (_F32, numba.float32))
ao_fm_kernel = {(dt, nd): _make_ao_fm_kernel(nt, nd, K4.AO2_WARPS[dt]) for dt, nt in _TYPES for nd in (1, 4)}
sub_density_kernel = {(dt, fam, pairs): _make_sub_density_kernel(nt, fam, pairs)
                      for dt, nt in _TYPES for fam in (1, 2, 4) for pairs in (0, 1)}
pair_kernel = {(dt, fam, hx): _make_pair_kernel(nt, fam, hx) for dt, nt in _TYPES for fam in (1, 2, 4)
               for hx in (False, True)}
sub_potential_kernel = {(dt, fam): _make_sub_potential_kernel(nt, fam) for dt, nt in _TYPES for fam in (1, 2, 4)}
