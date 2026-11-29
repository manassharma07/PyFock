"""
CUDA kernels of the GPU exchange-correlation algorithm 4 (:mod:`pyfock.Integrals.eval_xc_4_cupy`, which
documents the algorithm).

Every kernel works on a *chunk* of leaves of an :class:`~pyfock.Integrals.eval_xc_3.XCPlan`. Leaf ``b`` of a
chunk is a dense block of ``kpad_b`` points by ``npad_b`` basis functions (multiples of 8, zero in the
padding), stored at offset ``nd * off_b`` of a flat work buffer with ``nd`` components (``off_b`` counts
``kpad * npad`` elements; ``offnn_b`` counts ``npad * npad`` for the per-leaf square matrices), so that the
leaves of equal shape are the strided batches of the driver's GEMMs. One launch covers the whole chunk:
the blocks of a kernel are the *tiles* of all its leaves, and ``tile_leaf[blockIdx.x]`` and
``tile_ptr[leaf]`` map a block to its leaf and to its tile within the leaf.

The basis functions are evaluated with one thread per (point, function), so that a warp writes 32
consecutive columns of a row. The arithmetic is that of the CPU (``eval_xc_3_helpers._eval_ao_block``):
a shell beyond its radial cutoff is zero at a point, a primitive with ``alpha r^2 > 46`` is dropped. The
distance to the shell centre and the cutoff test are always evaluated in double precision, the rest in
the precision of the output arrays (the single-precision variants serve the dynamic precision of the SCF).

They live in their own module so that Numba's on-disk cache of the compiled kernels survives edits of the
driver.
"""
import math

import numpy as np
import numba
from numba import cuda

__all__ = ['ao_kernel', 'ao_shell_kernel', 'bm_from_ao_kernel', 'gather_dmat_kernel', 'density_kernel',
           'density_fused_kernel',
           'scatter_upper_kernel',
           'grad_leaf_kernel', 'translation_kernel', 'AO_TILE', 'AO2_WARPS', 'SQ_TILE', 'PT_TILE', 'FN_TILE']

_EXP_CUTOFF = 46.0   # exp(-46) ~ 1e-20, as on the CPU

AO_TILE = (32, 4)    # (functions, points) per block of the AO kernels
# warps per block of the shell-warp AO kernel (tiles of 32 points x 32 functions), per precision: the double-
# precision tile buffer (34 KB) limits the blocks per multiprocessor, so more warps share it
AO2_WARPS = {np.dtype(np.float64): 8, np.dtype(np.float32): 4}
SQ_TILE = (32, 8)    # (columns, rows) per block of the kernels on the npad x npad matrices
PT_TILE = 4          # points per block of the one-warp-per-point kernels (128 threads)
FN_TILE = 128        # functions per block of the per-function gradient kernel


def _ipow_factory(T):
    one = T(1.0)

    @cuda.jit(device=True, inline=True, cache=True)
    def ipow(x, n):
        r = one
        for _ in range(n):
            r *= x
        return r
    return ipow


def _distance_factory(T):
    """Offset of a point from a shell centre, its square and whether the point is within the shell's cutoff.

    Double precision: from the plan-order coordinates and the shell centres, as on the CPU. Single precision
    (the early SCF iterations with dynamic precision): from the single-precision offsets of the point and of
    the shell centre from the centre of the point's leaf, so that no double-precision operation is left in
    the kernels (1/64 of the single-precision rate on GeForce cards); the offsets are a few Bohr, so the
    error of the difference is ~1e-6 Bohr, and the cutoff test of a point right at a shell's cutoff radius
    may come out differently (the function is ~1e-9 there)."""
    if T is numba.float32:
        @cuda.jit(device=True, inline=True, cache=True)
        def dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g, q, s):
            dx = rel_pts[g, 0] - rel_bf[q, 0]
            dy = rel_pts[g, 1] - rel_bf[q, 1]
            dz = rel_pts[g, 2] - rel_bf[q, 2]
            r2 = dx * dx + dy * dy + dz * dz
            return dx, dy, dz, r2, r2 <= rcut2_f32[s]
        return dist

    @cuda.jit(device=True, inline=True, cache=True)
    def dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g, q, s):
        dx = coords[g, 0] - sh_coords[s, 0]
        dy = coords[g, 1] - sh_coords[s, 1]
        dz = coords[g, 2] - sh_coords[s, 2]
        r2 = dx * dx + dy * dy + dz * dz
        return dx, dy, dz, r2, r2 <= sh_rcut2[s]
    return dist


def _make_ao_kernel(T, ND, WMODE):
    """Values (``nd = 1``), values and gradients (4) or values, gradients and second derivatives (10) of the
    basis functions of the leaves of a chunk (components x, y, z and xx, xy, xz, yy, yz, zz; columns in the
    order of the leaf's function list). Block = (32 functions, 4 points) of one leaf. With ``wmode = 1`` the
    gradient weight ``W = cot0 chi + cot1 d_x chi + cot2 d_y chi + cot3 d_z chi`` (``cot[4, N]`` in the
    order of the plan) also goes to ``W`` (one component). ``ND`` and ``WMODE`` are compile-time constants of
    the variant (``ao_kernel[(dtype, nd, wmode)]``), so that each variant only holds the registers of its own
    path; the ``nd`` and ``wmode`` arguments are ignored."""
    zero = T(0.0)
    two = T(2.0)
    four = T(4.0)
    ipow = _ipow_factory(T)
    dist = _distance_factory(T)
    expcut = T(_EXP_CUTOFF)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(coords, rel_pts, rel_bf, rcut2_f32, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo,
               leaf_k, leaf_bf_ptr, leaf_bf, leaf_nbf, bf_shell, sh_coords, sh_rcut2, sh_nprim, sh_expnts, bf_lmn,
               bf_coef, nd, out, wmode, cot, W):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        t = tile - tile_ptr[b]
        kpad = c_kpad[b]
        npad = c_npad[b]
        ntj = (npad + 31) // 32
        kt = t // ntj
        kk = kt * 4 + cuda.threadIdx.y
        j = (t - kt * ntj) * 32 + cuda.threadIdx.x
        if j >= npad or kk >= kpad:
            return
        leaf = c_leaves[b]
        off = c_off[b]
        base = ND * off + kk * npad + j
        stride = kpad * npad
        valid = j < leaf_nbf[leaf] and kk < leaf_k[leaf]
        i = 0
        s = 0
        g = 0
        dx = zero
        dy = zero
        dz = zero
        r2 = zero
        if valid:
            q = leaf_bf_ptr[leaf] + j
            i = leaf_bf[q]
            s = bf_shell[i]
            g = leaf_lo[leaf] + kk
            ddx, ddy, ddz, dr2, inside = dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g, q, s)
            dx = T(ddx)
            dy = T(ddy)
            dz = T(ddz)
            r2 = T(dr2)
            valid = inside
        if not valid:
            for d in range(ND):
                out[base + d * stride] = zero
            if WMODE == 1:
                W[off + kk * npad + j] = zero
            return
        R = zero
        R2 = zero
        R3 = zero
        for p in range(sh_nprim[s]):
            a = sh_expnts[s, p]
            tt = a * r2
            if tt < expcut:
                cpv = bf_coef[i, p] * math.exp(-tt)
                R += cpv
                R2 += a * cpv
                if ND == 10:
                    R3 += a * a * cpv
        l = bf_lmn[i, 0]
        m = bf_lmn[i, 1]
        n = bf_lmn[i, 2]
        xl = ipow(dx, l)
        ym = ipow(dy, m)
        zn = ipow(dz, n)
        P = xl * ym * zn
        v = P * R
        out[base] = v
        if ND >= 4:
            Px = zero
            Py = zero
            Pz = zero
            if l > 0:
                Px = T(l) * ipow(dx, l - 1) * ym * zn
            if m > 0:
                Py = T(m) * xl * ipow(dy, m - 1) * zn
            if n > 0:
                Pz = T(n) * xl * ym * ipow(dz, n - 1)
            vx = Px * R - two * dx * P * R2
            vy = Py * R - two * dy * P * R2
            vz = Pz * R - two * dz * P * R2
            out[base + stride] = vx
            out[base + 2 * stride] = vy
            out[base + 3 * stride] = vz
            if WMODE == 1:
                W[off + kk * npad + j] = T(cot[0, g]) * v + T(cot[1, g]) * vx + T(cot[2, g]) * vy + T(cot[3, g]) * vz
            if ND == 10:
                Pxx = zero
                Pyy = zero
                Pzz = zero
                Pxy = zero
                Pxz = zero
                Pyz = zero
                if l > 1:
                    Pxx = T(l * (l - 1)) * ipow(dx, l - 2) * ym * zn
                if m > 1:
                    Pyy = T(m * (m - 1)) * xl * ipow(dy, m - 2) * zn
                if n > 1:
                    Pzz = T(n * (n - 1)) * xl * ym * ipow(dz, n - 2)
                if l > 0 and m > 0:
                    Pxy = T(l * m) * ipow(dx, l - 1) * ipow(dy, m - 1) * zn
                if l > 0 and n > 0:
                    Pxz = T(l * n) * ipow(dx, l - 1) * ym * ipow(dz, n - 1)
                if m > 0 and n > 0:
                    Pyz = T(m * n) * xl * ipow(dy, m - 1) * ipow(dz, n - 1)
                out[base + 4 * stride] = Pxx * R - four * dx * Px * R2 + P * (four * dx * dx * R3 - two * R2)
                out[base + 5 * stride] = Pxy * R - two * (dy * Px + dx * Py) * R2 + four * dx * dy * P * R3
                out[base + 6 * stride] = Pxz * R - two * (dz * Px + dx * Pz) * R2 + four * dx * dz * P * R3
                out[base + 7 * stride] = Pyy * R - four * dy * Py * R2 + P * (four * dy * dy * R3 - two * R2)
                out[base + 8 * stride] = Pyz * R - two * (dz * Py + dy * Pz) * R2 + four * dy * dz * P * R3
                out[base + 9 * stride] = Pzz * R - four * dz * Pz * R2 + P * (four * dz * dz * R3 - two * R2)
    return kernel


def _make_ao_shell_kernel(T, ND, NW):
    """Values (``ND = 1``) or values and gradients (``ND = 4``) of the basis functions of the leaves of a chunk,
    in the layout of the AO kernel, one block per tile of 32 points x 32 functions of a leaf. The functions of a
    tile form runs of whole or partial shells (a leaf lists the functions of a shell together); every warp
    takes every ``NW``-th run, its lanes the 32 points. The radial part (the contraction and its
    derivative) is evaluated once per shell and point and scaled per function (the coefficients of a shell's
    functions differ by a factor, ``bf_ratio``), and the lanes of a warp share the shell's data, its number of
    primitives and mostly its cutoff test, where the AO kernel has 32 functions of up to a dozen shells in a
    warp. The tile goes through shared memory, so that every write covers consecutive functions."""
    zero = T(0.0)
    two = T(2.0)
    ipow = _ipow_factory(T)
    dist = _distance_factory(T)
    expcut = T(_EXP_CUTOFF)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(coords, rel_pts, rel_bf, rcut2_f32, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo,
               leaf_k, leaf_bf_ptr, leaf_bf, leaf_nbf, bf_shell, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef,
               bf_lmn, bf_ratio, out):
        buf = cuda.shared.array((ND, 32, 33), dtype=T)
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
        nfun = leaf_nbf[leaf] - j0            # functions of the leaf in this tile (at least 1)
        if nfun > 32:
            nfun = 32
        npts = leaf_k[leaf]
        lane = cuda.threadIdx.x % 32
        warp = cuda.threadIdx.x // 32
        qbase = leaf_bf_ptr[leaf] + j0
        # the shell of every function of the tile (lane = function); a run starts where the shell changes
        sl = -1
        if lane < nfun:
            sl = bf_shell[leaf_bf[qbase + lane]]
        sp = cuda.shfl_up_sync(0xffffffff, sl, 1)
        starts = cuda.ballot_sync(0xffffffff, lane < nfun and (lane == 0 or sl != sp))
        # runs of the tile, lane = point
        kk = k0 + lane
        live = kk < npts
        g = 0
        if live:
            g = leaf_lo[leaf] + kk
        m = numba.int64(starts) & 0xFFFFFFFF     # the 32 lanes' bits only (a set bit 31 must not sign-extend)
        r = 0
        while m != 0:
            f0 = cuda.ffs(m) - 1
            m = m & (m - 1)
            f1 = nfun
            if m != 0:
                f1 = cuda.ffs(m) - 1
            if r % NW == warp:
                i0 = leaf_bf[qbase + f0]
                s = bf_shell[i0]
                inside = False
                dx = zero
                dy = zero
                dz = zero
                r2 = zero
                if live:
                    ddx, ddy, ddz, dr2, ins = dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g,
                                                   qbase + f0, s)
                    dx = T(ddx)
                    dy = T(ddy)
                    dz = T(ddz)
                    r2 = T(dr2)
                    inside = ins
                if inside:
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
                        buf[0, f, lane] = cr * (P * R)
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
                            buf[1, f, lane] = cr * (Px * R - two * dx * P * R2)
                            buf[2, f, lane] = cr * (Py * R - two * dy * P * R2)
                            buf[3, f, lane] = cr * (Pz * R - two * dz * P * R2)
                else:
                    for f in range(f0, f1):
                        for d in range(ND):
                            buf[d, f, lane] = zero
            r += 1
        cuda.syncthreads()
        # the tile out, lane = function: consecutive addresses (zero in the padding)
        jj = j0 + lane
        if jj < npad:
            stride = kpad * npad
            base = ND * c_off[b] + jj
            for pp in range(warp, 32, NW):
                k = k0 + pp
                if k < kpad:
                    for d in range(ND):
                        v = zero
                        if lane < nfun:
                            v = buf[d, lane, pp]
                        out[base + d * stride + k * npad] = v
    return kernel


def _make_bm_from_ao_kernel(T, FAM):
    """Pass 2 from the basis functions of pass 1 (those of the chunk, or the AO cache): ``Bm = f0 chi +
    fx d_x chi + fy d_y chi + fz d_z chi`` (and ``gt d_c chi`` for a meta-GGA) from ``ao`` (``nd`` components,
    the layout of the AO kernel), ``nda`` components out, so that the potential matrix of a leaf is
    ``chi^T Bm`` summed over the components (the values themselves are the other GEMM operand). ``fac[5, n]``
    holds ``f0 = w vrho / 2, (fx, fy, fz) = 2 w vsigma grad rho, gt = w vtau / 4`` at the points of the chunk,
    ``leaf_lo`` their chunk offsets. Tiles as in the AO kernel; ``FAM`` is a compile-time constant of the
    variant (``bm_from_ao_kernel[(dtype, fam)]``), the ``fam`` argument is ignored."""
    zero = T(0.0)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(ao, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo, leaf_k, leaf_nbf, nd, fam, nda,
               fac, Bm):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        t = tile - tile_ptr[b]
        kpad = c_kpad[b]
        npad = c_npad[b]
        ntj = (npad + 31) // 32
        kt = t // ntj
        kk = kt * 4 + cuda.threadIdx.y
        j = (t - kt * ntj) * 32 + cuda.threadIdx.x
        if j >= npad or kk >= kpad:
            return
        leaf = c_leaves[b]
        off = c_off[b]
        stride = kpad * npad
        dst = nda * off + kk * npad + j
        if j >= leaf_nbf[leaf] or kk >= leaf_k[leaf]:
            for d in range(nda):
                Bm[dst + d * stride] = zero
            return
        src = nd * off + kk * npad + j
        g = leaf_lo[leaf] + kk
        v = ao[src]
        if FAM == 1:
            Bm[dst] = fac[0, g] * v
        else:
            Bm[dst] = (fac[0, g] * v + fac[1, g] * ao[src + stride] + fac[2, g] * ao[src + 2 * stride]
                       + fac[3, g] * ao[src + 3 * stride])
            if FAM == 4:
                gt = fac[4, g]
                Bm[dst + stride] = gt * ao[src + stride]
                Bm[dst + 2 * stride] = gt * ao[src + 2 * stride]
                Bm[dst + 3 * stride] = gt * ao[src + 3 * stride]
    return kernel


def _make_gather_kernel(T):
    zero = T(0.0)

    @cuda.jit(cache=True)
    def kernel(D, tile_leaf, tile_ptr, c_leaves, c_npad, c_offnn, leaf_bf_ptr, leaf_bf, leaf_nbf, out):
        """``out[leaf block][i, j] = D[bf_i, bf_j]`` for the functions of every leaf of the chunk (zero in the
        padding). Block = (32 columns, 8 rows) of one leaf."""
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        t = tile - tile_ptr[b]
        npad = c_npad[b]
        ntj = (npad + 31) // 32
        it = t // ntj
        i = it * 8 + cuda.threadIdx.y
        j = (t - it * ntj) * 32 + cuda.threadIdx.x
        if i >= npad or j >= npad:
            return
        leaf = c_leaves[b]
        n = leaf_nbf[leaf]
        idx = c_offnn[b] + i * npad + j
        if i < n and j < n:
            p = leaf_bf_ptr[leaf]
            out[idx] = D[leaf_bf[p + i], leaf_bf[p + j]]
        else:
            out[idx] = zero
    return kernel


def _make_density_kernel(T, FAM):
    """Density (and its gradient, tau) at the points of a chunk, one warp per point (block = 4 points of one
    leaf): ``rho = sum_j F chi_j``, ``grad rho = 2 sum_j F d chi_j``, ``tau = 1/2 sum_c sum_j d_c chi_j H_c``
    with ``F = chi D`` and ``H_c = d_c chi D``. Each lane sums its functions in the precision of the inputs,
    the lanes are combined in double precision; the results go to the plan-order arrays ``rho``,
    ``grad[3, N]`` and ``tau`` at ``leaf_lo[leaf] + k`` (plan offsets, or those of the chunk's own point
    order). ``FAM`` (a compile-time constant of the variant, ``density_kernel[(dtype, fam)]``; the ``fam``
    argument is ignored): 1 density only, 2 also its gradient, 4 also tau; ``nd`` is the number of components
    of ``ao``."""
    zero = T(0.0)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(F, ao, H, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo, leaf_k, leaf_nbf, nd, fam,
               rho, grad, tau):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        kk = (tile - tile_ptr[b]) * 4 + cuda.threadIdx.x // 32
        lane = cuda.threadIdx.x % 32
        leaf = c_leaves[b]
        if kk >= leaf_k[leaf]:
            return
        n = leaf_nbf[leaf]
        npad = c_npad[b]
        stride = c_kpad[b] * npad
        off = c_off[b]
        rowF = off + kk * npad
        rowA = nd * off + kk * npad
        rowH = 3 * off + kk * npad
        a0 = zero
        ax = zero
        ay = zero
        az = zero
        at = zero
        for j in range(lane, n, 32):
            f = F[rowF + j]
            a0 += f * ao[rowA + j]
            if FAM >= 2:
                ax += f * ao[rowA + stride + j]
                ay += f * ao[rowA + 2 * stride + j]
                az += f * ao[rowA + 3 * stride + j]
            if FAM == 4:
                at += (ao[rowA + stride + j] * H[rowH + j] + ao[rowA + 2 * stride + j] * H[rowH + stride + j]
                       + ao[rowA + 3 * stride + j] * H[rowH + 2 * stride + j])
        s0 = numba.float64(a0)
        sx = numba.float64(ax)
        sy = numba.float64(ay)
        sz = numba.float64(az)
        st = numba.float64(at)
        o = 16
        while o > 0:
            s0 += cuda.shfl_down_sync(0xffffffff, s0, o)
            if FAM >= 2:
                sx += cuda.shfl_down_sync(0xffffffff, sx, o)
                sy += cuda.shfl_down_sync(0xffffffff, sy, o)
                sz += cuda.shfl_down_sync(0xffffffff, sz, o)
            if FAM == 4:
                st += cuda.shfl_down_sync(0xffffffff, st, o)
            o //= 2
        if lane == 0:
            g = leaf_lo[leaf] + kk
            rho[g] = s0
            if FAM >= 2:
                grad[0, g] = 2.0 * sx
                grad[1, g] = 2.0 * sy
                grad[2, g] = 2.0 * sz
            if FAM == 4:
                tau[g] = 0.5 * st
    return kernel


def _make_density_fused_kernel(T):
    """Density and its gradient (GGA) at the points of a chunk from ``F = chi D`` alone: one warp per point
    (block = 4 points of one leaf), every lane evaluating the values and gradients of its functions at the
    point itself (the arithmetic of the AO kernel, so the values are those the GEMM used) instead of reading
    them back, ``rho = sum_j F chi_j`` and ``grad rho = 2 sum_j F d chi_j``. Pass 1 then only stores the
    values (the GEMM operand), a quarter of the AO arrays of a GGA."""
    zero = T(0.0)
    two = T(2.0)
    ipow = _ipow_factory(T)
    dist = _distance_factory(T)
    expcut = T(_EXP_CUTOFF)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(F, coords, rel_pts, rel_bf, rcut2_f32, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo,
               leaf_k, leaf_bf_ptr, leaf_bf, leaf_nbf, bf_shell, sh_coords, sh_rcut2, sh_nprim, sh_expnts, bf_lmn,
               bf_coef, rho, grad):
        tile = cuda.blockIdx.x
        b = tile_leaf[tile]
        kk = (tile - tile_ptr[b]) * 4 + cuda.threadIdx.x // 32
        lane = cuda.threadIdx.x % 32
        leaf = c_leaves[b]
        if kk >= leaf_k[leaf]:
            return
        n = leaf_nbf[leaf]
        npad = c_npad[b]
        rowF = c_off[b] + kk * npad
        g = leaf_lo[leaf] + kk
        p0 = leaf_bf_ptr[leaf]
        a0 = zero
        ax = zero
        ay = zero
        az = zero
        for j in range(lane, n, 32):
            q = p0 + j
            i = leaf_bf[q]
            s = bf_shell[i]
            ddx, ddy, ddz, dr2, inside = dist(coords, rel_pts, rel_bf, sh_coords, sh_rcut2, rcut2_f32, g, q, s)
            if not inside:
                continue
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
                    cpv = bf_coef[i, p] * math.exp(-tt)
                    R += cpv
                    R2 += a * cpv
            l = bf_lmn[i, 0]
            m = bf_lmn[i, 1]
            nn = bf_lmn[i, 2]
            xl = ipow(dx, l)
            ym = ipow(dy, m)
            zn = ipow(dz, nn)
            P = xl * ym * zn
            Px = zero
            Py = zero
            Pz = zero
            if l > 0:
                Px = T(l) * ipow(dx, l - 1) * ym * zn
            if m > 0:
                Py = T(m) * xl * ipow(dy, m - 1) * zn
            if nn > 0:
                Pz = T(nn) * xl * ym * ipow(dz, nn - 1)
            f = F[rowF + j]
            a0 += f * (P * R)
            ax += f * (Px * R - two * dx * P * R2)
            ay += f * (Py * R - two * dy * P * R2)
            az += f * (Pz * R - two * dz * P * R2)
        s0 = numba.float64(a0)
        sx = numba.float64(ax)
        sy = numba.float64(ay)
        sz = numba.float64(az)
        o = 16
        while o > 0:
            s0 += cuda.shfl_down_sync(0xffffffff, s0, o)
            sx += cuda.shfl_down_sync(0xffffffff, sx, o)
            sy += cuda.shfl_down_sync(0xffffffff, sy, o)
            sz += cuda.shfl_down_sync(0xffffffff, sz, o)
            o //= 2
        if lane == 0:
            rho[g] = s0
            grad[0, g] = 2.0 * sx
            grad[1, g] = 2.0 * sy
            grad[2, g] = 2.0 * sz
    return kernel


@cuda.jit(cache=True)
def scatter_upper_kernel(M, tile_leaf, tile_ptr, c_leaves, c_npad, c_offnn, leaf_bf_ptr, leaf_bf, leaf_nbf, V):
    """``V[bf_i, bf_j] += M[i, j] + M[j, i]`` for ``i <= j`` and every leaf of the chunk (a leaf's functions are
    in increasing order, so this fills the upper triangle of ``V``; the full matrix is ``V + V^T - diag(V)``).
    Tiles as in the gather kernel."""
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
        val = numba.float64(M[base + i * npad + j]) + numba.float64(M[base + j * npad + i])
        cuda.atomic.add(V, (leaf_bf[p + i], leaf_bf[p + j]), val)


# ---------------------------------------------------------------------------------------------------
# nuclear gradient (double precision)
# ---------------------------------------------------------------------------------------------------
@cuda.jit(fastmath=True, cache=True)
def grad_leaf_kernel(ao, F, WD, H, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo, leaf_k, leaf_nbf,
                     leaf_bf_ptr, leaf_bf, nd, fam, cr, cg, ct, dexc):
    """Per-function gradient of the leaves of a chunk, thread = function ``j`` of a leaf (block = 128 functions
    of one leaf), looping over the leaf's points; adds ``dexc[d, bf_j]`` (``dExc/dR_{A,d} = -2 sum_{mu in A}
    dexc[d, mu]``, see :func:`pyfock.Integrals.eval_xc_grad_2`).

    ``ao`` holds ``nd`` components: values and gradients (4, an LDA) or also second derivatives (10).
    ``F = chi D``, ``WD = W D`` with ``W = cr chi + cg . grad chi`` (GGA and meta-GGA), ``H`` the three
    ``d_c chi D`` (meta-GGA). ``cr``, ``cg[3, N]``, ``ct`` are the plan-order cotangents ``w vrho``,
    ``2 w vsigma grad rho`` and ``w vtau``."""
    tile = cuda.blockIdx.x
    b = tile_leaf[tile]
    j = (tile - tile_ptr[b]) * 128 + cuda.threadIdx.x
    leaf = c_leaves[b]
    n = leaf_nbf[leaf]
    if j >= n:
        return
    k = leaf_k[leaf]
    lo = leaf_lo[leaf]
    npad = c_npad[b]
    stride = c_kpad[b] * npad
    off = c_off[b]
    r0 = 0.0
    r1 = 0.0
    r2 = 0.0
    for kk in range(k):
        g = lo + kk
        f = F[off + kk * npad + j]
        a = nd * off + kk * npad + j
        if fam == 1:
            fd = cr[g] * f
            r0 += ao[a + stride] * fd
            r1 += ao[a + 2 * stride] * fd
            r2 += ao[a + 3 * stride] * fd
        else:
            wd = WD[off + kk * npad + j]
            cx = cg[0, g]
            cy = cg[1, g]
            cz = cg[2, g]
            hxx = ao[a + 4 * stride]
            hxy = ao[a + 5 * stride]
            hxz = ao[a + 6 * stride]
            hyy = ao[a + 7 * stride]
            hyz = ao[a + 8 * stride]
            hzz = ao[a + 9 * stride]
            r0 += ao[a + stride] * wd + (cx * hxx + cy * hxy + cz * hxz) * f
            r1 += ao[a + 2 * stride] * wd + (cx * hxy + cy * hyy + cz * hyz) * f
            r2 += ao[a + 3 * stride] * wd + (cx * hxz + cy * hyz + cz * hzz) * f
            if fam == 4:
                gt = 0.5 * ct[g]
                h = 3 * off + kk * npad + j
                hx = gt * H[h]
                hy = gt * H[h + stride]
                hz = gt * H[h + 2 * stride]
                r0 += hxx * hx + hxy * hy + hxz * hz
                r1 += hxy * hx + hyy * hy + hyz * hz
                r2 += hxz * hx + hyz * hy + hzz * hz
    mu = leaf_bf[leaf_bf_ptr[leaf] + j]
    cuda.atomic.add(dexc, (0, mu), r0)
    cuda.atomic.add(dexc, (1, mu), r1)
    cuda.atomic.add(dexc, (2, mu), r2)


@cuda.jit(fastmath=True, cache=True)
def translation_kernel(ao, F, H, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_lo, leaf_k, leaf_nbf,
                       nd, fam, cg, ct, trans):
    """Grid response, the part from the points of an atom moving with it (GGA and meta-GGA; the LDA part
    ``cr grad rho`` is added by the driver): one warp per point (block = 4 points of one leaf),
    ``trans[b, g] = sum_a cg_a 2 sum_j (d_a d_b chi F + d_a chi H_b) + ct sum_c sum_j d_b d_c chi H_c``."""
    tile = cuda.blockIdx.x
    b = tile_leaf[tile]
    kk = (tile - tile_ptr[b]) * 4 + cuda.threadIdx.x // 32
    lane = cuda.threadIdx.x % 32
    leaf = c_leaves[b]
    if kk >= leaf_k[leaf]:
        return
    n = leaf_nbf[leaf]
    npad = c_npad[b]
    stride = c_kpad[b] * npad
    off = c_off[b]
    rowF = off + kk * npad
    rowA = nd * off + kk * npad
    rowH = 3 * off + kk * npad
    # s_ab = sum_j (d_a d_b chi) F + (d_a chi) H_b,  t_b = sum_c sum_j (d_b d_c chi) H_c
    sxx = 0.0
    sxy = 0.0
    sxz = 0.0
    syx = 0.0
    syy = 0.0
    syz = 0.0
    szx = 0.0
    szy = 0.0
    szz = 0.0
    tx = 0.0
    ty = 0.0
    tz = 0.0
    for j in range(lane, n, 32):
        f = F[rowF + j]
        gx = ao[rowA + stride + j]
        gy = ao[rowA + 2 * stride + j]
        gz = ao[rowA + 3 * stride + j]
        hxx = ao[rowA + 4 * stride + j]
        hxy = ao[rowA + 5 * stride + j]
        hxz = ao[rowA + 6 * stride + j]
        hyy = ao[rowA + 7 * stride + j]
        hyz = ao[rowA + 8 * stride + j]
        hzz = ao[rowA + 9 * stride + j]
        Hx = H[rowH + j]
        Hy = H[rowH + stride + j]
        Hz = H[rowH + 2 * stride + j]
        sxx += hxx * f + gx * Hx
        sxy += hxy * f + gx * Hy
        sxz += hxz * f + gx * Hz
        syx += hxy * f + gy * Hx
        syy += hyy * f + gy * Hy
        syz += hyz * f + gy * Hz
        szx += hxz * f + gz * Hx
        szy += hyz * f + gz * Hy
        szz += hzz * f + gz * Hz
        if fam == 4:
            tx += hxx * Hx + hxy * Hy + hxz * Hz
            ty += hxy * Hx + hyy * Hy + hyz * Hz
            tz += hxz * Hx + hyz * Hy + hzz * Hz
    o = 16
    while o > 0:
        sxx += cuda.shfl_down_sync(0xffffffff, sxx, o)
        sxy += cuda.shfl_down_sync(0xffffffff, sxy, o)
        sxz += cuda.shfl_down_sync(0xffffffff, sxz, o)
        syx += cuda.shfl_down_sync(0xffffffff, syx, o)
        syy += cuda.shfl_down_sync(0xffffffff, syy, o)
        syz += cuda.shfl_down_sync(0xffffffff, syz, o)
        szx += cuda.shfl_down_sync(0xffffffff, szx, o)
        szy += cuda.shfl_down_sync(0xffffffff, szy, o)
        szz += cuda.shfl_down_sync(0xffffffff, szz, o)
        if fam == 4:
            tx += cuda.shfl_down_sync(0xffffffff, tx, o)
            ty += cuda.shfl_down_sync(0xffffffff, ty, o)
            tz += cuda.shfl_down_sync(0xffffffff, tz, o)
        o //= 2
    if lane == 0:
        g = leaf_lo[leaf] + kk
        cx = cg[0, g]
        cy = cg[1, g]
        cz = cg[2, g]
        bx = 2.0 * (cx * sxx + cy * syx + cz * szx)
        by = 2.0 * (cx * sxy + cy * syy + cz * szy)
        bz = 2.0 * (cx * sxz + cy * syz + cz * szz)
        if fam == 4:
            c = ct[g]
            bx += c * tx
            by += c * ty
            bz += c * tz
        trans[0, g] = bx
        trans[1, g] = by
        trans[2, g] = bz


# ---------------------------------------------------------------------------------------------------
# the kernels by precision of the AO arrays (the compiled code is cached per argument types)
# ---------------------------------------------------------------------------------------------------
_F64 = np.dtype(np.float64)
_F32 = np.dtype(np.float32)
_TYPES = ((_F64, numba.float64), (_F32, numba.float32))
# variants: (dtype, nd, wmode) and (dtype, fam); each is compiled at its first launch
ao_kernel = {(dt, nd, wm): _make_ao_kernel(nt, nd, wm) for dt, nt in _TYPES for nd in (1, 4, 10) for wm in (0, 1)}
ao_shell_kernel = {(dt, nd): _make_ao_shell_kernel(nt, nd, AO2_WARPS[dt]) for dt, nt in _TYPES for nd in (1, 4)}
gather_dmat_kernel = {_F64: _make_gather_kernel(numba.float64), _F32: _make_gather_kernel(numba.float32)}
bm_from_ao_kernel = {(dt, fam): _make_bm_from_ao_kernel(nt, fam) for dt, nt in _TYPES for fam in (1, 2, 4)}
density_kernel = {(dt, fam): _make_density_kernel(nt, fam) for dt, nt in _TYPES for fam in (1, 2, 4)}
density_fused_kernel = {_F64: _make_density_fused_kernel(numba.float64),
                        _F32: _make_density_fused_kernel(numba.float32)}
