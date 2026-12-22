"""
Overlap, kinetic energy and electrostatic potential between subsystems on the GPU.

The counterpart of :mod:`pyfock.Integrals.intersubsystem_matrix` with the same method, thresholds and result (see
there): the potential of the fitted density and of the nuclei is expanded about the centre of every product of two
primitive Gaussians, with the atoms nearby as Hermite Gaussians and the others through the local expansion of the
box that contains the product.

On the device

* the significant products of primitives are listed on the host and sorted by their total angular momentum and
  box, and every product is evaluated by one warp;
* the auxiliary primitives of a box are listed by angular momentum: first those of the near atoms, then those whose
  overlap with a product may matter (the short-range correction of a point multipole), sorted by the largest
  exponent of a product that reaches them. The lanes of the warp stride over a list, so that they evaluate integrals
  of the same type, and a list ends at the first primitive out of reach;
* the lanes share the recurrence of the solid harmonics, the translation of the local expansion, and the pairs of
  Cartesian components of the two shells;
* the local expansions of the boxes are evaluated with one block per box, the threads over the atoms.
"""
import functools
import math
from timeit import default_timer as timer

import numba
import numpy as np
from numba import cuda, float64, njit, prange

try:
    import cupy as cp
except ImportError:
    cp = None

from .coulomb_metric_sparse_cupy import _fixed_width_table
from .intersubsystem_matrix import (BOYS_DT, BOYS_TAYLOR, T_ASYM, _HermiteTables, _primitive_weight, _Shells,
                                    _translation_table)
from .multipole_helpers_cuda import irregular_harmonics, regular_harmonics_warp

__all__ = ['add_intersubsystem_matrices_cupy']

PI = math.pi
_NB = dict(cache=True, fastmath=True, nogil=True, error_model='numpy', boundscheck=False)
_FAR = 1e30                # "every exponent" (fast-math kernels have no infinity)
SHARED_BYTES = 40 * 1024   # shared memory of a block of the product kernel at most


# ---------------------------------------------------------------------------------------
# Lists on the host
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def _products(fill, pair_I, pair_J, sh_cen, sh_l, sh_nprim, sh_exp, sh_cmax, cut_overlap, cut_potential, lo, h, dims,
              box_id, ptr, prod, logw):
    """
    The products of primitives of the pairs with an overlap above ``cut_overlap``: their number in
    ``ptr[x + 1]`` (first pass), then the rows ``(I, J, i, j, box)`` of ``prod`` and the logarithm of the
    overlap estimate. ``box`` is -1 below ``cut_potential`` (overlap and kinetic energy only).
    """
    for x in prange(pair_I.shape[0]):
        I = pair_I[x]
        J = pair_J[x]
        dx = sh_cen[I, 0] - sh_cen[J, 0]
        dy = sh_cen[I, 1] - sh_cen[J, 1]
        dz = sh_cen[I, 2] - sh_cen[J, 2]
        r2 = dx * dx + dy * dy + dz * dz
        n = ptr[x] if fill else 0
        for i in range(sh_nprim[I]):
            a = sh_exp[I, i]
            for j in range(sh_nprim[J]):
                b = sh_exp[J, j]
                w = _primitive_weight(a, b, r2, sh_cmax[I, i], sh_cmax[J, j], sh_l[I], sh_l[J])
                if w <= cut_overlap:
                    continue
                if fill:
                    box = -1
                    if w > cut_potential:
                        p = a + b
                        ix = int(((a * sh_cen[I, 0] + b * sh_cen[J, 0]) / p - lo[0]) / h)
                        iy = int(((a * sh_cen[I, 1] + b * sh_cen[J, 1]) / p - lo[1]) / h)
                        iz = int(((a * sh_cen[I, 2] + b * sh_cen[J, 2]) / p - lo[2]) / h)
                        box = box_id[(ix * dims[1] + iy) * dims[2] + iz]
                    prod[n, 0] = I
                    prod[n, 1] = J
                    prod[n, 2] = i
                    prod[n, 3] = j
                    prod[n, 4] = box
                    logw[n] = math.log(w)
                n += 1
        if not fill:
            ptr[x + 1] = n


@njit(parallel=True, **_NB)
def _box_lists(fill, cen, r_near, r_box, atom_xyz, atom_ptr, q_inv, q_l, q_log, p_min, tc_max, nl, ptr, lst, reach):
    """
    The auxiliary primitives of every box and angular momentum ``l``: their number in ``ptr[box * nl + l + 1]``
    (first pass), then the list with the largest exponent of a product in the box that they matter for:
    everything (``_FAR``) for the atoms within ``r_near``, which come first; the others by decreasing exponent.
    """
    nbox = cen.shape[0]
    nat = atom_xyz.shape[0]
    for b in prange(nbox):
        n = np.zeros(nl, dtype=np.int64)
        if fill:
            for l in range(nl):
                n[l] = ptr[b * nl + l]
        for near in (True, False):
            for A in range(nat):
                dx = cen[b, 0] - atom_xyz[A, 0]
                dy = cen[b, 1] - atom_xyz[A, 1]
                dz = cen[b, 2] - atom_xyz[A, 2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if (d < r_near) != near:
                    continue
                r2 = max(d - r_box, 0.0) ** 2
                for q in range(atom_ptr[A], atom_ptr[A + 1]):
                    top = _FAR
                    if not near:
                        # rho R^2 < tc with rho = p / (1 + p / q)
                        tc = tc_max + q_log[q]
                        if tc <= 0.0:
                            continue
                        v = r2 / tc - q_inv[q]
                        if v > 1.0 / _FAR:
                            top = 1.0 / v
                        if top < p_min:
                            continue
                    l = q_l[q]
                    if fill:
                        lst[n[l]] = q
                        reach[n[l]] = top if near or top < 0.5 * _FAR else 0.5 * _FAR
                    n[l] += 1
        if fill:
            for l in range(nl):
                s = ptr[b * nl + l]
                e = ptr[b * nl + l + 1]
                order = np.argsort(-reach[s:e], kind='mergesort')
                reach[s:e] = reach[s:e][order]
                lst[s:e] = lst[s:e][order]
        else:
            for l in range(nl):
                ptr[b * nl + l + 1] = n[l]


# ---------------------------------------------------------------------------------------
# Local expansions of the boxes
# ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _local_kernel(lmax, l_small):
    """Local expansions up to ``lmax`` about the box centres of the point multipoles (up to ``l_small``) of the
    atoms beyond ``r_near``; the order is lowered for distant atoms as in the CPU routine."""
    n_irr = (lmax + l_small + 1) ** 2
    n_big = (lmax + 1) ** 2

    @cuda.jit(cache=True)
    def kernel(cen, r_near, r_box, atom_xyz, atom_l, moments, npidx, tab_LM, tab_coef, log_eps, local):
        b = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        lane = tid % 32
        IR = cuda.local.array(n_irr, float64)
        acc = cuda.local.array(n_big, float64)
        for jk in range(n_big):
            acc[jk] = 0.0
        for A in range(tid, atom_xyz.shape[0], cuda.blockDim.x):
            dx = cen[b, 0] - atom_xyz[A, 0]
            dy = cen[b, 1] - atom_xyz[A, 1]
            dz = cen[b, 2] - atom_xyz[A, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < r_near:
                continue
            lA = atom_l[A]
            le = int(log_eps / math.log(r_box / d)) + 1
            if le > lmax:
                le = lmax
            irregular_harmonics(dx, dy, dz, le + lA, IR, 0)
            for lm in range((lA + 1) * (lA + 1)):
                s = moments[A, lm]
                if s == 0.0:
                    continue
                base = lm * n_big
                sign = 1.0
                for j in range(le + 1):
                    f = s * sign
                    for jk in range(j * j, (j + 1) * (j + 1)):
                        p = base + jk
                        acc[jk] += f * (tab_coef[p] * IR[tab_LM[p]] + tab_coef[npidx + p] * IR[tab_LM[npidx + p]])
                    sign = -sign
        for jk in range(n_big):
            v = acc[jk]
            for shift in (16, 8, 4, 2, 1):
                v += cuda.shfl_down_sync(0xffffffff, v, shift)
            if lane == 0:
                cuda.atomic.add(local, (b, jk), v)
    return kernel


# ---------------------------------------------------------------------------------------
# Products of primitives
# ---------------------------------------------------------------------------------------
@cuda.jit(device=True, inline=True, cache=True)
def _hermite_product(h, PA, PB, la, lb, sh, base, nj, nt):
    """``E[i, j, t]`` of :func:`pyfock.Integrals.intersubsystem_matrix._hermite_product` in shared memory at
    ``base + (i * nj + j) * nt + t``."""
    for i in range(la + 1):
        for j in range(lb + 1):
            o = base + (i * nj + j) * nt
            if i == 0 and j == 0:
                sh[o] = 1.0
                continue
            if j == 0:
                x = PA
                o1 = o - nj * nt
                n = i - 1
            else:
                x = PB
                o1 = o - nt
                n = i + j - 1
            for t in range(n + 2):
                s = 0.0
                if t > 0:
                    s += h * sh[o1 + t - 1]
                if t <= n:
                    s += x * sh[o1 + t]
                if t + 1 <= n:
                    s += (t + 1) * sh[o1 + t + 1]
                sh[o + t] = s


@functools.lru_cache(maxsize=None)
def _product_kernel(L, LK):
    """Overlap, kinetic energy and potential of the products with the total angular momentum ``L``, for
    auxiliary primitives up to ``LK``."""
    M = L + LK
    NR = (M + 1) * (M + 2) * (M + 3) // 6
    NB = (L + 1) * (L + 2) * (L + 3) // 6
    NK = sum((n + 1) * (n + 2) // 2 for n in range(LK, -1, -2))
    NM = M + 1
    NT = L + 3
    ND = (L + 1) * (L + 1)

    @cuda.jit(fastmath=True, cache=True)
    def kernel(first, last, words, prod, logw, sh_cen, sh_l, sh_off, sh_nbf, sh_exp, bf_coef, bf_lmn, atom_xyz, q_inv,
               q_l, q_h, q_log, q_atom, h_, cen, lst_ptr, lst, reach, local, log_thr, lmax, n_big, npidx, tab_LM,
               tab_coef, tab, nT, ncol, off, tuv, rec, par_off, sum_idx, D_reg, S, F):
        lane = cuda.threadIdx.x % 32
        warp = cuda.threadIdx.x // 32
        x_ = first + cuda.blockIdx.x * (cuda.blockDim.x // 32) + warp
        if x_ >= last:
            return
        sh = cuda.shared.array(0, float64)
        I = prod[x_, 0]
        J = prod[x_, 1]
        i_ = prod[x_, 2]
        j_ = prod[x_, 3]
        box = prod[x_, 4]
        la = sh_l[I]
        lb = sh_l[J]
        nj = lb + 3
        ne = (la + 1) * nj * NT
        SE = warp * words                     # E coefficients of the three directions
        SV = SE + 3 * ne                      # Hermite potential
        SR = SV + NB                          # regular harmonics
        SL = SR + n_big                       # local expansion about the centre of the product
        a = sh_exp[I, i_]
        b = sh_exp[J, j_]
        p = a + b
        ip = 1.0 / p
        Ax = sh_cen[I, 0]
        Ay = sh_cen[I, 1]
        Az = sh_cen[I, 2]
        Bx = sh_cen[J, 0]
        By = sh_cen[J, 1]
        Bz = sh_cen[J, 2]
        r2 = (Ax - Bx) * (Ax - Bx) + (Ay - By) * (Ay - By) + (Az - Bz) * (Az - Bz)
        kab = math.exp(-a * b * ip * r2)
        Px = (a * Ax + b * Bx) * ip
        Py = (a * Ay + b * By) * ip
        Pz = (a * Az + b * Bz) * ip
        if lane < 3:
            PA = Px - Ax
            PB = Px - Bx
            if lane == 1:
                PA = Py - Ay
                PB = Py - By
            elif lane == 2:
                PA = Pz - Az
                PB = Pz - Bz
            _hermite_product(0.5 * ip, PA, PB, la, lb + 2, sh, SE + lane * ne, nj, NT)
        ov = (PI * ip) * math.sqrt(PI * ip)
        if box >= 0:
            V = cuda.local.array(NB, float64)
            fm = cuda.local.array(NM, float64)
            R = cuda.local.array(NR, float64)
            Hk = cuda.local.array(NK, float64)
            for e in range(NB):
                V[e] = 0.0
            tc0 = logw[x_] - log_thr
            for l in range(LK + 1):
                m_top = L + l
                k0 = par_off[l]
                nk = par_off[l + 1] - k0
                for y in range(lst_ptr[box * (LK + 1) + l] + lane, lst_ptr[box * (LK + 1) + l + 1], 32):
                    top = reach[y]
                    if top < p:
                        break
                    near = top > 0.75 * _FAR
                    q = lst[y]
                    A = q_atom[q]
                    dx = Px - atom_xyz[A, 0]
                    dy = Py - atom_xyz[A, 1]
                    dz = Pz - atom_xyz[A, 2]
                    s2 = 1.0 / (1.0 + p * q_inv[q])
                    rho = p * s2
                    T = rho * (dx * dx + dy * dy + dz * dz)
                    if not near and T > tc0 + q_log[q]:
                        continue
                    # ---- (-2 rho)^m F_m(T), without the asymptotic form for the point multipoles beyond the near range
                    f = 2.0 * PI * ip * math.sqrt(s2)
                    if l == 0:
                        f *= h_[q_h[q]]
                    else:
                        o = q_h[q]
                        for k in range(nk):
                            Hk[k] = h_[o + k]
                        if l % 2 == 1:
                            f = -f
                    if T <= T_ASYM:
                        i = int(T / BOYS_DT + 0.5)
                        if i > nT - 1:
                            i = nT - 1
                        d = i * BOYS_DT - T
                        o = i * ncol
                        v = tab[o + m_top + BOYS_TAYLOR]
                        for k in range(BOYS_TAYLOR - 1, -1, -1):
                            v = tab[o + m_top + k] + d * v / (k + 1)
                        fm[m_top] = v
                        ex = tab[o + ncol - 1] * (1.0 + d * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d * (
                            1.0 / 120.0 + d * (1.0 / 720.0 + d / 5040.0)))))))
                        for m in range(m_top, 0, -1):
                            v = (2.0 * T * v + ex) / (2 * m - 1)
                            fm[m - 1] = v
                    if T > T_ASYM or not near:
                        ts = T
                        if ts < 1e-2:
                            ts = 1e-2
                        i2t = 0.5 / ts
                        asy = 0.5 * math.sqrt(PI / ts)
                        for m in range(m_top + 1):
                            if near:
                                fm[m] = asy
                            elif T > T_ASYM:
                                fm[m] = 0.0
                            else:
                                fm[m] -= asy
                            asy *= (2 * m + 1) * i2t
                    for m in range(m_top + 1):
                        fm[m] *= f
                        f *= -2.0 * rho
                    # ---- the Hermite Coulomb integrals (recurrence of McMurchie and Davidson, in place)
                    R[0] = fm[m_top]
                    for m in range(m_top - 1, -1, -1):
                        for e in range(off[m_top - m + 1] - 1, 0, -1):
                            r = rec[e]
                            d_ = r & 3
                            x = dx if d_ == 0 else (dy if d_ == 1 else dz)
                            c = r >> 22
                            v = x * R[(r >> 2) & 1023]
                            if c != 0:
                                v += c * R[(r >> 12) & 1023]
                            R[e] = v
                        R[0] = fm[m]
                    if l == 0:
                        for e in range(NB):
                            V[e] += R[e]
                    else:
                        for e in range(NB):
                            v = 0.0
                            for k in range(nk):
                                v += Hk[k] * R[sum_idx[e, k0 + k]]
                            V[e] += v
            for e in range(NB):
                v = V[e]
                for shift in (16, 8, 4, 2, 1):
                    v += cuda.shfl_down_sync(0xffffffff, v, shift)
                if lane == 0:
                    sh[SV + e] = v
            # ---- point multipoles beyond the near range
            regular_harmonics_warp(Px - cen[box, 0], Py - cen[box, 1], Pz - cen[box, 2], lmax, sh, SR, lane)
            for j in range(L + 1):
                nl = (lmax - j + 1) * (lmax - j + 1)
                for jk in range(j * j, (j + 1) * (j + 1)):
                    v = 0.0
                    for lm in range(lane, nl, 32):
                        o = jk * n_big + lm
                        v += sh[SR + lm] * (tab_coef[o] * local[box, tab_LM[o]]
                                            + tab_coef[npidx + o] * local[box, tab_LM[npidx + o]])
                    for shift in (16, 8, 4, 2, 1):
                        v += cuda.shfl_down_sync(0xffffffff, v, shift)
                    if lane == 0:
                        sh[SL + jk] = v
            cuda.syncwarp()
            for e in range(lane, NB, 32):
                m = tuv[e, 0] + tuv[e, 1] + tuv[e, 2]
                v = 0.0
                for lm in range(m * m, (m + 1) * (m + 1)):
                    v += D_reg[e, lm] * sh[SL + lm]
                sh[SV + e] += ov * v
        cuda.syncwarp()
        # ---- the matrix elements, the pairs of Cartesian components over the lanes
        na = sh_nbf[I]
        nb = sh_nbf[J]
        SY = SE + ne
        SZ = SY + ne
        for ij in range(lane, na * nb, 32):
            i = ij // nb
            fi = sh_off[I] + i
            fj = sh_off[J] + ij - i * nb
            ax = bf_lmn[fi, 0]
            ay = bf_lmn[fi, 1]
            az = bf_lmn[fi, 2]
            bx = bf_lmn[fj, 0]
            by = bf_lmn[fj, 1]
            bz = bf_lmn[fj, 2]
            cij = kab * bf_coef[fi, i_] * bf_coef[fj, j_]
            ex_ = SE + (ax * nj + bx) * NT
            ey = SY + (ay * nj + by) * NT
            ez = SZ + (az * nj + bz) * NT
            sx = sh[ex_]
            sy = sh[ey]
            sz = sh[ez]
            tx = b * (2 * bx + 1) * sx - 2.0 * b * b * sh[ex_ + 2 * NT]
            if bx > 1:
                tx -= 0.5 * bx * (bx - 1) * sh[ex_ - 2 * NT]
            ty = b * (2 * by + 1) * sy - 2.0 * b * b * sh[ey + 2 * NT]
            if by > 1:
                ty -= 0.5 * by * (by - 1) * sh[ey - 2 * NT]
            tz = b * (2 * bz + 1) * sz - 2.0 * b * b * sh[ez + 2 * NT]
            if bz > 1:
                tz -= 0.5 * bz * (bz - 1) * sh[ez - 2 * NT]
            v = ov * (tx * sy * sz + sx * ty * sz + sx * sy * tz)
            if box >= 0:
                for e in range(NB):
                    t = tuv[e, 0]
                    u = tuv[e, 1]
                    z = tuv[e, 2]
                    if t <= ax + bx and u <= ay + by and z <= az + bz:
                        v += sh[ex_ + t] * sh[ey + u] * sh[ez + z] * sh[SV + e]
            cuda.atomic.add(S, (fi, fj), cij * ov * sx * sy * sz)
            cuda.atomic.add(F, (fi, fj), cij * v)
    return kernel, 3 * (L + 1) * (L + 3) * NT + NB + ND


def _nb(array):
    return cuda.as_cuda_array(array, sync=False)


def add_intersubsystem_matrices_cupy(basis, shell_groups, potential, S, F, ncores=1, threshold=1e-11,
                                     cut_overlap=1e-14, cut_potential=1e-11, box_size=2.0, separation=4.0, lmax=12,
                                     cp_stream=None, info=None):
    """
    :func:`pyfock.Integrals.intersubsystem_matrix.add_intersubsystem_matrices` on the GPU: ``S`` and ``F`` are
    CuPy arrays (float64); the elements ``i > j`` between different groups are added to both (``S`` zero
    there on entry). ``ncores`` threads make the lists on the host.
    """
    t0 = timer()
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    pot = potential
    sh = _Shells(basis, shell_groups, box_size)
    pair_I, pair_J, _cost, box_id, cen = sh.pairs(cut_overlap, cut_potential, nthreads)
    npairs = pair_I.shape[0]
    if npairs == 0:
        return
    args = (pair_I, pair_J, sh.cen, sh.l, sh.nprim, sh.exp, sh.cmax, float(cut_overlap), float(cut_potential), sh.lo,
            sh.h, sh.dims, box_id)
    ptr = np.zeros(npairs + 1, dtype=np.int64)
    _products(False, *args, ptr, np.zeros((0, 5), dtype=np.int32), np.zeros(0))
    ptr = np.cumsum(ptr)
    nprod = int(ptr[-1])
    prod = np.empty((nprod, 5), dtype=np.int32)
    logw = np.empty(nprod)
    _products(True, *args, ptr, prod, logw)
    t1 = timer()
    # ---- auxiliary primitives of the boxes
    nbox = cen.shape[0]
    r_box = 0.5 * math.sqrt(3.0) * sh.h
    r_near = float(separation) * r_box
    log_thr = math.log(float(threshold))
    LK = int(pot.lmax)
    nl = LK + 1
    largs = (cen, r_near, r_box, pot.coords, pot.atom_ptr, pot.q_inv, pot.q_l, pot.q_log, 2.0 * float(sh.amin.min()),
             float(logw.max()) - log_thr, nl)
    lst_ptr = np.zeros(nbox * nl + 1, dtype=np.int64)
    _box_lists(False, *largs, lst_ptr, np.zeros(0, dtype=np.int32), np.zeros(0))
    lst_ptr = np.cumsum(lst_ptr)
    lst = np.empty(int(lst_ptr[-1]), dtype=np.int32)
    reach = np.empty(int(lst_ptr[-1]))
    _box_lists(True, *largs, lst_ptr, lst, reach)
    t2 = timer()
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        i32 = np.int32
        n_big = (lmax + 1) ** 2
        npidx, tab_LM, tab_coef = _fixed_width_table(*_translation_table(max(LK, 2 * sh.lmax), int(lmax)))
        d = {k: cp.asarray(v) for k, v in dict(
            cen=cen, atom_xyz=pot.coords, atom_l=pot.atom_l.astype(i32), moments=pot.moments, tab_LM=tab_LM,
            tab_coef=tab_coef).items()}
        # ---- local expansions
        local = cp.zeros((nbox, n_big))
        if nbox:
            _local_kernel(int(lmax), LK)[nbox, 128, nb_stream](
                _nb(d['cen']), r_near, r_box, _nb(d['atom_xyz']), _nb(d['atom_l']), _nb(d['moments']), npidx,
                _nb(d['tab_LM']), _nb(d['tab_coef']), -(lmax + 1.0) * math.log(float(separation)), _nb(local))
        # ---- products by total angular momentum (those without a potential last) and box
        tb = _HermiteTables(sh.lmax, pot)
        rec = tb.rec
        packed = rec[:, 0] | (rec[:, 1] << 2) | (rec[:, 2] << 12) | (rec[:, 3] << 22)
        d.update({k: cp.asarray(v) for k, v in dict(
            prod=prod, logw=logw, sh_cen=sh.cen, sh_l=sh.l.astype(i32), sh_off=sh.off.astype(i32),
            sh_nbf=sh.nbf.astype(i32), sh_exp=sh.exp, bf_coef=sh.bf_coef, bf_lmn=sh.bf_lmn.astype(i32),
            q_inv=pot.q_inv, q_l=pot.q_l.astype(i32), q_h=pot.q_h.astype(i32), q_log=pot.q_log,
            q_atom=np.repeat(np.arange(pot.coords.shape[0], dtype=i32), np.diff(pot.atom_ptr)), h=pot.h,
            lst_ptr=lst_ptr.astype(np.int64), lst=lst, reach=reach, boys=tb.boys.ravel(), off=tb.off.astype(i32),
            tuv=tb.tuv.astype(i32), rec=packed.astype(i32), par_off=pot.par_off.astype(i32),
            sum_idx=tb.sum_idx.astype(i32), D_reg=tb.D_reg).items()})
        P = d['prod']
        Ls = d['sh_l'][P[:, 0]] + d['sh_l'][P[:, 1]]
        key = (Ls.astype(cp.int64) * 2 + (P[:, 4] < 0)) * (nbox + 1) + P[:, 4] + 1
        order = cp.argsort(key)
        d['prod'] = P[order]
        d['logw'] = d['logw'][order]
        count = np.concatenate(([0], np.cumsum(cp.asnumpy(cp.bincount(Ls, minlength=2 * sh.lmax + 1)))))
        del P, Ls, key, order
        for L in range(2 * sh.lmax + 1):
            first, last = int(count[L]), int(count[L + 1])
            if first == last:
                continue
            kernel, words = _product_kernel(L, LK)
            words += n_big
            nwarps = max(1, min(4, SHARED_BYTES // (8 * words)))
            nblocks = (last - first + nwarps - 1) // nwarps
            kernel[nblocks, 32 * nwarps, nb_stream, 8 * words * nwarps](
                first, last, words, _nb(d['prod']), _nb(d['logw']), _nb(d['sh_cen']), _nb(d['sh_l']), _nb(d['sh_off']),
                _nb(d['sh_nbf']), _nb(d['sh_exp']), _nb(d['bf_coef']), _nb(d['bf_lmn']), _nb(d['atom_xyz']),
                _nb(d['q_inv']), _nb(d['q_l']), _nb(d['q_h']), _nb(d['q_log']), _nb(d['q_atom']), _nb(d['h']),
                _nb(d['cen']), _nb(d['lst_ptr']), _nb(d['lst']), _nb(d['reach']), _nb(local), log_thr, int(lmax), n_big,
                npidx, _nb(d['tab_LM']), _nb(d['tab_coef']), _nb(d['boys']), tb.boys.shape[0], tb.boys.shape[1],
                _nb(d['off']), _nb(d['tuv']), _nb(d['rec']), _nb(d['par_off']), _nb(d['sum_idx']), _nb(d['D_reg']),
                _nb(S), _nb(F))
        stream.synchronize()
    if info is not None:
        info.update(pairs=npairs, boxes=nbox, products=int(np.count_nonzero(prod[:, 4] >= 0)), t_pairs=t1 - t0,
                    t_boxes=t2 - t1, t_kernel=timer() - t2)
