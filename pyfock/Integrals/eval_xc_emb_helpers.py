"""
Numba kernels of the grid terms of frozen-density embedding and subsystem DFT
(:mod:`pyfock.Integrals.eval_xc_emb` documents the terms and drives these kernels).

Two kernels work on the grid partition of the exchange-correlation algorithm 3
(:mod:`pyfock.Integrals.eval_xc_3`) and evaluate the natively implemented functionals inside
their parallel regions:

* :func:`_emb_kernel`: one active density (given by its density matrix) on top of a frozen
  background density that is stored on the grid; one pass over the leaves of the active
  system's plan.
* :func:`_sub_kernel`: many subsystems at once, each expanded in its own basis functions
  (block-diagonal density matrix); the leaf loop evaluates every subsystem's density, sums
  them, evaluates the functionals of the total density once and contracts each subsystem's
  potential with that subsystem's functions only.

Both evaluate the basis functions of a leaf with :func:`_eval_ao_seg`: shell by shell over all
points of the leaf, one row per function, with a tabulated exponential, so that the loops over
the points vectorize.

They live in their own module so that Numba's on-disk cache of the compiled kernels survives
edits of the driver.
"""
import numpy as np
from numba import njit, prange

from pyfock.XC.kinetic import eval_kedf
from .eval_xc_3_helpers import LMAX, _xc_native_eval
from .parallel_helpers import fetch_increment

# Reassociation and contraction for the vectorized loops, but exact semantics for infinities and
# NaNs (the functionals are also evaluated at densities that vanish).
_FAST = {'reassoc', 'contract', 'arcp', 'afn', 'nsz'}
_NB = dict(cache=True, nogil=True, fastmath=_FAST, error_model='numpy')

RHO_CUT = 1.0e-13
"""Below this density the functional derivatives of a density are not used (they multiply
products of basis functions that are themselves of this size)."""

NACC = 10
"""Energy accumulators of a kernel: 0 electrons of the active density, 1 subsystem functional at
the active density, 2 non-additive xc functional at the total density, 3 the same at the active
density, 4 at the background density, 5-7 kinetic functional at the total, active and background
densities, 8 electrons of the background density on the active leaves, 9 unused."""


# ---------------------------------------------------------------------------------------
# Functionals of the total and of the active density at the points of one leaf
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _fields_total(k, lo, weights, rt, st, fids_x, coefs_x, nk, forms_k, params_k, coefs_k,
                  e, vrho, vsigma, vtau, vr_t, vs_t):
    """``vr_t``/``vs_t``: sum of the xc functional ``fids_x`` and of the kinetic functional at the
    total density ``rt`` (``st`` = sigma). Returns their energies ``(E_xc, T)`` on the leaf."""
    exc = 0.0
    ekin = 0.0
    _xc_native_eval(fids_x, coefs_x, rt[:k], st[:k], st[:k], e[:k], vrho[:k], vsigma[:k], vtau[:k])
    for kk in range(k):
        if rt[kk] > RHO_CUT:
            vr_t[kk] = vrho[kk]
            vs_t[kk] = vsigma[kk]
            exc += weights[lo + kk] * rt[kk] * e[kk]
        else:
            vr_t[kk] = 0.0
            vs_t[kk] = 0.0
    if nk > 0:
        eval_kedf(forms_k, params_k, coefs_k, rt[:k], st[:k], e[:k], vrho[:k], vsigma[:k])
        for kk in range(k):
            if rt[kk] > RHO_CUT:
                vr_t[kk] += vrho[kk]
                vs_t[kk] += vsigma[kk]
                ekin += weights[lo + kk] * rt[kk] * e[kk]
    return exc, ekin


@njit(**_NB)
def _fields_active(k, lo, weights, ra_in, sa, ta, fam_s, fids_s, coefs_s, same_xc, fids_n, coefs_n,
                   nk, forms_k, params_k, coefs_k, pot_sub, decompose, rcut,
                   e, vrho, vsigma, vtau, vr_a, vs_a, vt_a, ra):
    """Terms at the active density ``ra_in`` (``sa`` = sigma, ``ta`` = tau): plus the subsystem
    functional (when ``pot_sub``), minus the non-additive xc functional, minus the kinetic
    functional. Returns ``(E_sub, E_xcn, T)`` of the active density on the leaf; with ``same_xc``
    the two xc functionals are one and the same, evaluated only when it is needed. Points where
    the density is at most ``rcut`` do not contribute (``ra`` is scratch)."""
    es = 0.0
    en = 0.0
    ekin = 0.0
    for kk in range(k):
        vr_a[kk] = 0.0
        vs_a[kk] = 0.0
        vt_a[kk] = 0.0
        ra[kk] = ra_in[kk] if ra_in[kk] > rcut else 0.0
    if same_xc:
        # v_xc[rho_tot] already contains the subsystem functional: nothing to add at the active
        # density, unless only the non-additive potential is wanted (then v_xc[rho_act] is removed)
        if decompose or not pot_sub:
            _xc_native_eval(fids_s, coefs_s, ra[:k], sa[:k], ta[:k], e[:k], vrho[:k], vsigma[:k], vtau[:k])
            for kk in range(k):
                if ra[kk] > 0.0:
                    v = weights[lo + kk] * ra[kk] * e[kk]
                    es += v
                    en += v
                    if not pot_sub:
                        vr_a[kk] -= vrho[kk]
                        vs_a[kk] -= vsigma[kk]
    else:
        if pot_sub or decompose:
            _xc_native_eval(fids_s, coefs_s, ra[:k], sa[:k], ta[:k], e[:k], vrho[:k], vsigma[:k], vtau[:k])
            for kk in range(k):
                if ra[kk] > 0.0:
                    es += weights[lo + kk] * ra[kk] * e[kk]
                    if pot_sub:
                        vr_a[kk] += vrho[kk]
                        vs_a[kk] += vsigma[kk]
                        if fam_s == 4:
                            vt_a[kk] += vtau[kk]
        _xc_native_eval(fids_n, coefs_n, ra[:k], sa[:k], sa[:k], e[:k], vrho[:k], vsigma[:k], vtau[:k])
        for kk in range(k):
            if ra[kk] > 0.0:
                en += weights[lo + kk] * ra[kk] * e[kk]
                vr_a[kk] -= vrho[kk]
                vs_a[kk] -= vsigma[kk]
    if nk > 0:
        eval_kedf(forms_k, params_k, coefs_k, ra[:k], sa[:k], e[:k], vrho[:k], vsigma[:k])
        for kk in range(k):
            if ra[kk] > 0.0:
                ekin += weights[lo + kk] * ra[kk] * e[kk]
                vr_a[kk] -= vrho[kk]
                vs_a[kk] -= vsigma[kk]
    return es, en, ekin


@njit(**_NB)
def _fields_own(k, lo, weights, ra_in, sa, ta, fam_s, fids_s, coefs_s, same_xc, fids_n, coefs_n,
                nk, forms_k, params_k, coefs_k, rcut, rcut_xc, e, vrho, vsigma, vtau, vr_a, vs_a, vt_a,
                ra, rc, sc, tc, idx):
    """Own terms of one subsystem on a leaf in subsystem DFT, where every point lies in the tails
    of several subsystems: minus the kinetic functional at the points with ``rho > rcut`` and,
    when the subsystem and the non-additive xc functionals differ, plus the first and minus the
    second at the points with ``rho > rcut_xc``. Those points are gathered (``rc``, ``sc``,
    ``tc``, ``idx`` are scratch), so that an expensive subsystem functional is evaluated only
    where its difference to the non-additive one matters. Returns ``(E_sub, E_xcn, T, m)`` with
    ``m`` the number of points at which the xc functionals were evaluated."""
    es = 0.0
    en = 0.0
    ekin = 0.0
    for kk in range(k):
        vr_a[kk] = 0.0
        vs_a[kk] = 0.0
        vt_a[kk] = 0.0
        ra[kk] = ra_in[kk] if ra_in[kk] > rcut else 0.0
    m = 0
    if not same_xc:
        for kk in range(k):
            if ra_in[kk] > rcut_xc:
                idx[m] = kk
                rc[m] = ra_in[kk]
                sc[m] = sa[kk]
                tc[m] = ta[kk]
                m += 1
        if m > 0:
            _xc_native_eval(fids_s, coefs_s, rc[:m], sc[:m], tc[:m], e[:m], vrho[:m], vsigma[:m], vtau[:m])
            for i in range(m):
                kk = idx[i]
                es += weights[lo + kk] * rc[i] * e[i]
                vr_a[kk] += vrho[i]
                vs_a[kk] += vsigma[i]
                if fam_s == 4:
                    vt_a[kk] += vtau[i]
            _xc_native_eval(fids_n, coefs_n, rc[:m], sc[:m], sc[:m], e[:m], vrho[:m], vsigma[:m], vtau[:m])
            for i in range(m):
                kk = idx[i]
                en += weights[lo + kk] * rc[i] * e[i]
                vr_a[kk] -= vrho[i]
                vs_a[kk] -= vsigma[i]
    if nk > 0:
        eval_kedf(forms_k, params_k, coefs_k, ra[:k], sa[:k], e[:k], vrho[:k], vsigma[:k])
        for kk in range(k):
            if ra[kk] > 0.0:
                ekin += weights[lo + kk] * ra[kk] * e[kk]
                vr_a[kk] -= vrho[kk]
                vs_a[kk] -= vsigma[kk]
    return es, en, ekin, m


@njit(parallel=True, **_NB)
def _energy_density_kernel(rho, grad, nd, fids_n, coefs_n, nk, forms_k, params_k, coefs_k, exn, ek, chunk):
    """Energy densities (per volume) of the non-additive xc functional and of the kinetic
    functional of a density stored on the grid: ``exn[g] = rho e_xc``, ``ek[g] = rho e_k``."""
    ng = rho.shape[0]
    nchunks = (ng + chunk - 1) // chunk
    for c in prange(nchunks):
        g0 = c * chunk
        k = min(chunk, ng - g0)
        r = np.empty(k)
        s = np.empty(k)
        e = np.empty(k)
        v1 = np.empty(k)
        v2 = np.empty(k)
        v3 = np.empty(k)
        for kk in range(k):
            r[kk] = rho[g0 + kk]
            if nd == 4:
                s[kk] = grad[0, g0 + kk] ** 2 + grad[1, g0 + kk] ** 2 + grad[2, g0 + kk] ** 2
            else:
                s[kk] = 0.0
        _xc_native_eval(fids_n, coefs_n, r, s, s, e, v1, v2, v3)
        for kk in range(k):
            exn[g0 + kk] = r[kk] * e[kk] if r[kk] > RHO_CUT else 0.0
        if nk > 0:
            eval_kedf(forms_k, params_k, coefs_k, r, s, e, v1, v2)
            for kk in range(k):
                ek[g0 + kk] = r[kk] * e[kk] if r[kk] > RHO_CUT else 0.0
        else:
            for kk in range(k):
                ek[g0 + kk] = 0.0


# Table of exp(-j / 64): exp(-t) = table[j] * exp(-(t - j / 64)) with |t - j / 64| <= 1 / 128, the
# second factor from its Taylor series to fifth order (error below 1e-15 relative).
EXP_TMAX = 46.0   # exp(-46) ~ 1e-20: primitives beyond are dropped, as in the algorithm-3 kernel
_EXP_TAB = np.exp(-np.arange(int(EXP_TMAX * 64) + 3) / 64.0)
AO_WORK_ROWS = 6 + 3 * (LMAX + 1)


@njit(**_NB)
def _eval_ao_seg(coords, g0, k, leaf_sh, q0, nshb, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef,
                 sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, out, wk):
    """
    Values (``nd`` = 1) or values and gradients (4) of the basis functions of the shells
    ``leaf_sh[q0:q0+nshb]`` at the points ``coords[g0:g0+k]``, into ``out[nd, n, k]`` (one row per
    function, in shell-list order).

    The same functions as :func:`pyfock.Integrals.eval_xc_3_helpers._eval_ao_block` (same radial
    cutoff per shell, primitives dropped beyond ``exp(-46)``), evaluated shell by shell over all
    points of the leaf so that the loops vectorize: the contracted radial part of a shell is
    accumulated once with a tabulated exponential and scaled by the normalization of every
    Cartesian component (``bf_scale``; ``sh_coef`` are the coefficients of the first component).
    ``wk`` is scratch of shape ``(AO_WORK_ROWS, >= k)``.
    """
    dx = wk[0]
    dy = wk[1]
    dz = wk[2]
    r2 = wk[3]
    R = wk[4]
    R2 = wk[5]
    row = 0
    for q in range(q0, q0 + nshb):
        s = leaf_sh[q]
        nb = sh_nbf[s]
        bf0 = sh_bf0[s]
        cx = sh_coords[s, 0]
        cy = sh_coords[s, 1]
        cz = sh_coords[s, 2]
        for kk in range(k):
            x = coords[g0 + kk, 0] - cx
            y = coords[g0 + kk, 1] - cy
            z = coords[g0 + kk, 2] - cz
            dx[kk] = x
            dy[kk] = y
            dz[kk] = z
            r2[kk] = x * x + y * y + z * z
            R[kk] = 0.0
            R2[kk] = 0.0
        for p in range(sh_nprim[s]):
            a = sh_expnts[s, p]
            c = sh_coef[s, p]
            ac = a * c
            for kk in range(k):
                t = a * r2[kk]
                tt = t if t < EXP_TMAX else EXP_TMAX
                j = int(tt * 64.0 + 0.5)
                d = tt - j * 0.015625
                ev = _EXP_TAB[j] * (1.0 - d * (1.0 - d * (0.5 - d * (0.16666666666666666 - d * (
                    0.041666666666666664 - d * 0.008333333333333333)))))
                if t >= EXP_TMAX:
                    ev = 0.0
                R[kk] += c * ev
                R2[kk] += ac * ev
        rc2 = sh_rcut2[s]
        for kk in range(k):
            if r2[kk] > rc2:
                R[kk] = 0.0
                R2[kk] = 0.0
        L = sh_L[s]
        px0 = 6
        py0 = 6 + (LMAX + 1)
        pz0 = 6 + 2 * (LMAX + 1)
        for kk in range(k):
            wk[px0, kk] = 1.0
            wk[py0, kk] = 1.0
            wk[pz0, kk] = 1.0
        for l in range(1, L + 1):
            for kk in range(k):
                wk[px0 + l, kk] = wk[px0 + l - 1, kk] * dx[kk]
                wk[py0 + l, kk] = wk[py0 + l - 1, kk] * dy[kk]
                wk[pz0 + l, kk] = wk[pz0 + l - 1, kk] * dz[kk]
        for c in range(nb):
            i = bf0 + c
            l = bf_lmn[i, 0]
            m = bf_lmn[i, 1]
            n = bf_lmn[i, 2]
            sc = bf_scale[i]
            X = wk[px0 + l]
            Y = wk[py0 + m]
            Z = wk[pz0 + n]
            o0 = out[0, row + c]
            if nd == 1:
                for kk in range(k):
                    o0[kk] = sc * X[kk] * Y[kk] * Z[kk] * R[kk]
            else:
                o1 = out[1, row + c]
                o2 = out[2, row + c]
                o3 = out[3, row + c]
                # derivative of the polynomial: l x^(l-1) etc. (the factor vanishes for a zero power)
                Xd = wk[px0 + max(l - 1, 0)]
                Yd = wk[py0 + max(m - 1, 0)]
                Zd = wk[pz0 + max(n - 1, 0)]
                fl = float(l)
                fm = float(m)
                fn = float(n)
                for kk in range(k):
                    P = X[kk] * Y[kk] * Z[kk]
                    r = R[kk]
                    g = 2.0 * P * R2[kk]
                    o0[kk] = sc * P * r
                    o1[kk] = sc * (fl * Xd[kk] * Y[kk] * Z[kk] * r - dx[kk] * g)
                    o2[kk] = sc * (fm * X[kk] * Yd[kk] * Z[kk] * r - dy[kk] * g)
                    o3[kk] = sc * (fn * X[kk] * Y[kk] * Zd[kk] * r - dz[kk] * g)
        row += nb


# ---------------------------------------------------------------------------------------
# One active density on a frozen background
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def _build_ao_cache_seg(coords, leaf_lo, leaf_hi, leaf_sh_ptr, leaf_sh, leaf_nbf, sh_coords, sh_rcut2, sh_nprim,
                        sh_expnts, sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, cache_ptr, cache_data, max_k):
    """Basis functions of every leaf, one row per function (the layout :func:`_emb_kernel` reads)."""
    nleaf = leaf_lo.shape[0]
    for il in prange(nleaf):
        lo = leaf_lo[il]
        k = leaf_hi[il] - lo
        q0 = leaf_sh_ptr[il]
        nshb = leaf_sh_ptr[il + 1] - q0
        n = leaf_nbf[il]
        if k == 0 or n == 0:
            continue
        wk = np.empty((AO_WORK_ROWS, max_k))
        c0 = cache_ptr[il]
        out = cache_data[c0:c0 + nd * n * k].reshape(nd, n, k)
        _eval_ao_seg(coords, lo, k, leaf_sh, q0, nshb, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef,
                     sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, out, wk)


@njit(parallel=True, **_NB)
def _emb_kernel(nd, fam_s, coords, weights, dmat,
                sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale,
                leaf_lo, leaf_hi, leaf_sh_ptr, leaf_sh,
                macro_leaf_lo, macro_leaf_hi, macro_sh_ptr, macro_sh, macro_bf_ptr, macro_bf, store_ptr,
                bin_ptr, bin_blocks, nthreads,
                fids_s, coefs_s, same_xc, fids_n, coefs_n, nk, forms_k, params_k, coefs_k,
                pot_sub, decompose,
                rho_bg, grad_bg, exn_bg, ek_bg,
                cache_data, cache_ptr, use_cache,
                V_store, acc_M, max_k, max_nb, max_nbM, ws, iws):
    """
    Thread ``t`` processes the macro blocks ``bin_blocks[bin_ptr[t]:bin_ptr[t+1]]`` of the active
    system's plan. On every leaf: basis functions, the active density ``rho_a`` from ``dmat``,
    the total density ``rho_a + rho_bg``, the functionals, and the potential matrix of

        E = E_sub[rho_a] + (E_xcn[rho_t] - E_xcn[rho_a] - E_xcn[rho_bg]) + (T[rho_t] - T[rho_a] - T[rho_bg])

    with respect to the active density (``pot_sub`` False leaves out the first term, i.e. gives
    the non-additive potential alone). ``acc_M[macro, :]`` receives the energy terms (see ``NACC``).
    ``exn_bg``/``ek_bg`` are the energy densities of the background (:func:`_energy_density_kernel`).

    The basis functions of a leaf are stored one row per function (``(nd, n, k)``,
    :func:`_eval_ao_seg`), so the density is ``F = D A`` and the potential ``M = A B^T`` (plus the
    three gradient products for a meta-GGA), ``V = M + M^T``.
    """
    nsh = sh_coords.shape[0]
    kn = max_k * max_nb
    for t in prange(nthreads):
        w_ = ws[t]
        o = 0
        ao_buf = w_[o:o + 4 * kn]
        o += 4 * kn
        B_buf = w_[o:o + kn]
        o += kn
        F_buf = w_[o:o + kn]
        o += kn
        Ds_buf = w_[o:o + max_nb * max_nb]
        o += max_nb * max_nb
        M_buf = w_[o:o + max_nb * max_nb]
        o += max_nb * max_nb
        M2_buf = w_[o:o + max_nb * max_nb]
        o += max_nb * max_nb
        D_M = w_[o:o + max_nbM * max_nbM].reshape(max_nbM, max_nbM)
        o += max_nbM * max_nbM
        V_M = w_[o:o + max_nbM * max_nbM].reshape(max_nbM, max_nbM)
        o += max_nbM * max_nbM
        kv = w_[o:o + 26 * max_k].reshape(26, max_k)
        o += 26 * max_k
        wk = w_[o:o + AO_WORK_ROWS * max_k].reshape(AO_WORK_ROWS, max_k)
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
        rt = kv[10]
        st = kv[11]
        tx = kv[12]
        ty = kv[13]
        tz = kv[14]
        vr_t = kv[15]
        vs_t = kv[16]
        vr_a = kv[17]
        vs_a = kv[18]
        vt_a = kv[19]
        f0 = kv[21]
        fx = kv[22]
        fy = kv[23]
        fz = kv[24]
        ft = kv[25]
        pos_in_macro = iws[t, :nsh]
        ridx = iws[t, nsh:nsh + max_nb]
        for jb in range(bin_ptr[t], bin_ptr[t + 1]):
            ib = bin_blocks[jb]
            p0 = macro_bf_ptr[ib]
            nbM = macro_bf_ptr[ib + 1] - p0
            off = 0
            for q in range(macro_sh_ptr[ib], macro_sh_ptr[ib + 1]):
                s = macro_sh[q]
                pos_in_macro[s] = off
                off += sh_nbf[s]
            for i in range(nbM):
                gi = macro_bf[p0 + i]
                for j in range(nbM):
                    D_M[i, j] = dmat[gi, macro_bf[p0 + j]]
                    V_M[i, j] = 0.0
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            a3 = 0.0
            a4 = 0.0
            a5 = 0.0
            a6 = 0.0
            a7 = 0.0
            a8 = 0.0
            for il in range(macro_leaf_lo[ib], macro_leaf_hi[ib]):
                lo = leaf_lo[il]
                k = leaf_hi[il] - lo
                q0 = leaf_sh_ptr[il]
                nshb = leaf_sh_ptr[il + 1] - q0
                n = 0
                for q in range(q0, q0 + nshb):
                    s = leaf_sh[q]
                    pp = pos_in_macro[s]
                    for c in range(sh_nbf[s]):
                        ridx[n] = pp + c
                        n += 1
                if n == 0 or k == 0:
                    continue
                # ---- basis functions on the leaf
                if use_cache == 1:
                    c0 = cache_ptr[il]
                    ao = cache_data[c0:c0 + nd * n * k].reshape(nd, n, k)
                else:
                    ao = ao_buf[:nd * n * k].reshape(nd, n, k)
                    _eval_ao_seg(coords, lo, k, leaf_sh, q0, nshb, sh_coords, sh_rcut2, sh_nprim, sh_expnts,
                                 sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, ao, wk)
                # ---- active density
                Ds = Ds_buf[:n * n].reshape(n, n)
                for i in range(n):
                    ri = ridx[i]
                    for j in range(n):
                        Ds[i, j] = D_M[ri, ridx[j]]
                F = F_buf[:n * k].reshape(n, k)
                a0_ = ao[0]
                np.dot(Ds, a0_, F)
                for kk in range(k):
                    rho[kk] = 0.0
                for i in range(n):
                    Fi = F[i]
                    ai = a0_[i]
                    for kk in range(k):
                        rho[kk] += Fi[kk] * ai[kk]
                for kk in range(k):
                    rt[kk] = rho[kk] + rho_bg[lo + kk]
                a1_ = a0_
                a2_ = a0_
                a3_ = a0_
                if nd == 4:
                    a1_ = ao[1]
                    a2_ = ao[2]
                    a3_ = ao[3]
                    for kk in range(k):
                        gx[kk] = 0.0
                        gy[kk] = 0.0
                        gz[kk] = 0.0
                    for i in range(n):
                        Fi = F[i]
                        bx = a1_[i]
                        by = a2_[i]
                        bz = a3_[i]
                        for kk in range(k):
                            gx[kk] += Fi[kk] * bx[kk]
                            gy[kk] += Fi[kk] * by[kk]
                            gz[kk] += Fi[kk] * bz[kk]
                    for kk in range(k):
                        gx[kk] *= 2.0
                        gy[kk] *= 2.0
                        gz[kk] *= 2.0
                        sigma[kk] = gx[kk] * gx[kk] + gy[kk] * gy[kk] + gz[kk] * gz[kk]
                        tx[kk] = gx[kk] + grad_bg[0, lo + kk]
                        ty[kk] = gy[kk] + grad_bg[1, lo + kk]
                        tz[kk] = gz[kk] + grad_bg[2, lo + kk]
                        st[kk] = tx[kk] * tx[kk] + ty[kk] * ty[kk] + tz[kk] * tz[kk]
                else:
                    for kk in range(k):
                        sigma[kk] = 0.0
                        st[kk] = 0.0
                for kk in range(k):
                    tau[kk] = 0.0
                if fam_s == 4:
                    for c in range(1, 4):
                        ac_ = ao[c]
                        np.dot(Ds, ac_, F)
                        for i in range(n):
                            Fi = F[i]
                            ai = ac_[i]
                            for kk in range(k):
                                tau[kk] += Fi[kk] * ai[kk]
                    for kk in range(k):
                        tau[kk] *= 0.5
                # ---- functionals
                if same_xc:
                    ex_t, ek_t = _fields_total(k, lo, weights, rt, st, fids_s, coefs_s, nk, forms_k, params_k,
                                               coefs_k, e, vrho, vsigma, vtau, vr_t, vs_t)
                else:
                    ex_t, ek_t = _fields_total(k, lo, weights, rt, st, fids_n, coefs_n, nk, forms_k, params_k,
                                               coefs_k, e, vrho, vsigma, vtau, vr_t, vs_t)
                es_a, en_a, ek_a = _fields_active(k, lo, weights, rho, sigma, tau, fam_s, fids_s, coefs_s, same_xc,
                                                  fids_n, coefs_n, nk, forms_k, params_k, coefs_k, pot_sub,
                                                  decompose, RHO_CUT, e, vrho, vsigma, vtau, vr_a, vs_a, vt_a,
                                                  kv[20])
                a1 += es_a
                a2 += ex_t
                a3 += en_a
                a5 += ek_t
                a6 += ek_a
                for kk in range(k):
                    w = weights[lo + kk]
                    a0 += w * rho[kk]
                    a8 += w * rho_bg[lo + kk]
                    a4 += w * exn_bg[lo + kk]
                    a7 += w * ek_bg[lo + kk]
                # ---- potential: V_leaf = M + M^T with M = A B^T
                for kk in range(k):
                    w = weights[lo + kk]
                    f0[kk] = 0.5 * w * (vr_t[kk] + vr_a[kk])
                B = B_buf[:n * k].reshape(n, k)
                if nd == 1:
                    for j in range(n):
                        Bj = B[j]
                        aj = a0_[j]
                        for kk in range(k):
                            Bj[kk] = f0[kk] * aj[kk]
                else:
                    for kk in range(k):
                        w = 2.0 * weights[lo + kk]
                        fx[kk] = w * (vs_t[kk] * tx[kk] + vs_a[kk] * gx[kk])
                        fy[kk] = w * (vs_t[kk] * ty[kk] + vs_a[kk] * gy[kk])
                        fz[kk] = w * (vs_t[kk] * tz[kk] + vs_a[kk] * gz[kk])
                    for j in range(n):
                        Bj = B[j]
                        aj = a0_[j]
                        bx = a1_[j]
                        by = a2_[j]
                        bz = a3_[j]
                        for kk in range(k):
                            Bj[kk] = f0[kk] * aj[kk] + fx[kk] * bx[kk] + fy[kk] * by[kk] + fz[kk] * bz[kk]
                M = M_buf[:n * n].reshape(n, n)
                np.dot(a0_, B.T, M)
                if fam_s == 4:
                    # tau term: sum over the three gradient components of (grad A) diag(w vtau / 4) (grad A)^T
                    for kk in range(k):
                        ft[kk] = 0.25 * weights[lo + kk] * vt_a[kk]
                    M2 = M2_buf[:n * n].reshape(n, n)
                    for c in range(1, 4):
                        ac_ = ao[c]
                        for j in range(n):
                            Bj = B[j]
                            aj = ac_[j]
                            for kk in range(k):
                                Bj[kk] = ft[kk] * aj[kk]
                        np.dot(ac_, B.T, M2)
                        for i in range(n):
                            for j in range(n):
                                M[i, j] += M2[i, j]
                for i in range(n):
                    ri = ridx[i]
                    for j in range(n):
                        V_M[ri, ridx[j]] += M[i, j]
            base = store_ptr[ib]
            for i in range(nbM):
                for j in range(nbM):
                    V_store[base + i * nbM + j] = V_M[i, j]
            acc_M[ib, 0] = a0
            acc_M[ib, 1] = a1
            acc_M[ib, 2] = a2
            acc_M[ib, 3] = a3
            acc_M[ib, 4] = a4
            acc_M[ib, 5] = a5
            acc_M[ib, 6] = a6
            acc_M[ib, 7] = a7
            acc_M[ib, 8] = a8


def emb_workspace_size(max_k, max_nb, max_nbM):
    """Doubles per thread :func:`_emb_kernel` needs (see the slicing at the top of its thread loop)."""
    return (6 * max_k * max_nb + 3 * max_nb * max_nb + 2 * max_nbM * max_nbM
            + (26 + AO_WORK_ROWS) * max_k)


# ---------------------------------------------------------------------------------------
# Many subsystems, each in its own basis functions
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _leaf_segments(leaf_sh, q0, nshb, sh_sub, sh_nbf, seg_sub, seg_q0, seg_nsh, seg_n):
    """Split the (sorted) shell list of a leaf into runs of shells of one subsystem."""
    nseg = 0
    q = q0
    qend = q0 + nshb
    while q < qend:
        I = sh_sub[leaf_sh[q]]
        qs = q
        n = 0
        while q < qend and sh_sub[leaf_sh[q]] == I:
            n += sh_nbf[leaf_sh[q]]
            q += 1
        seg_sub[nseg] = I
        seg_q0[nseg] = qs
        seg_nsh[nseg] = q - qs
        seg_n[nseg] = n
        nseg += 1
    return nseg


@njit(**_NB)
def max_segments(leaf_sh_ptr, leaf_sh, sh_sub, sh_nbf):
    """Largest number of subsystems on a leaf and largest number of functions of one subsystem on a leaf."""
    nleaf = leaf_sh_ptr.shape[0] - 1
    mseg = 0
    mn = 0
    for il in range(nleaf):
        q = leaf_sh_ptr[il]
        qend = leaf_sh_ptr[il + 1]
        nseg = 0
        while q < qend:
            I = sh_sub[leaf_sh[q]]
            n = 0
            while q < qend and sh_sub[leaf_sh[q]] == I:
                n += sh_nbf[leaf_sh[q]]
                q += 1
            nseg += 1
            if n > mn:
                mn = n
        if nseg > mseg:
            mseg = nseg
    return mseg, mn


@njit(**_NB)
def _chunk_functions(c, chunk_leaf_ptr, leaf_sh_ptr, leaf_sh, sh_bf0, sh_nbf, mark, buf):
    """Sorted union of the basis functions (whole-system numbering) of the leaves of chunk ``c``
    into ``buf``; returns their number. ``mark[i] == c`` flags the functions already taken."""
    m = 0
    for il in range(chunk_leaf_ptr[c], chunk_leaf_ptr[c + 1]):
        for q in range(leaf_sh_ptr[il], leaf_sh_ptr[il + 1]):
            s = leaf_sh[q]
            if mark[sh_bf0[s]] != c:
                for x in range(sh_nbf[s]):
                    mark[sh_bf0[s] + x] = c
                    buf[m] = sh_bf0[s] + x
                    m += 1
    buf[:m].sort()
    return m


@njit(parallel=True, **_NB)
def _chunk_entry_counts(chunk_leaf_ptr, leaf_sh_ptr, leaf_sh, sh_bf0, sh_nbf, bf_sub, nbf, max_union, nthreads,
                        n_ent, n_fun, n_store):
    """Per chunk of leaves: number of subsystems with functions on it (its entries), of functions
    and of potential-matrix elements (``sum_entries nf^2``) of those entries."""
    nchunks = chunk_leaf_ptr.shape[0] - 1
    for t in prange(nthreads):
        mark = np.full(nbf, -1, dtype=np.int64)
        buf = np.empty(max_union, dtype=np.int64)
        for c in range(t, nchunks, nthreads):
            m = _chunk_functions(c, chunk_leaf_ptr, leaf_sh_ptr, leaf_sh, sh_bf0, sh_nbf, mark, buf)
            ne = 0
            st = 0
            a = 0
            while a < m:
                I = bf_sub[buf[a]]
                b = a
                while b < m and bf_sub[buf[b]] == I:
                    b += 1
                ne += 1
                st += (b - a) * (b - a)
                a = b
            n_ent[c] = ne
            n_fun[c] = m
            n_store[c] = st


@njit(parallel=True, **_NB)
def _chunk_entry_fill(chunk_leaf_ptr, leaf_sh_ptr, leaf_sh, sh_bf0, sh_nbf, bf_sub, nbf, max_union, nthreads,
                      ent_ptr, fun_ptr, store_ptr, ent_sub, ent_nf, ent_fptr, ent_off, ent_f):
    """Second pass of :func:`_chunk_entry_counts`: the entries of every chunk (one per subsystem, in
    ascending order), their functions (ascending, whole-system numbering) and the offsets of their
    blocks in the potential store."""
    nchunks = chunk_leaf_ptr.shape[0] - 1
    for t in prange(nthreads):
        mark = np.full(nbf, -1, dtype=np.int64)
        buf = np.empty(max_union, dtype=np.int64)
        for c in range(t, nchunks, nthreads):
            m = _chunk_functions(c, chunk_leaf_ptr, leaf_sh_ptr, leaf_sh, sh_bf0, sh_nbf, mark, buf)
            e = ent_ptr[c]
            f = fun_ptr[c]
            st = store_ptr[c]
            a = 0
            while a < m:
                I = bf_sub[buf[a]]
                b = a
                while b < m and bf_sub[buf[b]] == I:
                    b += 1
                ent_sub[e] = I
                ent_nf[e] = b - a
                ent_fptr[e] = f
                ent_off[e] = st
                for x in range(a, b):
                    ent_f[f] = buf[x]
                    f += 1
                st += (b - a) * (b - a)
                e += 1
                a = b


@njit(**_NB)
def _entries_by_subsystem(ent_sub, nsub):
    """The entries of every subsystem in ascending order (that is, in the order of the chunks):
    CSR ``(ptr (nsub + 1), entries)``."""
    nent = ent_sub.shape[0]
    ptr = np.zeros(nsub + 1, dtype=np.int64)
    for e in range(nent):
        ptr[ent_sub[e] + 1] += 1
    for I in range(nsub):
        ptr[I + 1] += ptr[I]
    fill = ptr[:nsub].copy()
    out = np.empty(nent, dtype=np.int64)
    for e in range(nent):
        I = ent_sub[e]
        out[fill[I]] = e
        fill[I] += 1
    return ptr, out


@njit(**_NB)
def _rows_times(Ds, A, F, n, k):
    """``F[:n, :k] = Ds[:n, :n] A[:n, :k]``, four rows of ``A`` at a time (one store of a row
    of ``F`` per four multiply-adds; the loop over the points vectorizes)."""
    n4 = n - n % 4
    for i in range(n):
        Fi = F[i]
        for kk in range(k):
            Fi[kk] = 0.0
        for j in range(0, n4, 4):
            d0 = Ds[i, j]
            d1 = Ds[i, j + 1]
            d2 = Ds[i, j + 2]
            d3 = Ds[i, j + 3]
            a0 = A[j]
            a1 = A[j + 1]
            a2 = A[j + 2]
            a3 = A[j + 3]
            for kk in range(k):
                Fi[kk] += d0 * a0[kk] + d1 * a1[kk] + d2 * a2[kk] + d3 * a3[kk]
        for j in range(n4, n):
            d0 = Ds[i, j]
            a0 = A[j]
            for kk in range(k):
                Fi[kk] += d0 * a0[kk]


@njit(**_NB)
def _add_row_products(F, A, r, n, k):
    """``r[:k] += sum_i F[i, :k] * A[i, :k]``, four rows at a time."""
    n4 = n - n % 4
    for i in range(0, n4, 4):
        f0 = F[i]
        f1 = F[i + 1]
        f2 = F[i + 2]
        f3 = F[i + 3]
        b0 = A[i]
        b1 = A[i + 1]
        b2 = A[i + 2]
        b3 = A[i + 3]
        for kk in range(k):
            r[kk] += f0[kk] * b0[kk] + f1[kk] * b1[kk] + f2[kk] * b2[kk] + f3[kk] * b3[kk]
    for i in range(n4, n):
        f0 = F[i]
        b0 = A[i]
        for kk in range(k):
            r[kk] += f0[kk] * b0[kk]


@njit(**_NB)
def _add_products(A, B, n, k, V, vo, nf, pos):
    """``V[vo + pos[i] nf + pos[j]] += sum_kk A[i, kk] B[j, kk]`` for ``i, j < n``: dot products
    over the points, two rows of ``A`` against four of ``B`` at a time (six loads per eight
    multiply-adds)."""
    i = 0
    while i + 1 < n:
        a = A[i]
        b = A[i + 1]
        ra = vo + pos[i] * nf
        rb = vo + pos[i + 1] * nf
        j = 0
        while j + 3 < n:
            u = B[j]
            v = B[j + 1]
            w = B[j + 2]
            z = B[j + 3]
            s00 = 0.0
            s01 = 0.0
            s02 = 0.0
            s03 = 0.0
            s10 = 0.0
            s11 = 0.0
            s12 = 0.0
            s13 = 0.0
            for kk in range(k):
                x = a[kk]
                y = b[kk]
                p = u[kk]
                q = v[kk]
                g = w[kk]
                h = z[kk]
                s00 += x * p
                s01 += x * q
                s02 += x * g
                s03 += x * h
                s10 += y * p
                s11 += y * q
                s12 += y * g
                s13 += y * h
            V[ra + pos[j]] += s00
            V[ra + pos[j + 1]] += s01
            V[ra + pos[j + 2]] += s02
            V[ra + pos[j + 3]] += s03
            V[rb + pos[j]] += s10
            V[rb + pos[j + 1]] += s11
            V[rb + pos[j + 2]] += s12
            V[rb + pos[j + 3]] += s13
            j += 4
        while j < n:
            u = B[j]
            s00 = 0.0
            s10 = 0.0
            for kk in range(k):
                s00 += a[kk] * u[kk]
                s10 += b[kk] * u[kk]
            V[ra + pos[j]] += s00
            V[rb + pos[j]] += s10
            j += 1
        i += 2
    if i < n:
        a = A[i]
        ra = vo + pos[i] * nf
        j = 0
        while j + 3 < n:
            u = B[j]
            v = B[j + 1]
            w = B[j + 2]
            z = B[j + 3]
            s00 = 0.0
            s01 = 0.0
            s02 = 0.0
            s03 = 0.0
            for kk in range(k):
                x = a[kk]
                s00 += x * u[kk]
                s01 += x * v[kk]
                s02 += x * w[kk]
                s03 += x * z[kk]
            V[ra + pos[j]] += s00
            V[ra + pos[j + 1]] += s01
            V[ra + pos[j + 2]] += s02
            V[ra + pos[j + 3]] += s03
            j += 4
        while j < n:
            u = B[j]
            s00 = 0.0
            for kk in range(k):
                s00 += a[kk] * u[kk]
            V[ra + pos[j]] += s00
            j += 1


@njit(parallel=True, **_NB)
def _sub_kernel(nd, fam_s, coords, weights, D_flat, sub_ptr, sub_n, sh_sub, sh_loc,
                sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale,
                leaf_lo, leaf_hi, leaf_sh_ptr, leaf_sh,
                chunk_leaf_ptr, chunk_order, ent_ptr, ent_sub, ent_nf, ent_off, ent_fptr, ent_f, counter, nthreads,
                fids_s, coefs_s, same_xc, fids_n, coefs_n, nk, forms_k, params_k, coefs_k,
                rho_bg, grad_bg, has_bg, mode, rho_out, rho_sub, rho_xc,
                V_store, acc_chunk, acc_ent, max_k, max_nb, max_seg, max_segn, ws, iws):
    """
    Subsystem DFT on a common grid. The leaves are grouped into chunks of consecutive leaves
    (``chunk_leaf_ptr``); the threads take the chunks in the order ``chunk_order`` from the shared
    counter ``counter`` (dynamic schedule, see :mod:`pyfock.Integrals.parallel_helpers`). On every
    leaf the shells are grouped by subsystem (``sh_sub``; the shells of a subsystem are consecutive
    in the basis); each group gets its density from its own block
    ``D_flat[sub_ptr[I]:sub_ptr[I] + sub_n[I]**2]``, the densities are summed (plus an optional
    frozen background), the functionals of the total density are evaluated once and every
    subsystem's potential

        v_I = v_xcn[rho_t] + v_T[rho_t] - v_T[rho_I]  (+ v_sub[rho_I] - v_xcn[rho_I])

    is contracted with that subsystem's functions only. For a meta-GGA subsystem functional
    (``fam_s = 4``; the non-additive one is an LDA or GGA) the kinetic-energy density of every
    subsystem, ``tau_I = 1/2 sum_ij D^I_ij grad phi_i . grad phi_j``, is evaluated as well and the
    potential gets the term ``1/2 v_tau grad phi_i . grad phi_j``.

    Every chunk writes its own results: the unsymmetrized blocks ``M_I`` (``V_I = M_I + M_I^T``)
    restricted to the functions of subsystem ``I`` that occur on the chunk (entry ``e`` of the
    chunk: ``ent_nf[e]`` functions ``ent_f[ent_fptr[e]:...]``, block at ``V_store[ent_off[e]:]``),
    the energy terms in ``acc_chunk[c]`` (see ``NACC``; "active" is the sum over the subsystems)
    and the electrons, xc energy and kinetic-functional energy of every subsystem in
    ``acc_ent[e]``. :func:`_reduce_subsystems` sums them in a fixed order, so the result does
    not depend on the number of threads or on which thread took which chunk.

    ``mode`` 1 stops after the densities and writes the total density to ``rho_out`` (grid
    pruning); ``mode`` 0 is the complete evaluation. The terms of a subsystem's own density are
    evaluated where they matter: the kinetic functional at the points with ``rho_I > rho_sub``,
    the two xc functionals (when they differ) at the points with ``rho_I > rho_xc``.

    The basis functions of a group are stored one row per function (``(nd, n, k)``), so that the
    contractions over the points of the leaf are contiguous loops (no BLAS calls inside the
    parallel region: concurrent small BLAS calls from many threads do not scale).
    """
    nchunks = chunk_order.shape[0]
    nsub = sub_n.shape[0]
    for t in prange(nthreads):
        w_ = ws[t]
        o = 0
        ao_buf = w_[o:o + nd * max_k * max_nb]
        o += nd * max_k * max_nb
        B_buf = w_[o:o + max_k * max_segn]
        o += max_k * max_segn
        F_buf = w_[o:o + max_k * max_segn]
        o += max_k * max_segn
        Ds_buf = w_[o:o + max_segn * max_segn]
        o += max_segn * max_segn
        seg_rho = w_[o:o + 5 * max_seg * max_k].reshape(max_seg, 5, max_k)
        o += 5 * max_seg * max_k
        kv = w_[o:o + 23 * max_k].reshape(23, max_k)
        o += 23 * max_k
        wk = w_[o:o + AO_WORK_ROWS * max_k].reshape(AO_WORK_ROWS, max_k)
        e = kv[0]
        vrho = kv[1]
        vsigma = kv[2]
        vtau = kv[3]
        rt = kv[4]
        st = kv[5]
        tx = kv[6]
        ty = kv[7]
        tz = kv[8]
        vr_t = kv[9]
        vs_t = kv[10]
        vr_a = kv[11]
        vs_a = kv[12]
        vt_a = kv[13]
        sa = kv[14]
        f0 = kv[16]
        fx = kv[17]
        fy = kv[18]
        fz = kv[19]
        io = 0
        seg_sub = iws[t, io:io + max_seg]
        io += max_seg
        seg_q0 = iws[t, io:io + max_seg]
        io += max_seg
        seg_nsh = iws[t, io:io + max_seg]
        io += max_seg
        seg_n = iws[t, io:io + max_seg]
        io += max_seg
        seg_ao = iws[t, io:io + max_seg]
        io += max_seg
        loc = iws[t, io:io + max_segn]
        io += max_segn
        pos = iws[t, io:io + max_segn]
        io += max_segn
        pidx = iws[t, io:io + max_k]
        io += max_k
        entmap = iws[t, io:io + nsub]
        io += nsub
        posmap = iws[t, io:]
        rcut_xc = max(rho_xc, rho_sub)
        while True:
            jc = fetch_increment(counter)
            if jc >= nchunks:
                break
            c = chunk_order[jc]
            at = acc_chunk[c]
            if mode == 0:
                for x in range(at.shape[0]):
                    at[x] = 0.0
                for en_ in range(ent_ptr[c], ent_ptr[c + 1]):
                    entmap[ent_sub[en_]] = en_
                    nf = ent_nf[en_]
                    fp = ent_fptr[en_]
                    for a in range(nf):
                        posmap[ent_f[fp + a]] = a
                    vo = ent_off[en_]
                    for x in range(nf * nf):
                        V_store[vo + x] = 0.0
                    acc_ent[en_, 0] = 0.0
                    acc_ent[en_, 1] = 0.0
                    acc_ent[en_, 2] = 0.0
            for il in range(chunk_leaf_ptr[c], chunk_leaf_ptr[c + 1]):
                lo = leaf_lo[il]
                k = leaf_hi[il] - lo
                q0 = leaf_sh_ptr[il]
                nshb = leaf_sh_ptr[il + 1] - q0
                if nshb == 0 or k == 0:
                    continue
                nseg = _leaf_segments(leaf_sh, q0, nshb, sh_sub, sh_nbf, seg_sub, seg_q0, seg_nsh, seg_n)
                if has_bg:
                    for kk in range(k):
                        rt[kk] = rho_bg[lo + kk]
                        if nd == 4:
                            tx[kk] = grad_bg[0, lo + kk]
                            ty[kk] = grad_bg[1, lo + kk]
                            tz[kk] = grad_bg[2, lo + kk]
                else:
                    for kk in range(k):
                        rt[kk] = 0.0
                        tx[kk] = 0.0
                        ty[kk] = 0.0
                        tz[kk] = 0.0
                # ---- basis functions and density of every subsystem on the leaf
                aoff = 0
                for g in range(nseg):
                    I = seg_sub[g]
                    n = seg_n[g]
                    seg_ao[g] = aoff
                    ao = ao_buf[aoff:aoff + nd * n * k].reshape(nd, n, k)
                    aoff += nd * n * k
                    _eval_ao_seg(coords, lo, k, leaf_sh, seg_q0[g], seg_nsh[g], sh_coords, sh_rcut2, sh_nprim,
                                 sh_expnts, sh_coef, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_scale, nd, ao, wk)
                    # local (within the subsystem) indices of the functions of the group
                    m = 0
                    for q in range(seg_q0[g], seg_q0[g] + seg_nsh[g]):
                        s = leaf_sh[q]
                        for cc in range(sh_nbf[s]):
                            loc[m] = sh_loc[s] + cc
                            m += 1
                    nI = sub_n[I]
                    d0 = sub_ptr[I]
                    r_ = seg_rho[g]
                    Ds = Ds_buf[:n * n].reshape(n, n)
                    for i in range(n):
                        row = d0 + loc[i] * nI
                        for j in range(n):
                            Ds[i, j] = D_flat[row + loc[j]]
                    F = F_buf[:n * k].reshape(n, k)
                    _rows_times(Ds, ao[0], F, n, k)
                    for cc in range(nd):
                        rc = r_[cc]
                        for kk in range(k):
                            rc[kk] = 0.0
                        _add_row_products(F, ao[cc], rc, n, k)
                    rr = r_[0]
                    for kk in range(k):
                        rt[kk] += rr[kk]
                    if nd == 4:
                        r1 = r_[1]
                        r2_ = r_[2]
                        r3 = r_[3]
                        for kk in range(k):
                            r1[kk] *= 2.0
                            r2_[kk] *= 2.0
                            r3[kk] *= 2.0
                            tx[kk] += r1[kk]
                            ty[kk] += r2_[kk]
                            tz[kk] += r3[kk]
                    rmax_g = 0.0
                    for kk in range(k):
                        if rr[kk] > rmax_g:
                            rmax_g = rr[kk]
                    if fam_s == 4 and mode == 0 and rmax_g > rcut_xc:
                        # kinetic-energy density of the subsystem, r_[4] (where its functional is evaluated)
                        tau = r_[4]
                        for kk in range(k):
                            tau[kk] = 0.0
                        for cc in range(1, 4):
                            _rows_times(Ds, ao[cc], F, n, k)
                            _add_row_products(F, ao[cc], tau, n, k)
                        for kk in range(k):
                            tau[kk] *= 0.5
                if mode == 1:
                    for kk in range(k):
                        rho_out[lo + kk] = rt[kk]
                    continue
                if nd == 4:
                    for kk in range(k):
                        st[kk] = tx[kk] * tx[kk] + ty[kk] * ty[kk] + tz[kk] * tz[kk]
                else:
                    for kk in range(k):
                        st[kk] = 0.0
                # ---- functionals of the total density
                if same_xc:
                    ex_t, ek_t = _fields_total(k, lo, weights, rt, st, fids_s, coefs_s, nk, forms_k, params_k,
                                               coefs_k, e, vrho, vsigma, vtau, vr_t, vs_t)
                else:
                    ex_t, ek_t = _fields_total(k, lo, weights, rt, st, fids_n, coefs_n, nk, forms_k, params_k,
                                               coefs_k, e, vrho, vsigma, vtau, vr_t, vs_t)
                at[2] += ex_t
                at[5] += ek_t
                # ---- every subsystem: its own terms and its potential block
                for g in range(nseg):
                    I = seg_sub[g]
                    n = seg_n[g]
                    r_ = seg_rho[g]
                    ra = r_[0]
                    ie = entmap[I]
                    rmax = 0.0
                    nel = 0.0
                    for kk in range(k):
                        if ra[kk] > rmax:
                            rmax = ra[kk]
                        nel += weights[lo + kk] * ra[kk]
                    at[0] += nel
                    acc_ent[ie, 0] += nel
                    if rmax > rho_sub:
                        if nd == 4:
                            for kk in range(k):
                                sa[kk] = r_[1, kk] * r_[1, kk] + r_[2, kk] * r_[2, kk] + r_[3, kk] * r_[3, kk]
                        else:
                            for kk in range(k):
                                sa[kk] = 0.0
                        ta = r_[4] if fam_s == 4 else sa
                        es_a, en_a, ek_a, nxc = _fields_own(k, lo, weights, ra, sa, ta, fam_s, fids_s, coefs_s, same_xc,
                                                            fids_n, coefs_n, nk, forms_k, params_k, coefs_k, rho_sub,
                                                            rcut_xc, e, vrho, vsigma, vtau, vr_a, vs_a, vt_a, kv[15],
                                                            kv[20], kv[21], kv[22], pidx)
                        own = nxc > 0
                        at[1] += es_a
                        at[3] += en_a
                        at[6] += ek_a
                        acc_ent[ie, 1] += es_a
                        acc_ent[ie, 2] += ek_a
                        for kk in range(k):
                            w = weights[lo + kk]
                            f0[kk] = 0.5 * w * (vr_t[kk] + vr_a[kk])
                        if nd == 4:
                            for kk in range(k):
                                w = 2.0 * weights[lo + kk]
                                fx[kk] = w * (vs_t[kk] * tx[kk] + vs_a[kk] * r_[1, kk])
                                fy[kk] = w * (vs_t[kk] * ty[kk] + vs_a[kk] * r_[2, kk])
                                fz[kk] = w * (vs_t[kk] * tz[kk] + vs_a[kk] * r_[3, kk])
                    else:
                        # the subsystem's own terms vanish here; the potential of the total density
                        # still acts on its functions
                        own = False
                        for kk in range(k):
                            f0[kk] = 0.5 * weights[lo + kk] * vr_t[kk]
                        if nd == 4:
                            for kk in range(k):
                                w = 2.0 * weights[lo + kk] * vs_t[kk]
                                fx[kk] = w * tx[kk]
                                fy[kk] = w * ty[kk]
                                fz[kk] = w * tz[kk]
                    ao = ao_buf[seg_ao[g]:seg_ao[g] + nd * n * k].reshape(nd, n, k)
                    # positions of the group's functions in the chunk's block of the subsystem
                    m = 0
                    for q in range(seg_q0[g], seg_q0[g] + seg_nsh[g]):
                        s = leaf_sh[q]
                        for cc in range(sh_nbf[s]):
                            pos[m] = posmap[sh_bf0[s] + cc]
                            m += 1
                    nf = ent_nf[ie]
                    vo = ent_off[ie]
                    B = B_buf[:n * k].reshape(n, k)
                    a0_ = ao[0]
                    if nd == 1:
                        for j in range(n):
                            Bj = B[j]
                            aj = a0_[j]
                            for kk in range(k):
                                Bj[kk] = f0[kk] * aj[kk]
                    else:
                        a1_ = ao[1]
                        a2_ = ao[2]
                        a3_ = ao[3]
                        for j in range(n):
                            Bj = B[j]
                            aj = a0_[j]
                            bx = a1_[j]
                            by = a2_[j]
                            bz = a3_[j]
                            for kk in range(k):
                                Bj[kk] = f0[kk] * aj[kk] + fx[kk] * bx[kk] + fy[kk] * by[kk] + fz[kk] * bz[kk]
                    _add_products(a0_, B, n, k, V_store, vo, nf, pos)
                    if fam_s == 4 and own:
                        # tau term of the subsystem functional: (grad A) diag(w vtau / 4) (grad A)^T for
                        # the three gradient components (V = M + M^T gives the factor 1/2)
                        for kk in range(k):
                            vt_a[kk] *= 0.25 * weights[lo + kk]
                        for cc in range(1, 4):
                            ac_ = ao[cc]
                            for j in range(n):
                                Bj = B[j]
                                aj = ac_[j]
                                for kk in range(k):
                                    Bj[kk] = vt_a[kk] * aj[kk]
                            _add_products(ac_, B, n, k, V_store, vo, nf, pos)


@njit(parallel=True, **_NB)
def _reduce_subsystems(V_store, acc_ent, ent_nf, ent_off, ent_fptr, ent_f, sub_ent_ptr, sub_ent, sub_ptr, sub_n,
                       sub_bf0, V_flat, en_sub):
    """Sum the chunk results of every subsystem in the order of the chunks: ``V_flat`` gets the
    symmetric blocks ``M_I + M_I^T`` and ``en_sub[I]`` the electrons, xc energy and
    kinetic-functional energy of subsystem ``I``."""
    nsub = sub_n.shape[0]
    for I in prange(nsub):
        n = sub_n[I]
        M = np.zeros((n, n))
        b0 = sub_bf0[I]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for q in range(sub_ent_ptr[I], sub_ent_ptr[I + 1]):
            en_ = sub_ent[q]
            nf = ent_nf[en_]
            vo = ent_off[en_]
            fp = ent_fptr[en_]
            for a in range(nf):
                ia = ent_f[fp + a] - b0
                for b in range(nf):
                    M[ia, ent_f[fp + b] - b0] += V_store[vo + a * nf + b]
            s0 += acc_ent[en_, 0]
            s1 += acc_ent[en_, 1]
            s2 += acc_ent[en_, 2]
        base = sub_ptr[I]
        for i in range(n):
            for j in range(n):
                V_flat[base + i * n + j] = M[i, j] + M[j, i]
        en_sub[I, 0] = s0
        en_sub[I, 1] = s1
        en_sub[I, 2] = s2


def sub_workspace_size(nd, max_k, max_nb, max_seg, max_segn, nsub, nbf):
    """(doubles, integers) per thread :func:`_sub_kernel` needs."""
    return (nd * max_k * max_nb + 2 * max_k * max_segn + max_segn * max_segn + 5 * max_seg * max_k
            + (23 + AO_WORK_ROWS) * max_k, 5 * max_seg + 2 * max_segn + max_k + nsub + nbf)
