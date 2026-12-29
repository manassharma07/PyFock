"""
Numba kernels of the spin-polarized exchange-correlation term (:mod:`pyfock.Integrals.eval_xc_3_spin`): the native
functionals for two spin densities and the one-region kernel over the leaves of an ``XCPlan``.

They are separate from :mod:`pyfock.Integrals.eval_xc_3_helpers` so that the closed-shell kernels and their on-disk
cache stay as they are.
"""
import numpy as np
from numba import njit, prange

from pyfock.XC.pointwise_spin import correlation_spin_point
from .eval_xc_3_helpers import _NB, _eval_ao_block, _xc_native_eval, density_from_orbitals

_RHO_SPIN_MIN = 5e-13     # half the density cut-off of the closed-shell kernels, which see 2 rho_s


@njit(**_NB)
def xc_native_eval_spin(fids_x, coefs_x, fids_c, coefs_c, rho, sigma, tau, e, vrho, vsigma, vtau, work):
    """
    Energy per volume and the derivatives of the coefficient-weighted sum of native functionals at ``k`` points.

    ``rho[2, k]`` and ``tau[2, k]`` are ordered alpha, beta and ``sigma[3, k]`` aa, ab, bb, and so are the derivatives.
    The exchange functionals ``fids_x`` are the closed-shell kernels at twice the density of each spin; ``work[7, k]``
    is scratch space for them.
    """
    k = rho.shape[1]
    e[:] = 0.0
    vrho[:] = 0.0
    vsigma[:] = 0.0
    vtau[:] = 0.0
    if fids_x.shape[0] > 0:
        r2 = work[0]
        s4 = work[1]
        t2 = work[2]
        for s in range(2):
            for i in range(k):
                r2[i] = max(2.0 * rho[s, i], 2.0 * _RHO_SPIN_MIN)
                s4[i] = 4.0 * sigma[2 * s, i]
                t2[i] = 2.0 * tau[s, i]
            _xc_native_eval(fids_x, coefs_x, r2, s4, t2, work[3], work[4], work[5], work[6])
            for i in range(k):
                if rho[s, i] > _RHO_SPIN_MIN:
                    e[i] += rho[s, i] * work[3, i]
                    vrho[s, i] += work[4, i]
                    vsigma[2 * s, i] += 2.0 * work[5, i]
                    vtau[s, i] += work[6, i]
    for f in range(fids_c.shape[0]):
        fid = fids_c[f]
        c = coefs_c[f]
        for i in range(k):
            a, va, vb, vaa, vab, vbb, vta, vtb = correlation_spin_point(fid, rho[0, i], rho[1, i], sigma[0, i], sigma[1, i],
                                                                        sigma[2, i], tau[0, i], tau[1, i])
            e[i] += c * a
            vrho[0, i] += c * va
            vrho[1, i] += c * vb
            vsigma[0, i] += c * vaa
            vsigma[1, i] += c * vab
            vsigma[2, i] += c * vbb
            vtau[0, i] += c * vta
            vtau[1, i] += c * vtb


@njit(**_NB)
def _leaf_density_orbitals(fam, nd, k, n, ao, C, P, rho, grad, tau):
    """Density (with gradient and tau) of one spin on a leaf from its orbitals ``C[n, nocc]``."""
    nocc = C.shape[1]
    np.dot(ao.reshape(nd * k, n), C, P.reshape(nd * k, nocc))
    for kk in range(k):
        s0 = 0.0
        for j in range(nocc):
            s0 += P[0, kk, j] * P[0, kk, j]
        rho[kk] = s0
        if fam >= 2:
            sx = 0.0
            sy = 0.0
            sz = 0.0
            st = 0.0
            for j in range(nocc):
                f = P[0, kk, j]
                dx = P[1, kk, j]
                dy = P[2, kk, j]
                dz = P[3, kk, j]
                sx += f * dx
                sy += f * dy
                sz += f * dz
                st += dx * dx + dy * dy + dz * dz
            grad[0, kk] = 2.0 * sx
            grad[1, kk] = 2.0 * sy
            grad[2, kk] = 2.0 * sz
            tau[kk] = 0.5 * st


@njit(**_NB)
def _leaf_density_matrix(fam, k, n, ao, Ds, F_buf, rho, grad, tau):
    """Density (with gradient and tau) of one spin on a leaf from its density matrix ``Ds[n, n]``."""
    F = F_buf[:k * n].reshape(k, n)
    np.dot(ao[0], Ds, F)
    for kk in range(k):
        s0 = 0.0
        for j in range(n):
            s0 += F[kk, j] * ao[0, kk, j]
        rho[kk] = s0
    if fam >= 2:
        for kk in range(k):
            sx = 0.0
            sy = 0.0
            sz = 0.0
            for j in range(n):
                f = F[kk, j]
                sx += f * ao[1, kk, j]
                sy += f * ao[2, kk, j]
                sz += f * ao[3, kk, j]
            grad[0, kk] = 2.0 * sx
            grad[1, kk] = 2.0 * sy
            grad[2, kk] = 2.0 * sz
    if fam == 4:
        H = F_buf[:3 * k * n].reshape(3 * k, n)
        np.dot(ao[1:4].reshape(3 * k, n), Ds, H)
        for kk in range(k):
            s0 = 0.0
            for c in range(3):
                for j in range(n):
                    s0 += ao[1 + c, kk, j] * H[c * k + kk, j]
            tau[kk] = 0.5 * s0


@njit(**_NB)
def _leaf_potential(fam, k, n, ao, w, vrho, vss, vab, vtau, grad, grad_other, B_buf, M):
    """
    ``M`` with ``V_leaf = M + M^T``, the potential matrix of one spin on a leaf: ``vrho``, ``vss`` and ``vtau`` are the
    derivatives with respect to the density, sigma and tau of this spin, ``vab`` the one with respect to sigma_ab, which
    couples to the density gradient of the other spin.
    """
    if fam == 4:
        ndB = 4
    else:
        ndB = 1
    B = B_buf[:ndB * k * n].reshape(ndB, k, n)
    for kk in range(k):
        f0 = 0.5 * w[kk] * vrho[kk]
        if fam == 1:
            for j in range(n):
                B[0, kk, j] = f0 * ao[0, kk, j]
        else:
            fs = 2.0 * w[kk] * vss[kk]
            fo = w[kk] * vab[kk]
            fx = fs * grad[0, kk] + fo * grad_other[0, kk]
            fy = fs * grad[1, kk] + fo * grad_other[1, kk]
            fz = fs * grad[2, kk] + fo * grad_other[2, kk]
            for j in range(n):
                B[0, kk, j] = f0 * ao[0, kk, j] + fx * ao[1, kk, j] + fy * ao[2, kk, j] + fz * ao[3, kk, j]
            if fam == 4:
                gt = 0.25 * w[kk] * vtau[kk]
                for c in range(3):
                    for j in range(n):
                        B[1 + c, kk, j] = gt * ao[1 + c, kk, j]
    np.dot(ao[:ndB].reshape(ndB * k, n).T, B.reshape(ndB * k, n), M)


@njit(parallel=True, **_NB)
def _xc3_kernel_spin(mode, nd, fam, coords, weights, dmat_a, dmat_b, factor_a, factor_b, has_factor, occupied,
                     sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_coef,
                     leaf_lo, leaf_hi, leaf_sh_ptr, leaf_sh,
                     macro_leaf_lo, macro_leaf_hi, macro_sh_ptr, macro_sh, macro_bf_ptr, macro_bf, store_ptr,
                     bin_ptr, bin_blocks, nthreads,
                     fids_x, coefs_x, fids_c, coefs_c,
                     cache_data, cache_ptr, use_cache,
                     rho_g, grad_g, tau_g, vrho_g, vsigma_g, vtau_g,
                     V_store, exc_M, nel_M, max_k, max_nb, max_nbM, ws, iws):
    """
    The spin-polarized counterpart of :func:`pyfock.Integrals.eval_xc_3_helpers._xc3_kernel`, with the same partition,
    schedule and modes (0: everything in one pass; 1: densities only; 2: potentials only). The basis functions of a leaf
    are evaluated once for both spins.

    ``rho_g[2, N]``, ``grad_g[2, 3, N]``, ``tau_g[2, N]``, ``vrho_g[2, N]``, ``vtau_g[2, N]`` are ordered alpha, beta and
    ``vsigma_g[3, N]`` aa, ab, bb; ``V_store[2, ...]`` and ``nel_M[2, ...]`` hold the two spins. ``occupied[s] = 0``
    marks a spin without electrons, whose density is not evaluated.
    """
    nsh = sh_coords.shape[0]
    kn = max_k * max_nb
    for t in prange(nthreads):
        w = ws[t]
        o = 0
        ao_buf = w[o:o + 4 * kn]
        o += 4 * kn
        B_buf = w[o:o + 4 * kn]
        o += 4 * kn
        F_buf = w[o:o + 4 * kn]
        o += 4 * kn
        Ds_buf = w[o:o + max_nb * max_nb]
        o += max_nb * max_nb
        M_buf = w[o:o + max_nb * max_nb]
        o += max_nb * max_nb
        D_buf = w[o:o + 2 * max_nbM * max_nbM]
        o += 2 * max_nbM * max_nbM
        V_buf = w[o:o + 2 * max_nbM * max_nbM]
        o += 2 * max_nbM * max_nbM
        pt = w[o:o + 29 * max_k]
        pos_in_macro = iws[t, :nsh]
        ridx = iws[t, nsh:nsh + max_nb]
        for jb in range(bin_ptr[t], bin_ptr[t + 1]):
            ib = bin_blocks[jb]
            p0 = macro_bf_ptr[ib]
            nbM = macro_bf_ptr[ib + 1] - p0
            D_M = D_buf[:2 * nbM * nbM].reshape(2, nbM, nbM)
            V_M = V_buf[:2 * nbM * nbM].reshape(2, nbM, nbM)
            off = 0
            for q in range(macro_sh_ptr[ib], macro_sh_ptr[ib + 1]):
                s = macro_sh[q]
                pos_in_macro[s] = off
                off += sh_nbf[s]
            for i in range(nbM):
                gi = macro_bf[p0 + i]
                for j in range(nbM):
                    gj = macro_bf[p0 + j]
                    D_M[0, i, j] = dmat_a[gi, gj]
                    D_M[1, i, j] = dmat_b[gi, gj]
            V_M[:] = 0.0
            exc_acc = 0.0
            nel_a = 0.0
            nel_b = 0.0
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
                    if mode == 1:
                        for spin in range(2):
                            for kk in range(k):
                                rho_g[spin, lo + kk] = 0.0
                                if fam >= 2:
                                    for c in range(3):
                                        grad_g[spin, c, lo + kk] = 0.0
                                if fam == 4:
                                    tau_g[spin, lo + kk] = 0.0
                    continue
                rho = pt[:2 * k].reshape(2, k)
                tau = pt[2 * k:4 * k].reshape(2, k)
                grad = pt[4 * k:10 * k].reshape(2, 3, k)
                sigma = pt[10 * k:13 * k].reshape(3, k)
                e = pt[13 * k:14 * k]
                vrho = pt[14 * k:16 * k].reshape(2, k)
                vsigma = pt[16 * k:19 * k].reshape(3, k)
                vtau = pt[19 * k:21 * k].reshape(2, k)
                wk = pt[21 * k:22 * k]
                work = pt[22 * k:29 * k].reshape(7, k)
                # ---- basis functions on the leaf
                if use_cache == 1:
                    c0 = cache_ptr[il]
                    ao = cache_data[c0:c0 + nd * k * n].reshape(nd, k, n)
                else:
                    ao = ao_buf[:nd * k * n].reshape(nd, k, n)
                    _eval_ao_block(coords, lo, k, leaf_sh, q0, nshb, sh_coords, sh_rcut2, sh_nprim, sh_expnts,
                                   sh_bf0, sh_nbf, sh_L, bf_lmn, bf_coef, nd, ao)
                # ---- densities of the two spins
                if mode != 2:
                    for spin in range(2):
                        if occupied[spin] == 0:
                            rho[spin] = 0.0
                            tau[spin] = 0.0
                            grad[spin] = 0.0
                            continue
                        if spin == 0:
                            factor = factor_a
                        else:
                            factor = factor_b
                        nocc = factor.shape[1]
                        if has_factor[spin] == 1 and density_from_orbitals(fam, n, nocc):
                            C = Ds_buf[:n * nocc].reshape(n, nocc)
                            for i in range(n):
                                gi = macro_bf[p0 + ridx[i]]
                                for j in range(nocc):
                                    C[i, j] = factor[gi, j]
                            _leaf_density_orbitals(fam, nd, k, n, ao, C, F_buf[:nd * k * nocc].reshape(nd, k, nocc),
                                                   rho[spin], grad[spin], tau[spin])
                        else:
                            Ds = Ds_buf[:n * n].reshape(n, n)
                            for i in range(n):
                                ri = ridx[i]
                                for j in range(n):
                                    Ds[i, j] = D_M[spin, ri, ridx[j]]
                            _leaf_density_matrix(fam, k, n, ao, Ds, F_buf, rho[spin], grad[spin], tau[spin])
                if mode == 1:
                    for spin in range(2):
                        for kk in range(k):
                            rho_g[spin, lo + kk] = rho[spin, kk]
                            if fam >= 2:
                                for c in range(3):
                                    grad_g[spin, c, lo + kk] = grad[spin, c, kk]
                            if fam == 4:
                                tau_g[spin, lo + kk] = tau[spin, kk]
                    continue
                # ---- functional
                for kk in range(k):
                    wk[kk] = weights[lo + kk]
                if mode == 0:
                    if fam >= 2:
                        for kk in range(k):
                            aa = 0.0
                            ab = 0.0
                            bb = 0.0
                            for c in range(3):
                                aa += grad[0, c, kk] * grad[0, c, kk]
                                ab += grad[0, c, kk] * grad[1, c, kk]
                                bb += grad[1, c, kk] * grad[1, c, kk]
                            sigma[0, kk] = aa
                            sigma[1, kk] = ab
                            sigma[2, kk] = bb
                    else:
                        sigma[:] = 0.0
                    if fam != 4:
                        tau[:] = 0.0
                    xc_native_eval_spin(fids_x, coefs_x, fids_c, coefs_c, rho, sigma, tau, e, vrho, vsigma, vtau, work)
                    for kk in range(k):
                        exc_acc += wk[kk] * e[kk]
                        nel_a += wk[kk] * rho[0, kk]
                        nel_b += wk[kk] * rho[1, kk]
                else:
                    for spin in range(2):
                        for kk in range(k):
                            vrho[spin, kk] = vrho_g[spin, lo + kk]
                            if fam >= 2:
                                for c in range(3):
                                    grad[spin, c, kk] = grad_g[spin, c, lo + kk]
                            if fam == 4:
                                vtau[spin, kk] = vtau_g[spin, lo + kk]
                    if fam >= 2:
                        for c in range(3):
                            for kk in range(k):
                                vsigma[c, kk] = vsigma_g[c, lo + kk]
                # ---- potentials
                M = M_buf[:n * n].reshape(n, n)
                for spin in range(2):
                    _leaf_potential(fam, k, n, ao, wk, vrho[spin], vsigma[2 * spin], vsigma[1], vtau[spin], grad[spin],
                                    grad[1 - spin], B_buf, M)
                    for i in range(n):
                        ri = ridx[i]
                        for j in range(n):
                            V_M[spin, ri, ridx[j]] += M[i, j]
            if mode != 1:
                base = store_ptr[ib]
                for spin in range(2):
                    for i in range(nbM):
                        for j in range(nbM):
                            V_store[spin, base + i * nbM + j] = V_M[spin, i, j]
            exc_M[ib] = exc_acc
            nel_M[0, ib] = nel_a
            nel_M[1, ib] = nel_b


def xc_workspace_size_spin(max_k, max_nb, max_nbM):
    """Doubles per thread the kernel needs (see the slicing at the top of its thread loop)."""
    return 12 * max_k * max_nb + 2 * max_nb * max_nb + 4 * max_nbM * max_nbM + 29 * max_k


@njit(parallel=True, **_NB)
def eval_functional_points_spin(fids_x, coefs_x, fids_c, coefs_c, rho, sigma, tau, e, vrho, vsigma, vtau):
    """:func:`xc_native_eval_spin` for any number of points, in blocks on the Numba threads."""
    n = rho.shape[1]
    size = 512
    nblocks = (n + size - 1) // size
    for b in prange(nblocks):
        i0 = b * size
        k = min(size, n - i0)
        buf = np.empty((22, k))
        for i in range(k):
            for s in range(2):
                buf[s, i] = rho[s, i0 + i]
                buf[5 + s, i] = tau[s, i0 + i]
            for s in range(3):
                buf[2 + s, i] = sigma[s, i0 + i]
        xc_native_eval_spin(fids_x, coefs_x, fids_c, coefs_c, buf[0:2], buf[2:5], buf[5:7], buf[7], buf[8:10],
                            buf[10:13], buf[13:15], buf[15:22])
        for i in range(k):
            e[i0 + i] = buf[7, i]
            for s in range(2):
                vrho[s, i0 + i] = buf[8 + s, i]
                vtau[s, i0 + i] = buf[13 + s, i]
            for s in range(3):
                vsigma[s, i0 + i] = buf[10 + s, i]
