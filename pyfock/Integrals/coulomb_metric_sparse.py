"""
The Coulomb metric ``V_PQ = (P|Q)`` of an auxiliary basis without the dense matrix: a sparse near field plus
exact multipole interactions for everything else.

Why
---
Density fitting needs the fitting coefficients ``c = V^-1 gamma``. The dense metric costs ``8 naux^2`` bytes
(58 GB for 1000 water molecules with def2-universal-jfit, 520 GB for 3000) and its Cholesky factorization
``naux^3 / 3`` operations, and for large systems the factorization also becomes unreliable: the largest
eigenvalue of ``V`` grows with the size of the system (the mutual repulsion of all auxiliary charges,
``~ N^(2/3)``) while the smallest one is a local property and stays where it is, so rounding errors of the
size ``eps * lambda_max * n`` reach the small pivots (and in the Cartesian representation of spherical
auxiliary functions ``P V P`` used so far the small pivots are exactly zero, kept positive only by a shift of
``1e-12``). This module replaces the dense matrix by an operator that is applied in ``O(naux)`` memory, for an
iterative solution of the fitting equations (:mod:`pyfock.Integrals.coulomb_metric_solver`).

How
---
Two auxiliary shells whose charge distributions do not overlap interact as two classical multipoles, and an
auxiliary Gaussian ``x^a y^b z^c exp(-q r^2)`` has only finitely many non-zero multipole moments about its own
centre (orders ``l <= a + b + c``; a spherical function of angular momentum ``l`` only order ``l``). The
interaction of two such shells on the atoms ``A`` and ``B`` is therefore given *exactly* by

    (P|Q) = sum_{lm, jk} M^P_lm T_{lm,jk}(R_B - R_A) M^Q_jk

(the bipolar expansion with the interaction tensor of :mod:`pyfock.Integrals.multipole_helpers`), up to the
``erfc``-type penetration error, which is below ``precision`` when

    |R_A - R_B| >= erfc^-1(precision / (Q_K Q_L)) sqrt(1/q_K + 1/q_L)

(``q``: smallest exponent of the shell, ``Q``: its largest "charge", coefficient times Gaussian volume; the
criterion of DF_algo=12). The metric is split accordingly, ``V = N + F``:

``F`` (far field, never stored)
    the multipole interaction of the auxiliary functions of *all* pairs of different atoms ``A != B`` that are at
    least ``rm_A + rm_B`` apart (``rm``: a radius of the order of the extent of the atom's multipole moments,
    which keeps the terms of the expansion from becoming much larger than the integrals themselves). Applying
    it to a vector needs the multipole moments of the fitted density on every atom,
    ``S_A[lm] = sum_{P on A} c_P M^P_lm``, one interaction tensor per pair of atoms, and the contraction of the
    local expansion on every atom with the moments of its functions.

``N`` (near field, stored as a sparse matrix in CSR form)
    * all shell pairs of the atom pairs closer than ``rm_A + rm_B`` (and of the same atom): the integrals;
    * the shell pairs of more distant atoms that do overlap by the criterion above: the integrals *minus*
      their multipole value, i.e. the penetration correction that ``F`` misses;
    * nothing for the shell pairs that do not overlap: their integrals are their multipole values.

    Classifying shell pair by shell pair instead of atom pair by atom pair matters: the tight functions of two
    atoms stop overlapping at a small fraction of the distance at which their most diffuse functions do
    (def2-universal-jfit, water: 2.1e8 stored elements for 3000 molecules instead of 1.1e9).

With ``sao=True`` the operator acts on the *spherical* auxiliary functions (``C V C^T`` with
``C = auxbasis.cart2sph_basis()``, never formed): the blocks are transformed shell by shell when they are stored.
This matrix is positive definite, with the smallest eigenvalue of the spherical fit (9.5e-4 for water clusters,
against exactly zero for ``P V P``).

The two-center integrals are evaluated by Rys quadrature, shell pair by shell pair, with the recurrences of the
three-center kernels (a two-center integral is a three-center one whose second orbital function has exponent
zero).
"""
from timeit import default_timer as timer

import numpy as np
import numba
from numba import njit, prange
from scipy.special import erfcinv

from .rys_attenuation import attenuation_theta, roots_attenuated
from .rys_helpers import Recur_3c2e_new
from .df_algo10_helpers import pack_basis_arrays, aux_shell_arrays, MAX_RYS_ROOTS
from .df_algo11_helpers import _bf_coef_table
from .parallel_helpers import fetch_increment
from . import multipole_helpers as mp

__all__ = ['SparseCoulombMetric', 'DEFAULT_PRECISION']

PI = 3.141592653589793

DEFAULT_PRECISION = 1e-13
"""Penetration error allowed for a shell pair treated by multipoles alone (relative to the interaction of two
unit charges at that distance). Tighter than the 1e-10 of the three-center far field of DF_algo=12: the
metric is cheap, and its errors enter the fitted energy through all pairs of auxiliary functions."""

_TABLES = {}


def _table(lmax):
    """Real addition coefficients for two expansions of order ``<= lmax`` (cached)."""
    key = int(lmax)
    if key not in _TABLES:
        _TABLES[key] = mp.translation_table(key, key)
    return _TABLES[key]


# ----------------------------------------------------------------------------------------
# Two-center integrals of one shell pair
# ----------------------------------------------------------------------------------------
@njit(nogil=True, cache=True, fastmath=True, error_model='numpy', boundscheck=False)
def _shell_pair_block(K, L, coords, lmn, nprim, expnts, coef, off, nbf, lsh, roots, weights, gx, gy, gz, tmp, blk,
                      omega2=0.0):
    """``blk[ia, ic] = (a|c)`` for the Cartesian functions ``a`` of auxiliary shell ``K`` and ``c`` of shell
    ``L`` (Rys quadrature; ``coef``: contraction coefficient times the norms, per function and primitive;
    ``omega2 > 0``: of the operator ``erf(omega r) / r``)."""
    nA = nbf[K]
    nC = nbf[L]
    a0 = off[K]
    c0 = off[L]
    lA = lsh[K]
    lC = lsh[L]
    Ax = coords[a0, 0]
    Ay = coords[a0, 1]
    Az = coords[a0, 2]
    Cx = coords[c0, 0]
    Cy = coords[c0, 1]
    Cz = coords[c0, 2]
    rsq = (Ax - Cx) ** 2 + (Ay - Cy) ** 2 + (Az - Cz) ** 2
    nroots = (lA + lC) // 2 + 1
    for ia in range(nA):
        for ic in range(nC):
            blk[ia, ic] = 0.0
    for ip in range(nprim[a0]):
        alpha = expnts[a0, ip]
        for kp in range(nprim[c0]):
            gam = expnts[c0, kp]
            rho = alpha * gam / (alpha + gam)
            roots_attenuated(nroots, rho * rsq, attenuation_theta(rho, omega2), roots, weights)
            pref = 2.0 * np.sqrt(rho / PI)
            gsq = np.sqrt(alpha * gam)
            for ia in range(nA):
                for ic in range(nC):
                    tmp[ia, ic] = 0.0
            for ir in range(nroots):
                t = roots[ir]
                Recur_3c2e_new(gx, t, lA, 0, lC, 0, Ax, Ax, Cx, 0.0, alpha, 0.0, gam, 0.0, alpha, gam, 0.0, gsq)
                Recur_3c2e_new(gy, t, lA, 0, lC, 0, Ay, Ay, Cy, 0.0, alpha, 0.0, gam, 0.0, alpha, gam, 0.0, gsq)
                Recur_3c2e_new(gz, t, lA, 0, lC, 0, Az, Az, Cz, 0.0, alpha, 0.0, gam, 0.0, alpha, gam, 0.0, gsq)
                w = pref * weights[ir]
                for ia in range(nA):
                    ax = lmn[a0 + ia, 0]
                    ay = lmn[a0 + ia, 1]
                    az = lmn[a0 + ia, 2]
                    for ic in range(nC):
                        tmp[ia, ic] += w * gx[ax, lmn[c0 + ic, 0]] * gy[ay, lmn[c0 + ic, 1]] * gz[az, lmn[c0 + ic, 2]]
            for ia in range(nA):
                ca = coef[a0 + ia, ip]
                for ic in range(nC):
                    blk[ia, ic] += ca * coef[c0 + ic, kp] * tmp[ia, ic]


@njit(nogil=True, cache=True, fastmath=True, error_model='numpy', boundscheck=False)
def _to_work(K, L, nbf, lsh, sao, c2s, blk, half, out):
    """``out = T_K blk T_L^T`` (the block over the spherical functions) with ``sao``, else ``out = blk``.
    Returns the numbers of rows and columns of ``out``."""
    nA = nbf[K]
    nC = nbf[L]
    if not sao:
        for ia in range(nA):
            for ic in range(nC):
                out[ia, ic] = blk[ia, ic]
        return nA, nC
    lA = lsh[K]
    lC = lsh[L]
    mA = 2 * lA + 1
    mC = 2 * lC + 1
    for i in range(mA):
        for ic in range(nC):
            s = 0.0
            for ia in range(nA):
                s += c2s[lA, i, ia] * blk[ia, ic]
            half[i, ic] = s
    for i in range(mA):
        for j in range(mC):
            s = 0.0
            for ic in range(nC):
                s += half[i, ic] * c2s[lC, j, ic]
            out[i, j] = s
    return mA, mC


# ----------------------------------------------------------------------------------------
# Near field: structure and values
# ----------------------------------------------------------------------------------------
@njit(parallel=True, cache=True, error_model='numpy', nogil=True)
def _count_near(nb_ptr, nb_idx, nb_dist, atom_shell_ptr, atom_shells, sh_type, rc_tab, rm_atom, nw_sh, sh_nnz,
                sh_nshell):
    """Per shell ``K``: the number of working functions (``sh_nnz``) and of shells (``sh_nshell``) in its
    stored near field."""
    natoms = nb_ptr.shape[0] - 1
    for a in prange(natoms):
        for s in range(atom_shell_ptr[a], atom_shell_ptr[a + 1]):
            K = atom_shells[s]
            tK = sh_type[K]
            cnt = 0
            nsh = 0
            for q in range(nb_ptr[a], nb_ptr[a + 1]):
                b = nb_idx[q]
                d = nb_dist[q]
                explicit = d < rm_atom[a] + rm_atom[b]
                for s2 in range(atom_shell_ptr[b], atom_shell_ptr[b + 1]):
                    L = atom_shells[s2]
                    if explicit or d < rc_tab[tK, sh_type[L]]:
                        cnt += nw_sh[L]
                        nsh += 1
            sh_nnz[K] = cnt
            sh_nshell[K] = nsh


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _fill_near(order, counter, nthreads, nb_ptr, nb_idx, nb_dist, atom_coords, atom_lmax, atom_shell_ptr, atom_shells,
               sh_type, rc_tab, rm_atom, nw_sh, woff, indptr, indices, data,
               coords, lmn, nprim, expnts, coef, off, nbf, lsh, momc, sao, c2s, proj,
               n_big, pair_off, ent_LM, ent_coef, lmax, diag_cart):
    """
    Column indices and values of the stored near field, the atoms ``order`` taken one at a time from the shared
    ``counter`` (every atom writes the rows of its own functions only). For a pair of atoms at least
    ``rm_A + rm_B`` apart the multipole value of the block is subtracted (see the module docstring).
    ``diag_cart`` receives the diagonal of the metric over the Cartesian functions (of ``P V P`` with ``sao``).
    """
    natoms = order.shape[0]
    ncmax = (lmax + 1) * (lmax + 2) // 2
    nwmax = max(ncmax, 2 * lmax + 1)
    n_small = (lmax + 1) * (lmax + 1)
    n_irr = (2 * lmax + 1) * (2 * lmax + 1)
    roots = np.zeros((nthreads, MAX_RYS_ROOTS))
    weights = np.zeros((nthreads, MAX_RYS_ROOTS))
    gx = np.zeros((nthreads, lmax + 1, lmax + 1))
    gy = np.zeros((nthreads, lmax + 1, lmax + 1))
    gz = np.zeros((nthreads, lmax + 1, lmax + 1))
    tmp = np.zeros((nthreads, ncmax, ncmax))
    blk = np.zeros((nthreads, ncmax, ncmax))
    half = np.zeros((nthreads, nwmax, ncmax))
    wblk = np.zeros((nthreads, nwmax, nwmax))
    IR = np.zeros((nthreads, n_irr))
    Tt = np.zeros((nthreads, n_small, n_small))
    MT = np.zeros((nthreads, ncmax, n_small))
    for tid in prange(nthreads):
        while True:
            w = fetch_increment(counter)
            if w >= natoms:
                break
            a = order[w]
            la = atom_lmax[a]
            for s in range(atom_shell_ptr[a], atom_shell_ptr[a + 1]):
                K = atom_shells[s]
                tK = sh_type[K]
                a0 = off[K]
                nA = nbf[K]
                lK = lsh[K]
                nlmK = (lK + 1) * (lK + 1)
                wK = woff[K]
                col = 0
                for q in range(nb_ptr[a], nb_ptr[a + 1]):
                    b = nb_idx[q]
                    d = nb_dist[q]
                    explicit = d < rm_atom[a] + rm_atom[b]
                    have_T = False
                    for s2 in range(atom_shell_ptr[b], atom_shell_ptr[b + 1]):
                        L = atom_shells[s2]
                        if not (explicit or d < rc_tab[tK, sh_type[L]]):
                            continue
                        c0 = off[L]
                        nC = nbf[L]
                        lL = lsh[L]
                        _shell_pair_block(K, L, coords, lmn, nprim, expnts, coef, off, nbf, lsh, roots[tid],
                                          weights[tid], gx[tid], gy[tid], gz[tid], tmp[tid], blk[tid])
                        if not explicit:
                            # the multipole value of the block, which the far field supplies
                            if not have_T:
                                lb = atom_lmax[b]
                                mp.irregular_harmonics(atom_coords[b, 0] - atom_coords[a, 0],
                                                       atom_coords[b, 1] - atom_coords[a, 1],
                                                       atom_coords[b, 2] - atom_coords[a, 2], la + lb, IR[tid])
                                mp.interaction_tensor(IR[tid], la, lb, n_big, pair_off, ent_LM, ent_coef, Tt[tid])
                                have_T = True
                            nlmL = (lL + 1) * (lL + 1)
                            for ia in range(nA):
                                for jk in range(nlmL):
                                    acc = 0.0
                                    for lm in range(nlmK):
                                        acc += momc[a0 + ia, lm] * Tt[tid, lm, jk]
                                    MT[tid, ia, jk] = acc
                            for ia in range(nA):
                                for ic in range(nC):
                                    acc = 0.0
                                    for jk in range(nlmL):
                                        acc += MT[tid, ia, jk] * momc[c0 + ic, jk]
                                    blk[tid, ia, ic] -= acc
                        if K == L:
                            # diagonal of the metric over the Cartesian functions (Schwarz bounds of the fit)
                            if sao and lK >= 2:
                                for ia in range(nA):
                                    acc = 0.0
                                    for i in range(nA):
                                        t = 0.0
                                        for j in range(nA):
                                            t += blk[tid, i, j] * proj[lK, ia, j]
                                        acc += proj[lK, ia, i] * t
                                    diag_cart[a0 + ia] = acc
                            else:
                                for ia in range(nA):
                                    diag_cart[a0 + ia] = blk[tid, ia, ia]
                        nr, nc = _to_work(K, L, nbf, lsh, sao, c2s, blk[tid], half[tid], wblk[tid])
                        wL = woff[L]
                        for i in range(nr):
                            base = indptr[wK + i] + col
                            for j in range(nc):
                                indices[base + j] = wL + j
                                data[base + j] = wblk[tid, i, j]
                        col += nc


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _csr_matvec(indptr, indices, data, x, y):
    """``y = A x`` for a CSR matrix, in parallel over blocks of rows."""
    n = y.shape[0]
    nblk = (n + 63) // 64
    for blk in prange(nblk):
        for i in range(blk * 64, min(n, (blk + 1) * 64)):
            s = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                s += data[k] * x[indices[k]]
            y[i] = s


# ----------------------------------------------------------------------------------------
# Far field
# ----------------------------------------------------------------------------------------
@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _atom_moments(x, mom, fn_atom_ptr, fn_of_atom, atom_nlm, S):
    """``S[A, lm] = sum_{P on A} x_P M^P_lm``."""
    natoms = S.shape[0]
    for a in prange(natoms):
        nlm = atom_nlm[a]
        for lm in range(S.shape[1]):
            S[a, lm] = 0.0
        for q in range(fn_atom_ptr[a], fn_atom_ptr[a + 1]):
            p = fn_of_atom[q]
            xp = x[p]
            for lm in range(nlm):
                S[a, lm] += xp * mom[p, lm]


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _far_local(S, atom_coords, atom_lmax, rm_atom, n_big, pair_off, ent_LM, ent_coef, sign, lmax, nthreads, L_thr, Lloc):
    """
    ``Lloc[A, lm] = sum_{B far from A} sum_jk T_{lm,jk}(R_B - R_A) S[B, jk]``: the local expansion, at every
    atom, of the potential of the multipoles of all atoms at least ``rm_A + rm_B`` away.

    The sources ``B`` are the outer loop: their moments are first contracted with the addition coefficients,
    ``Y[lm, LM] = sum_jk (-1)^j A^{LM}_{lm,jk} S_B[jk]``, so that every pair of atoms costs the irregular
    harmonics of its distance vector and one contraction with them; ``Y`` of one source stays in the cache
    while the targets are visited. Every thread accumulates into its own copy (``L_thr``), and the copies are
    summed in thread order.
    """
    natoms = S.shape[0]
    n_small = (lmax + 1) * (lmax + 1)
    n_irr = (2 * lmax + 1) * (2 * lmax + 1)
    for tid in prange(nthreads):
        Y = np.zeros((n_small, n_irr))
        IR = np.zeros(n_irr)
        Lt = L_thr[tid]
        for a in range(natoms):
            for lm in range(n_small):
                Lt[a, lm] = 0.0
        for b in range(tid, natoms, nthreads):
            lb = atom_lmax[b]
            nsb = (lb + 1) * (lb + 1)
            empty = True
            for lm in range(n_small):
                for LM in range(n_irr):
                    Y[lm, LM] = 0.0
                for jk in range(nsb):
                    v = sign[jk] * S[b, jk]
                    if v == 0.0:
                        continue
                    empty = False
                    pidx = lm * n_big + jk
                    for e in range(pair_off[pidx], pair_off[pidx + 1]):
                        Y[lm, ent_LM[e]] += ent_coef[e] * v
            if empty:
                continue
            bx = atom_coords[b, 0]
            by = atom_coords[b, 1]
            bz = atom_coords[b, 2]
            rb = rm_atom[b]
            for a in range(natoms):
                dx = bx - atom_coords[a, 0]
                dy = by - atom_coords[a, 1]
                dz = bz - atom_coords[a, 2]
                rr = rm_atom[a] + rb
                if a == b or dx * dx + dy * dy + dz * dz < rr * rr:
                    continue
                la = atom_lmax[a]
                nsa = (la + 1) * (la + 1)
                nirr = (la + lb + 1) * (la + lb + 1)
                mp.irregular_harmonics(dx, dy, dz, la + lb, IR)
                for lm in range(nsa):
                    acc = 0.0
                    for LM in range(nirr):
                        acc += IR[LM] * Y[lm, LM]
                    Lt[a, lm] += acc
    for a in prange(natoms):
        for lm in range(n_small):
            acc = 0.0
            for t in range(nthreads):
                acc += L_thr[t, a, lm]
            Lloc[a, lm] = acc


_FAR_BATCH = 32
SQRT2 = 1.4142135623730951


@njit(cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _irregular_batch(x, y, z, lmax, nb, inv, out):
    """:func:`pyfock.Integrals.multipole_helpers.irregular_harmonics` for ``nb`` vectors at once:
    ``out[lm, t] = I_lm(x[t], y[t], z[t])``. The loops over the vectors are the inner ones, so every step of
    the recurrence is one vector operation."""
    for t in range(nb):
        rr = x[t] * x[t] + y[t] * y[t] + z[t] * z[t]
        inv[t] = 1.0 / rr
        out[0, t] = np.sqrt(inv[t])
    if lmax == 0:
        return
    for t in range(nb):
        s = inv[t] * out[0, t]
        out[1, t] = -y[t] * s * SQRT2
        out[2, t] = z[t] * s
        out[3, t] = -x[t] * s * SQRT2
    for l in range(2, lmax + 1):
        base = l * l + l
        pbase = (l - 1) * (l - 1) + (l - 1)
        ppbase = (l - 2) * (l - 2) + (l - 2)
        f = 2.0 * l - 1.0
        for t in range(nb):
            re_p = out[pbase + (l - 1), t]
            im_p = out[pbase - (l - 1), t]
            ft = f * inv[t]
            out[base + l, t] = -ft * (x[t] * re_p - y[t] * im_p)
            out[base - l, t] = -ft * (x[t] * im_p + y[t] * re_p)
        for m in range(0, l):
            if l - 2 >= m:
                c2 = float((l - 1) * (l - 1) - m * m)
                for t in range(nb):
                    out[base + m, t] = (f * z[t] * out[pbase + m, t] - c2 * out[ppbase + m, t]) * inv[t]
                if m > 0:
                    for t in range(nb):
                        out[base - m, t] = (f * z[t] * out[pbase - m, t] - c2 * out[ppbase - m, t]) * inv[t]
            else:
                for t in range(nb):
                    out[base + m, t] = f * z[t] * out[pbase + m, t] * inv[t]
                if m > 0:
                    for t in range(nb):
                        out[base - m, t] = f * z[t] * out[pbase - m, t] * inv[t]


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _far_local_batched(S, atom_coords, atom_lmax, rm_atom, grp_ptr, grp_l, n_big, pair_off, ent_LM, ent_coef, sign,
                       lmax, nthreads, L_thr, Lloc):
    """
    :func:`_far_local` with the target atoms taken in batches of ``_FAR_BATCH``: the irregular harmonics of a
    batch of source-target vectors and the contraction with the source's table are evaluated with the loop
    over the batch innermost, i.e. as vector operations (eight targets per instruction with AVX-512), instead
    of one short scalar loop per pair of atoms. The atoms must be sorted by their highest angular momentum:
    group ``g`` holds the atoms ``grp_ptr[g]:grp_ptr[g + 1]`` with ``atom_lmax = grp_l[g]``, so that a batch
    has one set of loop bounds. A pair that is too close (or the atom itself) is evaluated for a dummy vector
    and given the weight zero.
    """
    natoms = S.shape[0]
    n_small = (lmax + 1) * (lmax + 1)
    n_irr = (2 * lmax + 1) * (2 * lmax + 1)
    B = _FAR_BATCH
    ngroups = grp_l.shape[0]
    for tid in prange(nthreads):
        Y = np.zeros((n_small, n_irr))
        IR = np.zeros((n_irr, B))
        dx = np.zeros(B)
        dy = np.zeros(B)
        dz = np.zeros(B)
        inv = np.zeros(B)
        w = np.zeros(B)
        acc = np.zeros(B)
        Lt = L_thr[tid]
        for a in range(natoms):
            for lm in range(n_small):
                Lt[a, lm] = 0.0
        for b in range(tid, natoms, nthreads):
            lb = atom_lmax[b]
            nsb = (lb + 1) * (lb + 1)
            empty = True
            for lm in range(n_small):
                for LM in range(n_irr):
                    Y[lm, LM] = 0.0
                for jk in range(nsb):
                    v = sign[jk] * S[b, jk]
                    if v == 0.0:
                        continue
                    empty = False
                    pidx = lm * n_big + jk
                    for e in range(pair_off[pidx], pair_off[pidx + 1]):
                        Y[lm, ent_LM[e]] += ent_coef[e] * v
            if empty:
                continue
            bx = atom_coords[b, 0]
            by = atom_coords[b, 1]
            bz = atom_coords[b, 2]
            rb = rm_atom[b]
            for g in range(ngroups):
                la = grp_l[g]
                for t0 in range(grp_ptr[g], grp_ptr[g + 1], B):
                    nb = min(B, grp_ptr[g + 1] - t0)
                    nfar = 0
                    for t in range(nb):
                        a = t0 + t
                        ex = bx - atom_coords[a, 0]
                        ey = by - atom_coords[a, 1]
                        ez = bz - atom_coords[a, 2]
                        rr = rm_atom[a] + rb
                        if a != b and ex * ex + ey * ey + ez * ez >= rr * rr:
                            dx[t] = ex
                            dy[t] = ey
                            dz[t] = ez
                            w[t] = 1.0
                            nfar += 1
                        else:
                            dx[t] = 1.0
                            dy[t] = 0.0
                            dz[t] = 0.0
                            w[t] = 0.0
                    if nfar == 0:
                        continue
                    _irregular_batch(dx, dy, dz, la + lb, nb, inv, IR)
                    for l in range(la + 1):
                        # the row of a function of order l couples to the harmonics of the orders l .. l + lb
                        lo = l * l
                        hi = (l + lb + 1) * (l + lb + 1)
                        for lm in range(l * l, (l + 1) * (l + 1)):
                            for t in range(nb):
                                acc[t] = 0.0
                            for LM in range(lo, hi):
                                yv = Y[lm, LM]
                                for t in range(nb):
                                    acc[t] += IR[LM, t] * yv
                            for t in range(nb):
                                Lt[t0 + t, lm] += w[t] * acc[t]
    for a in prange(natoms):
        for lm in range(n_small):
            s = 0.0
            for t in range(nthreads):
                s += L_thr[t, a, lm]
            Lloc[a, lm] = s


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _far_local_blocks(S, atom_coords, atom_lmax, rm_atom, grp_ptr, grp_l, blk_atom_ptr, blk_atoms, n_big, pair_off,
                      ent_LM, ent_coef, sign, lmax, nthreads, Lz):
    """
    The far-field local expansions of :func:`_far_local_batched`, kept apart by the block of the source atom:
    ``Lz[J, A, lm] = sum_{B in block J, far from A} sum_jk T_{lm,jk}(R_B - R_A) S[B, jk]`` (atoms sorted by
    angular momentum as there; block ``J`` has the atoms ``blk_atoms[blk_atom_ptr[J]:blk_atom_ptr[J + 1]]``).
    With ``S`` the atomic moments of one vector per block (each supported on its block) this is the far field
    of every one of these vectors, at the cost of one application of the far field. Every thread works on
    whole blocks, so no two threads write the same part of ``Lz``.
    """
    n_small = (lmax + 1) * (lmax + 1)
    n_irr = (2 * lmax + 1) * (2 * lmax + 1)
    B = _FAR_BATCH
    ngroups = grp_l.shape[0]
    nblk = blk_atom_ptr.shape[0] - 1
    natoms = S.shape[0]
    for tid in prange(nthreads):
        Y = np.zeros((n_small, n_irr))
        IR = np.zeros((n_irr, B))
        dx = np.zeros(B)
        dy = np.zeros(B)
        dz = np.zeros(B)
        inv = np.zeros(B)
        w = np.zeros(B)
        acc = np.zeros(B)
        for J in range(tid, nblk, nthreads):
            LJ = Lz[J]
            for a in range(natoms):
                for lm in range(n_small):
                    LJ[a, lm] = 0.0
            for q in range(blk_atom_ptr[J], blk_atom_ptr[J + 1]):
                b = blk_atoms[q]
                lb = atom_lmax[b]
                nsb = (lb + 1) * (lb + 1)
                empty = True
                for lm in range(n_small):
                    for LM in range(n_irr):
                        Y[lm, LM] = 0.0
                    for jk in range(nsb):
                        v = sign[jk] * S[b, jk]
                        if v == 0.0:
                            continue
                        empty = False
                        pidx = lm * n_big + jk
                        for e in range(pair_off[pidx], pair_off[pidx + 1]):
                            Y[lm, ent_LM[e]] += ent_coef[e] * v
                if empty:
                    continue
                bx = atom_coords[b, 0]
                by = atom_coords[b, 1]
                bz = atom_coords[b, 2]
                rb = rm_atom[b]
                for g in range(ngroups):
                    la = grp_l[g]
                    for t0 in range(grp_ptr[g], grp_ptr[g + 1], B):
                        nb = min(B, grp_ptr[g + 1] - t0)
                        nfar = 0
                        for t in range(nb):
                            a = t0 + t
                            ex = bx - atom_coords[a, 0]
                            ey = by - atom_coords[a, 1]
                            ez = bz - atom_coords[a, 2]
                            rr = rm_atom[a] + rb
                            if a != b and ex * ex + ey * ey + ez * ez >= rr * rr:
                                dx[t] = ex
                                dy[t] = ey
                                dz[t] = ez
                                w[t] = 1.0
                                nfar += 1
                            else:
                                dx[t] = 1.0
                                dy[t] = 0.0
                                dz[t] = 0.0
                                w[t] = 0.0
                        if nfar == 0:
                            continue
                        _irregular_batch(dx, dy, dz, la + lb, nb, inv, IR)
                        for l in range(la + 1):
                            lo = l * l
                            hi = (l + lb + 1) * (l + lb + 1)
                            for lm in range(l * l, (l + 1) * (l + 1)):
                                for t in range(nb):
                                    acc[t] = 0.0
                                for LM in range(lo, hi):
                                    yv = Y[lm, LM]
                                    for t in range(nb):
                                        acc[t] += IR[LM, t] * yv
                                for t in range(nb):
                                    LJ[t0 + t, lm] += w[t] * acc[t]


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _add_far(Lloc, mom, fn_atom, atom_nlm, y):
    """``y_P += sum_lm M^P_lm Lloc[atom(P), lm]``."""
    n = y.shape[0]
    nblk = (n + 255) // 256
    for blk in prange(nblk):
        for p in range(blk * 256, min(n, (blk + 1) * 256)):
            a = fn_atom[p]
            acc = 0.0
            for lm in range(atom_nlm[a]):
                acc += mom[p, lm] * Lloc[a, lm]
            y[p] += acc


# ----------------------------------------------------------------------------------------
# Dense blocks (the local problems of the preconditioner)
# ----------------------------------------------------------------------------------------
@njit(nogil=True, cache=True, fastmath=True, error_model='numpy', boundscheck=False)
def _dense_shells(shells, coords, lmn, nprim, expnts, coef, off, nbf, lsh, sao, c2s, nw_sh, roots, weights, gx, gy, gz,
                  tmp, blk, half, wblk, out):
    """The metric over the working functions of the shells ``shells`` (in that order), ``out[:m, :m]``."""
    ns = shells.shape[0]
    ro = 0
    for i in range(ns):
        K = shells[i]
        co = 0
        for j in range(i + 1):
            L = shells[j]
            _shell_pair_block(K, L, coords, lmn, nprim, expnts, coef, off, nbf, lsh, roots, weights, gx, gy, gz, tmp, blk)
            nr, nc = _to_work(K, L, nbf, lsh, sao, c2s, blk, half, wblk)
            for r in range(nr):
                for c in range(nc):
                    out[ro + r, co + c] = wblk[r, c]
                    out[co + c, ro + r] = wblk[r, c]
            co += nw_sh[L]
        ro += nw_sh[K]
    return ro


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _dense_domains(order, counter, nthreads, dom_ptr, dom_shells, mat_off, dom_n, coords, lmn, nprim, expnts, coef, off,
                   nbf, lsh, sao, c2s, nw_sh, lmax, invert, mats, info):
    """
    The metric of every domain (the working functions of its shells ``dom_shells[dom_ptr[d]:dom_ptr[d+1]]``,
    in that order) at ``mats[mat_off[d]:mat_off[d] + n_d^2]``, row-major; with ``invert`` its inverse
    (through the Cholesky factorization: ``info[d] = 1`` when the block is not positive definite, and the
    block is then left as the metric). The domains are taken one at a time from the shared ``counter``.
    """
    ndom = order.shape[0]
    ncmax = (lmax + 1) * (lmax + 2) // 2
    nwmax = max(ncmax, 2 * lmax + 1)
    roots = np.zeros((nthreads, MAX_RYS_ROOTS))
    weights = np.zeros((nthreads, MAX_RYS_ROOTS))
    gx = np.zeros((nthreads, lmax + 1, lmax + 1))
    gy = np.zeros((nthreads, lmax + 1, lmax + 1))
    gz = np.zeros((nthreads, lmax + 1, lmax + 1))
    tmp = np.zeros((nthreads, ncmax, ncmax))
    blk = np.zeros((nthreads, ncmax, ncmax))
    half = np.zeros((nthreads, nwmax, ncmax))
    wblk = np.zeros((nthreads, nwmax, nwmax))
    for tid in prange(nthreads):
        while True:
            w = fetch_increment(counter)
            if w >= ndom:
                break
            d = order[w]
            n = dom_n[d]
            A = mats[mat_off[d]:mat_off[d] + n * n].reshape((n, n))
            _dense_shells(dom_shells[dom_ptr[d]:dom_ptr[d + 1]], coords, lmn, nprim, expnts, coef, off, nbf, lsh, sao,
                          c2s, nw_sh, roots[tid], weights[tid], gx[tid], gy[tid], gz[tid], tmp[tid], blk[tid],
                          half[tid], wblk[tid], A)
            if invert:
                ok = True
                # Cholesky factorization A = L L^T (lower), in place in a copy
                Lf = A.copy()
                for j in range(n):
                    s = Lf[j, j]
                    for k in range(j):
                        s -= Lf[j, k] * Lf[j, k]
                    if not s > 0.0:
                        ok = False
                        break
                    piv = np.sqrt(s)
                    Lf[j, j] = piv
                    for i in range(j + 1, n):
                        t = Lf[i, j]
                        for k in range(j):
                            t -= Lf[i, k] * Lf[j, k]
                        Lf[i, j] = t / piv
                if not ok:
                    info[d] = 1
                    continue
                # inverse of L (lower), then A^-1 = L^-T L^-1
                for j in range(n):
                    Lf[j, j] = 1.0 / Lf[j, j]
                    for i in range(j + 1, n):
                        t = 0.0
                        for k in range(j, i):
                            t -= Lf[i, k] * Lf[k, j]
                        Lf[i, j] = t / Lf[i, i]
                for i in range(n):
                    for j in range(i + 1):
                        t = 0.0
                        for k in range(i, n):
                            t += Lf[k, i] * Lf[k, j]
                        A[i, j] = t
                        A[j, i] = t


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------
def _aux_atoms(aux_coords, aux_off):
    """Atom of every auxiliary shell (shells sharing a centre) and the coordinates of these atoms."""
    centers = np.ascontiguousarray(aux_coords[aux_off])
    _, first, inv = np.unique(np.round(centers, 8), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    # number the atoms in the order of their first shell, so that the functions of the basis stay ordered by atom
    rank = np.argsort(np.argsort(first))
    sh_atom = rank[inv].astype(np.int64)
    natoms = int(sh_atom.max()) + 1 if sh_atom.size else 0
    coords = np.zeros((natoms, 3))
    coords[sh_atom] = centers
    return sh_atom, coords


class SparseCoulombMetric:
    """
    The Coulomb metric of ``auxbasis`` as an operator (see the module docstring): stored near field in CSR
    form, exact multipoles for the rest.

    Parameters
    ----------
    auxbasis : Basis
    sao : bool
        Work in the spherical auxiliary functions (``C V C^T``) instead of the Cartesian ones.
    precision : float
        Penetration error allowed for a shell pair without a stored block.
    ncores : int, optional
        Threads (default: those Numba currently uses).

    Attributes
    ----------
    n : int
        Dimension of the operator (number of spherical functions with ``sao``, else of Cartesian ones).
    naux : int
        Number of Cartesian auxiliary functions.
    indptr, indices, data : ndarray
        The near field in CSR form (``n x n``, symmetric, columns sorted).
    diag_cart : (naux,) ndarray
        Diagonal of the metric over the Cartesian functions (of the projected metric ``P V P`` with ``sao``).
    timings : dict
    """

    def __init__(self, auxbasis, sao=False, precision=DEFAULT_PRECISION, ncores=None, multipole_radius=1.0):
        t_start = timer()
        self.auxbasis = auxbasis
        self.sao = bool(sao)
        self.precision = float(precision)
        self.nthreads = int(numba.get_num_threads() if ncores is None else max(1, int(ncores)))
        apacked = pack_basis_arrays(auxbasis)
        (self.coords, _, self.lmn, self.nprim, _, _, self.expnts) = apacked
        self.coef = _bf_coef_table(auxbasis, apacked)
        self.off, self.nbf, self.lsh = aux_shell_arrays(auxbasis)
        nsh = int(self.off.shape[0])
        self.naux = int(auxbasis.bfs_nao)
        self.lmax = int(self.lsh.max()) if nsh else 0
        lmax = self.lmax
        if 2 * lmax // 2 + 1 > MAX_RYS_ROOTS:
            raise ValueError('The auxiliary angular momentum is too high for the tabulated Rys roots.')
        from ..Basis import Basis
        ncmax = (lmax + 1) * (lmax + 2) // 2
        self.c2s = np.zeros((lmax + 1, 2 * lmax + 1, ncmax))
        self.proj = np.zeros((lmax + 1, ncmax, ncmax))
        for l in range(lmax + 1):
            T = np.asarray(Basis.cart2sph(l), dtype=np.float64)
            self.c2s[l, :T.shape[0], :T.shape[1]] = T
            self.proj[l, :T.shape[1], :T.shape[1]] = np.linalg.pinv(T) @ T if l >= 2 else np.eye(T.shape[1])
        self.nw_sh = np.ascontiguousarray(2 * self.lsh + 1 if self.sao else self.nbf, dtype=np.int64)
        self.woff = np.zeros(nsh + 1, dtype=np.int64)
        self.woff[1:] = np.cumsum(self.nw_sh)
        self.n = int(self.woff[-1])

        # ---- atoms, shell classes, multipole radii
        from .df_algo12_helpers import _aux_moments, _aux_charges
        self.sh_atom, self.atom_coords = _aux_atoms(self.coords, self.off)
        natoms = int(self.atom_coords.shape[0])
        self.natoms = natoms
        order = np.argsort(self.sh_atom, kind='stable')
        self.atom_shells = np.ascontiguousarray(order, dtype=np.int64)
        self.atom_shell_ptr = np.zeros(natoms + 1, dtype=np.int64)
        self.atom_shell_ptr[1:] = np.cumsum(np.bincount(self.sh_atom, minlength=natoms))
        self.atom_lmax = np.zeros(natoms, dtype=np.int64)
        np.maximum.at(self.atom_lmax, self.sh_atom, self.lsh)
        self.atom_nlm = np.ascontiguousarray((self.atom_lmax + 1) ** 2, dtype=np.int64)
        qmin, Qmax = _aux_charges(apacked, self.coef, self.off, self.nbf, self.lsh)
        self.sh_qmin, self.sh_Qmax = qmin, Qmax
        keys = np.stack([Qmax, qmin], axis=1)
        uniq, sh_type = np.unique(keys, axis=0, return_inverse=True)
        self.sh_type = np.ascontiguousarray(np.asarray(sh_type).reshape(-1), dtype=np.int64)
        tcap = float(erfcinv(1e-16))
        with np.errstate(divide='ignore', invalid='ignore'):
            x = self.precision / np.maximum(uniq[:, 0][:, None] * uniq[:, 0][None, :], 1e-300)
            t = np.where(x < 1.0, erfcinv(np.clip(x, 1e-300, 1.0)), 0.0)
        t = np.minimum(t, tcap)
        self.rc_tab = np.ascontiguousarray(t * np.sqrt(1.0 / uniq[:, 1][:, None] + 1.0 / uniq[:, 1][None, :]))
        # the radius below which the multipole terms of an atom's functions are not used: the extent of the
        # moments of its most extended shell, sqrt((2l + 1) / (2 q))
        rm_sh = float(multipole_radius) * np.sqrt((2.0 * self.lsh + 1.0) / (2.0 * qmin))
        self.rm_atom = np.zeros(natoms)
        np.maximum.at(self.rm_atom, self.sh_atom, rm_sh)

        # ---- moments of the functions about their atoms (Cartesian, and in the working representation)
        self.n_small = (lmax + 1) ** 2
        self.momc = _aux_moments(auxbasis, apacked, self.coef, self.off, self.nbf, self.lsh, False,
                                 np.zeros((2, 3, 3)))
        if self.sao:
            self.mom = np.zeros((self.n, self.n_small))
            for l in range(lmax + 1):
                sel = np.flatnonzero(self.lsh == l)
                if sel.size == 0:
                    continue
                T = self.c2s[l, :2 * l + 1, :(l + 1) * (l + 2) // 2]
                cart = self.off[sel][:, None] + np.arange(T.shape[1])[None, :]
                sph = self.woff[sel][:, None] + np.arange(T.shape[0])[None, :]
                self.mom[sph] = np.einsum('sc,kcm->ksm', T, self.momc[cart])
        else:
            self.mom = self.momc
        self.fn_shell = np.repeat(np.arange(nsh, dtype=np.int64), self.nw_sh)
        self.fn_atom = np.ascontiguousarray(self.sh_atom[self.fn_shell], dtype=np.int64)
        fo = np.argsort(self.fn_atom, kind='stable')
        self.fn_of_atom = np.ascontiguousarray(fo, dtype=np.int64)
        self.fn_atom_ptr = np.zeros(natoms + 1, dtype=np.int64)
        self.fn_atom_ptr[1:] = np.cumsum(np.bincount(self.fn_atom, minlength=natoms))
        self.table = _table(lmax)
        self.sign = np.array([(-1.0) ** j for j in range(lmax + 1) for _ in range(2 * j + 1)], dtype=np.float64)
        # the atoms sorted by their highest angular momentum (the batches of the far field)
        self.far_order = np.ascontiguousarray(np.argsort(-self.atom_lmax, kind='stable'), dtype=np.int64)
        l_sorted = self.atom_lmax[self.far_order]
        self.far_grp_l = np.ascontiguousarray(np.unique(l_sorted)[::-1], dtype=np.int64)
        self.far_grp_ptr = np.ascontiguousarray(
            np.concatenate(([0], np.cumsum([int(np.count_nonzero(l_sorted == l)) for l in self.far_grp_l]))),
            dtype=np.int64)
        self.far_coords = np.ascontiguousarray(self.atom_coords[self.far_order])
        self.far_lmax = np.ascontiguousarray(l_sorted, dtype=np.int64)
        self.far_rm = None                       # set once rm_atom is final (below)
        t_setup = timer()

        # ---- neighbour lists of the atoms (every atom with itself; sorted by the neighbour's index)
        rmax = float(max(self.rc_tab.max() if self.rc_tab.size else 0.0, 2.0 * self.rm_atom.max() if natoms else 0.0))
        self.rmax = rmax
        from scipy.spatial import cKDTree
        if natoms:
            pairs = cKDTree(self.atom_coords).query_pairs(rmax, output_type='ndarray')
        else:
            pairs = np.zeros((0, 2), dtype=np.int64)
        ii = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(natoms)])
        jj = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(natoms)])
        srt = np.lexsort((jj, ii))
        ii = ii[srt]
        jj = jj[srt]
        self.nb_ptr = np.zeros(natoms + 1, dtype=np.int64)
        self.nb_ptr[1:] = np.cumsum(np.bincount(ii, minlength=natoms))
        self.nb_idx = np.ascontiguousarray(jj, dtype=np.int64)
        self.nb_dist = np.ascontiguousarray(np.linalg.norm(self.atom_coords[ii] - self.atom_coords[jj], axis=1))
        t_neigh = timer()

        # ---- structure
        sh_nnz = np.zeros(nsh, dtype=np.int64)
        sh_nshell = np.zeros(nsh, dtype=np.int64)
        _count_near(self.nb_ptr, self.nb_idx, self.nb_dist, self.atom_shell_ptr, self.atom_shells, self.sh_type,
                    self.rc_tab, self.rm_atom, self.nw_sh, sh_nnz, sh_nshell)
        row_nnz = np.repeat(sh_nnz, self.nw_sh)
        self.indptr = np.zeros(self.n + 1, dtype=np.int64)
        self.indptr[1:] = np.cumsum(row_nnz)
        self.nnz = int(self.indptr[-1])
        if self.n > np.iinfo(np.int32).max:
            raise ValueError('Too many auxiliary functions for 32-bit column indices.')
        self.indices = np.empty(self.nnz, dtype=np.int32)
        self.data = np.empty(self.nnz, dtype=np.float64)
        self.diag_cart = np.zeros(self.naux)
        self.n_near_shell_pairs = int(sh_nshell.sum())
        t_struct = timer()

        # ---- values (the most expensive atoms first)
        cost = np.zeros(natoms)
        np.add.at(cost, self.sh_atom, (sh_nnz * self.nw_sh).astype(np.float64))
        atom_order = np.ascontiguousarray(np.argsort(-cost, kind='stable'), dtype=np.int64)
        pair_off, ent_LM, ent_coef = self.table
        numba.set_num_threads(min(self.nthreads, int(numba.config.NUMBA_NUM_THREADS)))
        _fill_near(atom_order, np.zeros(1, dtype=np.int64), self.nthreads, self.nb_ptr, self.nb_idx, self.nb_dist,
                   self.atom_coords, self.atom_lmax, self.atom_shell_ptr, self.atom_shells, self.sh_type, self.rc_tab,
                   self.rm_atom, self.nw_sh, self.woff, self.indptr, self.indices, self.data,
                   self.coords, self.lmn, self.nprim, self.expnts, self.coef, self.off, self.nbf, self.lsh, self.momc,
                   self.sao, self.c2s, self.proj, self.n_small, pair_off, ent_LM, ent_coef, lmax, self.diag_cart)
        t_fill = timer()
        self._L_thr = None
        self.timings = {'setup': t_setup - t_start, 'neighbours': t_neigh - t_setup, 'structure': t_struct - t_neigh,
                        'integrals': t_fill - t_struct, 'total': t_fill - t_start, 'matvec_near': 0.0,
                        'matvec_far': 0.0}
        self.n_matvec = 0

    # ------------------------------------------------------------------------------------
    @property
    def memory_gb(self):
        return (self.data.nbytes + self.indices.nbytes + self.indptr.nbytes + self.mom.nbytes) / 1e9

    def describe(self):
        return ('Coulomb metric: ' + str(self.n) + (' spherical' if self.sao else ' Cartesian')
                + ' auxiliary functions on ' + str(self.natoms) + ' atoms; near field ' + str(self.nnz)
                + ' elements (' + format(self.nnz / max(self.n, 1), '.0f') + ' per function, '
                + format(100.0 * self.nnz / max(self.n, 1) ** 2, '.2f') + '% of the matrix, '
                + format(self.memory_gb, '.2f') + ' GB) within ' + format(self.rmax, '.1f')
                + ' bohr; the rest by exact multipoles (l <= ' + str(self.lmax) + ')')

    def to_work(self, x):
        """A vector that transforms like the integrals (``gamma``) from the Cartesian to the working functions
        (``C x`` with ``sao``)."""
        return self.auxbasis.cart2sph_vector_blockwise(x) if self.sao else np.asarray(x, dtype=np.float64)

    def to_cart(self, c):
        """Coefficients from the working to the Cartesian functions (``C^T c`` with ``sao``)."""
        return self.auxbasis.sph2cart_vector_blockwise(c) if self.sao else np.asarray(c, dtype=np.float64)

    def diagonal(self):
        """Diagonal of the operator (working functions)."""
        d = np.empty(self.n)
        for i in range(self.n):          # the diagonal element is stored; rows are short
            a, b = self.indptr[i], self.indptr[i + 1]
            k = np.searchsorted(self.indices[a:b], i)
            d[i] = self.data[a + k]
        return d

    def matvec(self, x, out=None):
        """``V x`` (near field from the stored blocks plus the multipole far field)."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.empty(self.n) if out is None else out
        t0 = timer()
        _csr_matvec(self.indptr, self.indices, self.data, x, y)
        t1 = timer()
        self.far_add(x, y)
        t2 = timer()
        self.timings['matvec_near'] += t1 - t0
        self.timings['matvec_far'] += t2 - t1
        self.n_matvec += 1
        return y

    def far_add(self, x, y, batched=True):
        """``y += F x``: the multipole far field alone (``batched=False``: the reference kernel, one pair of
        atoms at a time)."""
        nthreads = int(numba.get_num_threads())
        if self._L_thr is None or self._L_thr.shape[0] != nthreads:
            self._L_thr = np.empty((nthreads, self.natoms, self.n_small))
            self._S = np.empty((self.natoms, self.n_small))
            self._Lloc = np.empty((self.natoms, self.n_small))
        pair_off, ent_LM, ent_coef = self.table
        _atom_moments(x, self.mom, self.fn_atom_ptr, self.fn_of_atom, self.atom_nlm, self._S)
        if batched:
            if self.far_rm is None:
                self.far_rm = np.ascontiguousarray(self.rm_atom[self.far_order])
            Ls = np.empty((self.natoms, self.n_small))
            _far_local_batched(np.ascontiguousarray(self._S[self.far_order]), self.far_coords, self.far_lmax,
                               self.far_rm, self.far_grp_ptr, self.far_grp_l, self.n_small, pair_off, ent_LM,
                               ent_coef, self.sign, self.lmax, nthreads, self._L_thr, Ls)
            self._Lloc[self.far_order] = Ls
        else:
            _far_local(self._S, self.atom_coords, self.atom_lmax, self.rm_atom, self.n_small, pair_off, ent_LM,
                       ent_coef, self.sign, self.lmax, nthreads, self._L_thr, self._Lloc)
        _add_far(self._Lloc, self.mom, self.fn_atom, self.atom_nlm, y)
        return y

    def dense(self, shells=None):
        """The exact metric over the working functions of ``shells`` (default: all), as a dense matrix
        (validation and small systems)."""
        if shells is None:
            shells = np.arange(self.off.shape[0], dtype=np.int64)
        shells = np.ascontiguousarray(shells, dtype=np.int64)
        m = int(self.nw_sh[shells].sum())
        lmax = self.lmax
        ncmax = (lmax + 1) * (lmax + 2) // 2
        nwmax = max(ncmax, 2 * lmax + 1)
        out = np.zeros((m, m))
        _dense_shells(shells, self.coords, self.lmn, self.nprim, self.expnts, self.coef, self.off, self.nbf, self.lsh,
                      self.sao, self.c2s, self.nw_sh, np.zeros(MAX_RYS_ROOTS), np.zeros(MAX_RYS_ROOTS),
                      np.zeros((lmax + 1, lmax + 1)), np.zeros((lmax + 1, lmax + 1)), np.zeros((lmax + 1, lmax + 1)),
                      np.zeros((ncmax, ncmax)), np.zeros((ncmax, ncmax)), np.zeros((nwmax, ncmax)),
                      np.zeros((nwmax, nwmax)), out)
        return out

    def domain_matrices(self, dom_ptr, dom_shells, invert=True):
        """
        The metric (``invert=False``) or its inverse of every domain, a set of shells
        ``dom_shells[dom_ptr[d]:dom_ptr[d+1]]``: returns ``(mats, mat_off, dom_n)`` with the ``n_d x n_d`` block
        of domain ``d`` at ``mats[mat_off[d]:mat_off[d] + n_d^2]``.
        """
        dom_ptr = np.ascontiguousarray(dom_ptr, dtype=np.int64)
        dom_shells = np.ascontiguousarray(dom_shells, dtype=np.int64)
        ndom = dom_ptr.shape[0] - 1
        csum = np.concatenate(([0], np.cumsum(self.nw_sh[dom_shells])))
        dom_n = np.ascontiguousarray(csum[dom_ptr[1:]] - csum[dom_ptr[:-1]], dtype=np.int64)
        mat_off = np.zeros(ndom + 1, dtype=np.int64)
        mat_off[1:] = np.cumsum(dom_n ** 2)
        mats = np.zeros(int(mat_off[-1]))
        info = np.zeros(ndom, dtype=np.int64)
        order = np.ascontiguousarray(np.argsort(-dom_n, kind='stable'), dtype=np.int64)
        nthreads = int(numba.get_num_threads())
        _dense_domains(order, np.zeros(1, dtype=np.int64), nthreads, dom_ptr, dom_shells, mat_off, dom_n, self.coords,
                       self.lmn, self.nprim, self.expnts, self.coef, self.off, self.nbf, self.lsh, self.sao, self.c2s,
                       self.nw_sh, self.lmax, bool(invert), mats, info)
        if invert and info.any():
            raise np.linalg.LinAlgError('The Coulomb metric of ' + str(int(info.sum())) + ' local domain(s) is not '
                                        'positive definite (linearly dependent auxiliary functions).')
        return mats, mat_off, dom_n
