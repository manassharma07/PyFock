"""
One-electron and Coulomb matrix elements between basis functions of different subsystems.

For a density whose fit ``rho~ = sum_P c_P P(r)`` is already known, the Kohn-Sham matrix of the
whole system needs, for every pair of shells on different subsystems, the overlap, the kinetic
energy and the matrix element of one known electrostatic potential: that of the fitted density
and of the nuclei together. This module evaluates the three in one integral-direct pass over the
significant pairs; no three-center integral is stored or even formed.

Method
------
A product of two primitives (exponent ``p``, centre ``P``) is expanded in Hermite Gaussians
(McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978)),

    (ab| = sum_tuv E^ab_tuv [Lambda_tuv(p, P)|,

and so is, once, the whole fitted density: every auxiliary primitive (exponent ``q``) becomes a
short Hermite series on its atom. The density is therefore summed before the integrals are formed
(Ahmadi and Almlof, Chem. Phys. Lett. 246, 364 (1995); White and Head-Gordon, J. Chem. Phys. 104,
2620 (1996)), and only the Hermite potential

    V_tuv(p, P) = 2 pi / p sum_q s_q sum_t'u'v' (-1)^(t'+u'+v') h^q_t'u'v' R_(t+t')(u+u')(v+v')(rho, P - A)

is accumulated, with ``s_q = (1 + p/q)^(-1/2)``, ``rho = p s_q^2`` and ``h^q`` normalized such that
an s primitive enters with its charge. A nucleus is the limit ``1/q = 0`` with the charge ``-Z``,
so that the nuclear attraction costs one more s primitive per atom and is screened together with
the electrons that neutralize it.

Far field
~~~~~~~~~
The points ``P`` are sorted into cubic boxes. The atoms that are further from the centre of a box
than ``separation`` times its radius act on it as point multipoles (exact up to the angular
momentum of the auxiliary basis; :mod:`~pyfock.Integrals.multipole_helpers`), collected in one
local expansion of order ``lmax`` per box. Where the charge distributions still penetrate each
other, the difference to the point multipoles is added primitive by primitive: the same formula
with the Boys function ``F_m(T)`` replaced by ``F_m(T) - F_m^asym(T)``, which decays as
``exp(-T)``. The cost per pair is thus independent of the size of the system, and the accuracy is
controlled by ``threshold`` (short range) and by ``lmax`` and ``separation`` (multipoles).
"""
import functools
import math

import numba
import numpy as np
from numba import njit, prange

from . import multipole_helpers as mp
from .df_algo10_helpers import aux_shell_arrays, pack_basis_arrays, sao_aux_projectors
from .jk_4c2e import BOYS_DT, BOYS_TAYLOR, _boys_table
from .mmd_2c2e_symm import _hermite_coefficients
from .parallel_helpers import fetch_increment

__all__ = ['FittedPotential', 'add_intersubsystem_matrices']

_NB = dict(cache=True, fastmath=True, nogil=True, error_model='numpy', boundscheck=False)

LANES = 64
"""Auxiliary primitives of one angular momentum that are evaluated together."""
T_ASYM = 40.0
"""Beyond this argument the Boys function is its asymptotic form."""
PI = math.pi


# ---------------------------------------------------------------------------------------
# Index tables of Hermite functions
# ---------------------------------------------------------------------------------------
def _hermite_index(lmax):
    """
    The Hermite functions ``(t, u, v)`` with ``t + u + v <= lmax``, by increasing order.

    Returns ``(tuv, off, rec)``: the triples, the first function of every order, and for the
    recurrence ``R_e = x_d R_e1 + c R_e2`` the rows ``(d, e1, e2, c)``.
    """
    tuv = []
    off = [0]
    for n in range(lmax + 1):
        for t in range(n, -1, -1):
            for u in range(n - t, -1, -1):
                tuv.append((t, u, n - t - u))
        off.append(len(tuv))
    pos = {k: i for i, k in enumerate(tuv)}
    rec = np.zeros((len(tuv), 4), dtype=np.int64)
    for e, k in enumerate(tuv):
        if sum(k) == 0:
            continue
        # the direction with the smallest non-zero index: most often the two-term recurrence is not needed
        d = min((i for i in range(3) if k[i] > 0), key=lambda i: k[i])
        k1 = list(k)
        k1[d] -= 1
        rec[e, 0] = d
        rec[e, 1] = pos[tuple(k1)]
        rec[e, 3] = k1[d]
        if k1[d] > 0:
            k1[d] -= 1
            rec[e, 2] = pos[tuple(k1)]
    return np.array(tuv, dtype=np.int64), np.array(off, dtype=np.int64), rec


def _parity_index(lmax):
    """For every ``l`` the Hermite functions in the expansion of a Cartesian Gaussian of angular
    momentum ``l`` about its own centre (orders ``l, l - 2, ...``): ``(off, tuv)``."""
    tuv = []
    off = [0]
    for l in range(lmax + 1):
        for n in range(l, -1, -2):
            for t in range(n, -1, -1):
                for u in range(n - t, -1, -1):
                    tuv.append((t, u, n - t - u))
        off.append(len(tuv))
    return np.array(off, dtype=np.int64), np.array(tuv, dtype=np.int64).reshape(-1, 3)


def _harmonic_derivatives(lmax, tuv):
    """``D[e, lm] = d^t/dx^t d^u/dy^u d^v/dz^v R_lm`` at the origin for the Hermite function ``e``:
    non-zero for ``l = t + u + v`` only."""
    mono_off, abc, coef = mp.regular_harmonic_polynomials(lmax)
    pos = {tuple(int(x) for x in k): e for e, k in enumerate(tuv)}
    D = np.zeros((len(tuv), (lmax + 1) ** 2))
    for lm in range((lmax + 1) ** 2):
        for n in range(mono_off[lm], mono_off[lm + 1]):
            a, b, c = (int(x) for x in abc[n])
            e = pos.get((a, b, c))
            if e is not None:
                D[e, lm] += coef[n] * math.factorial(a) * math.factorial(b) * math.factorial(c)
    return D


# ---------------------------------------------------------------------------------------
# The fitted density as Hermite functions on the atoms
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _hermite_density(sh_off, sh_nbf, sh_l, sh_nprim, sh_exp, bf_coef, bf_lmn, coeff, order, par_off, par_tuv, lmax,
                     q_inv, q_l, q_h, h):
    """Hermite coefficients ``h`` of the auxiliary primitives in the order ``order`` (rows shell, primitive)."""
    E = np.empty((lmax + 1, lmax + 2))
    o = 0
    for x in range(order.shape[0]):
        K = order[x, 0]
        m = order[x, 1]
        l = sh_l[K]
        q = sh_exp[K, m]
        _hermite_coefficients(q, l, 1, E)
        norm = (PI / q) ** 1.5
        q_inv[x] = 1.0 / q
        q_l[x] = l
        q_h[x] = o
        for e in range(par_off[l], par_off[l + 1]):
            t = par_tuv[e, 0]
            u = par_tuv[e, 1]
            v = par_tuv[e, 2]
            s = 0.0
            for c in range(sh_nbf[K]):
                f = sh_off[K] + c
                lx = bf_lmn[f, 0]
                ly = bf_lmn[f, 1]
                lz = bf_lmn[f, 2]
                if t <= lx and u <= ly and v <= lz:
                    s += coeff[f] * bf_coef[f, m] * E[lx, t] * E[ly, u] * E[lz, v]
            h[o] = s * norm
            o += 1


class FittedPotential:
    """
    The electrostatic potential of a fitted density and of the nuclei.

    Parameters
    ----------
    auxbasis : Basis
        Auxiliary basis of the fit.
    coeff : (naux,) ndarray
        Fit coefficients (Cartesian auxiliary functions, contraction as in the three-center integrals).
    coords, charges : ndarray
        Positions (bohr) and charges of the nuclei. Every auxiliary function sits on one of them.
    sao : bool
        The fit uses the spherical components of the auxiliary shells only (as the three-center
        integrals with ``sao``).
    """

    def __init__(self, auxbasis, coeff, coords, charges, sao=False):
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(charges, dtype=np.float64)
        natoms = coords.shape[0]
        _, contr_norms, lmn, nprim, coeffs, prim_norms, expnts = pack_basis_arrays(auxbasis)
        bf_coef = np.ascontiguousarray(contr_norms[:, None] * coeffs * prim_norms)
        sh_off, sh_nbf, sh_l = aux_shell_arrays(auxbasis)
        lmax = int(sh_l.max())
        c = np.array(coeff, dtype=np.float64)
        if sao:
            projectors = sao_aux_projectors(lmax)
            for l in range(2, lmax + 1):
                sel = np.flatnonzero(sh_l == l)
                if sel.size:
                    n = int(sh_nbf[sel[0]])
                    idx = sh_off[sel][:, None] + np.arange(n)[None, :]
                    c[idx] = c[idx] @ np.asarray(projectors[l])[:n, :n]
        sh_atom = np.asarray(auxbasis.bfs_atoms, dtype=np.int64)[sh_off]
        sh_nprim = np.asarray(nprim, dtype=np.int64)[sh_off]
        sh_exp = np.ascontiguousarray(expnts[sh_off])
        # primitives of every atom by increasing exponent, the nucleus last
        K = np.repeat(np.arange(sh_off.shape[0]), sh_nprim)
        m = np.concatenate([np.arange(n) for n in sh_nprim]) if K.size else K
        order = np.lexsort((sh_exp[K, m], sh_atom[K]))
        rows = np.ascontiguousarray(np.stack((K[order], m[order]), axis=1).astype(np.int64))
        self.lmax = lmax
        self.par_off, self.par_tuv = _parity_index(lmax)
        nh = np.diff(self.par_off)
        nq = rows.shape[0]
        q_inv = np.empty(nq)
        q_l = np.empty(nq, dtype=np.int64)
        q_h = np.empty(nq, dtype=np.int64)
        h = np.empty(int(nh[sh_l[rows[:, 0]]].sum()) + natoms)
        _hermite_density(np.ascontiguousarray(sh_off, dtype=np.int64), np.ascontiguousarray(sh_nbf, dtype=np.int64),
                         np.ascontiguousarray(sh_l, dtype=np.int64), sh_nprim, sh_exp, bf_coef,
                         np.ascontiguousarray(lmn, dtype=np.int64), c, rows, self.par_off, self.par_tuv, lmax,
                         q_inv, q_l, q_h, h)
        h[h.shape[0] - natoms:] = -charges
        atom_of = np.concatenate((sh_atom[rows[:, 0]], np.arange(natoms)))
        q_inv = np.concatenate((q_inv, np.zeros(natoms)))
        q_l = np.concatenate((q_l, np.zeros(natoms, dtype=np.int64)))
        q_h = np.concatenate((q_h, h.shape[0] - natoms + np.arange(natoms)))
        perm = np.lexsort((-q_inv, atom_of))
        self.coords = coords
        self.q_inv = np.ascontiguousarray(q_inv[perm])
        self.q_l = np.ascontiguousarray(q_l[perm])
        self.q_h = np.ascontiguousarray(q_h[perm])
        self.h = h
        self.atom_ptr = np.zeros(natoms + 1, dtype=np.int64)
        self.atom_ptr[1:] = np.cumsum(np.bincount(atom_of, minlength=natoms))
        size = np.array([np.abs(h[o:o + nh[l]]).max() for o, l in zip(self.q_h, self.q_l)])
        self.q_log = np.log(np.maximum(size, 1e-30))
        # point multipoles of the atoms
        self.moments = np.zeros((natoms, (lmax + 1) ** 2))
        np.add.at(self.moments, atom_of[perm], self._moments_of_primitives())
        self.atom_l = np.zeros(natoms, dtype=np.int64)
        np.maximum.at(self.atom_l, atom_of, np.concatenate((sh_l[rows[:, 0]], np.zeros(natoms, dtype=np.int64))))

    def _moments_of_primitives(self):
        """Multipole moments of every primitive about its atom: a Hermite function of order ``l`` has moments
        of the order ``l`` only."""
        out = np.zeros((self.q_l.shape[0], (self.lmax + 1) ** 2))
        for l in range(self.lmax + 1):
            sel = np.flatnonzero(self.q_l == l)
            if sel.size == 0:
                continue
            block = self.par_tuv[self.par_off[l]:self.par_off[l + 1]]
            Dl = _harmonic_derivatives(self.lmax, block)
            H = self.h[self.q_h[sel][:, None] + np.arange(block.shape[0])[None, :]]
            out[sel] = H @ Dl
        return out


# ---------------------------------------------------------------------------------------
# Pairs of shells
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _primitive_weight(a, b, r2, ca, cb, la, lb):
    """Estimate of the largest overlap of two primitives with the coefficients ``ca``, ``cb``."""
    p = a + b
    r = math.sqrt(r2)
    w = 1.0 / math.sqrt(2.0 * p)
    x = r * b / p + w
    y = r * a / p + w
    f = ca * cb * math.exp(-a * b / p * r2) * (PI / p) ** 1.5
    for _ in range(la):
        f *= x
    for _ in range(lb):
        f *= y
    return f


@njit(parallel=True, **_NB)
def _find_pairs(fill, sh_cen, sh_l, sh_nprim, sh_exp, sh_cmax, sh_amin, sh_grp, cut_overlap, cut_potential, row_ptr,
                pair_I, pair_J, pair_cost, lo, h, dims, occupied, nthreads):
    """
    The pairs ``I > J`` of shells of different groups with a primitive pair above ``cut_overlap``.
    First pass (``fill`` False): their number per row in ``row_ptr[I + 1]``; second pass: the pairs, an
    estimate of their cost and a mark in ``occupied`` for the box of every product above ``cut_potential``.
    """
    nsh = sh_cen.shape[0]
    counter = np.zeros(1, dtype=np.int64)
    for t in prange(nthreads):
        while True:
            x = fetch_increment(counter)
            if x >= nsh:
                break
            I = nsh - 1 - x
            n = 0
            o = row_ptr[I]
            la = sh_l[I]
            for J in range(I):
                if sh_grp[J] == sh_grp[I]:
                    break
                dx = sh_cen[I, 0] - sh_cen[J, 0]
                dy = sh_cen[I, 1] - sh_cen[J, 1]
                dz = sh_cen[I, 2] - sh_cen[J, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if sh_amin[I] * sh_amin[J] / (sh_amin[I] + sh_amin[J]) * r2 > 60.0:
                    continue
                lb = sh_l[J]
                hit = False
                cost = 0.0
                for i in range(sh_nprim[I]):
                    a = sh_exp[I, i]
                    for j in range(sh_nprim[J]):
                        b = sh_exp[J, j]
                        w = _primitive_weight(a, b, r2, sh_cmax[I, i], sh_cmax[J, j], la, lb)
                        if w > cut_overlap:
                            hit = True
                            cost += 1.0
                        if fill and w > cut_potential:
                            p = a + b
                            ix = int((( a * sh_cen[I, 0] + b * sh_cen[J, 0]) / p - lo[0]) / h)
                            iy = int(((a * sh_cen[I, 1] + b * sh_cen[J, 1]) / p - lo[1]) / h)
                            iz = int(((a * sh_cen[I, 2] + b * sh_cen[J, 2]) / p - lo[2]) / h)
                            occupied[(ix * dims[1] + iy) * dims[2] + iz] = 1
                            cost += 12.0 * (1.0 + 0.6 * (la + lb))
                if hit:
                    if fill:
                        pair_I[o + n] = I
                        pair_J[o + n] = J
                        pair_cost[o + n] = cost
                    n += 1
            if not fill:
                row_ptr[I + 1] = n


# ---------------------------------------------------------------------------------------
# Boxes: local expansions and lists of the atoms at short range
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _atom_range(p, inv, tcut):
    """Distance beyond which ``rho R^2 > tcut`` for ``rho = p / (1 + p inv)``."""
    return math.sqrt(max(tcut, 0.0) * (1.0 + p * inv) / p)


@njit(parallel=True, **_NB)
def _box_data(cen, r_near, r_box, atom_xyz, atom_l, moments, inv_max, p_min, tcut_max, lmax, n_big, pair_off, ent_LM,
              ent_coef, eps_far, nthreads, box_cnt, box_ptr, box_atoms, box_dist, local, fill):
    """
    For every box centre: the atoms within ``r_near`` or within reach of the short-range correction, by
    increasing distance, and (second pass) the local expansion of the point multipoles of all atoms
    beyond ``r_near``. The order of the expansion is lowered for distant atoms, as far as the omitted
    terms are below ``eps_far`` relative to the leading one.
    """
    nbox = cen.shape[0]
    nat = atom_xyz.shape[0]
    n_mom = moments.shape[1]
    counter = np.zeros(1, dtype=np.int64)
    l_small = int(math.sqrt(n_mom + 0.5)) - 1
    n_irr = (lmax + l_small + 1) ** 2
    log_eps = math.log(eps_far)
    for t in prange(nthreads):
        IR = np.zeros(n_irr)
        W = np.zeros((n_mom, n_irr))
        dist = np.empty(nat)
        while True:
            b = fetch_increment(counter)
            if b >= nbox:
                break
            n = 0
            for A in range(nat):
                dx = cen[b, 0] - atom_xyz[A, 0]
                dy = cen[b, 1] - atom_xyz[A, 1]
                dz = cen[b, 2] - atom_xyz[A, 2]
                dist[A] = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist[A] < r_near or dist[A] - r_box < _atom_range(p_min, inv_max[A], tcut_max):
                    if fill:
                        box_atoms[box_ptr[b] + n] = A
                    n += 1
            if not fill:
                box_cnt[b] = n
                continue
            o = box_ptr[b]
            idx = np.argsort(dist[box_atoms[o:o + n]])
            tmp = box_atoms[o:o + n][idx]
            for k in range(n):
                box_atoms[o + k] = tmp[k]
                box_dist[o + k] = dist[tmp[k]]
            W[:] = 0.0
            for A in range(nat):
                if dist[A] < r_near:
                    continue
                lA = atom_l[A]
                le = min(lmax, int(log_eps / math.log(r_box / dist[A])) + 1)
                mp.irregular_harmonics(cen[b, 0] - atom_xyz[A, 0], cen[b, 1] - atom_xyz[A, 1],
                                       cen[b, 2] - atom_xyz[A, 2], le + lA, IR)
                for l in range(lA + 1):
                    nc = (l + le + 1) ** 2
                    for lm in range(l * l, (l + 1) * (l + 1)):
                        s = moments[A, lm]
                        if s == 0.0:
                            continue
                        for LM in range(l * l, nc):
                            W[lm, LM] += s * IR[LM]
            out = local[b]
            for jk in range(n_big):
                out[jk] = 0.0
            for lm in range(n_mom):
                for j in range(lmax + 1):
                    sign = 1.0 if j % 2 == 0 else -1.0
                    for jk in range(j * j, (j + 1) * (j + 1)):
                        pidx = lm * n_big + jk
                        s = 0.0
                        for e in range(pair_off[pidx], pair_off[pidx + 1]):
                            s += ent_coef[e] * W[lm, ent_LM[e]]
                        out[jk] += sign * s


# ---------------------------------------------------------------------------------------
# Hermite potential of one product of primitives
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _boys_lanes(n, m_top, T, rho, pref, mid, tab, nT, fm, wk):
    """
    ``fm[m, x] = pref_x (-2 rho_x)^m (F_m(T_x) - mid_x F_m^asym(T_x))`` for ``m <= m_top`` and the
    lanes ``x < n``. ``tab[i]`` holds ``F_m(i BOYS_DT)`` for all orders and ``exp(-i BOYS_DT)`` last.
    """
    ncol = tab.shape[1]
    f = wk[0]
    ex = wk[1]
    asy = wk[2]
    i2t = wk[3]
    # Taylor expansion of the highest order about the nearest grid point
    for x in range(n):
        t = min(T[x], T_ASYM)
        i = min(int(t / BOYS_DT + 0.5), nT - 1)
        d = i * BOYS_DT - t
        row = tab[i]
        s = row[m_top + BOYS_TAYLOR]
        for k in range(BOYS_TAYLOR - 1, -1, -1):
            s = row[m_top + k] + d * s / (k + 1)
        f[x] = s
        ex[x] = row[ncol - 1] * (1.0 + d * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d * (
            1.0 / 120.0 + d * (1.0 / 720.0 + d / 5040.0)))))))
    g = fm[m_top]
    for x in range(n):
        g[x] = f[x]
    for m in range(m_top, 0, -1):
        g = fm[m - 1]
        c = 1.0 / (2 * m - 1)
        for x in range(n):
            f[x] = (2.0 * T[x] * f[x] + ex[x]) * c
            g[x] = f[x]
    for x in range(n):
        ts = max(T[x], 1e-2)
        i2t[x] = 0.5 / ts
        asy[x] = 0.5 * math.sqrt(PI / ts)
        f[x] = pref[x]
    for m in range(m_top + 1):
        g = fm[m]
        c = float(2 * m + 1)
        for x in range(n):
            v = asy[x] if T[x] > T_ASYM else g[x]
            g[x] = f[x] * (v - mid[x] * asy[x])
            f[x] *= -2.0 * rho[x]
            asy[x] *= c * i2t[x]


@njit(**_NB)
def _hermite_coulomb(n, L, X, fm, off, rec, R):
    """``R[e, x]``, ``e`` up to order ``L``, from ``fm[m, x]`` (recurrence of McMurchie and Davidson, in place)."""
    r0 = R[0]
    g = fm[L]
    for x in range(n):
        r0[x] = g[x]
    for m in range(L - 1, -1, -1):
        for e in range(off[L - m + 1] - 1, 0, -1):
            Re = R[e]
            R1 = R[rec[e, 1]]
            xd = X[rec[e, 0]]
            c = float(rec[e, 3])
            if c == 0.0:
                for x in range(n):
                    Re[x] = xd[x] * R1[x]
            else:
                R2 = R[rec[e, 2]]
                for x in range(n):
                    Re[x] = xd[x] * R1[x] + c * R2[x]
        g = fm[m]
        for x in range(n):
            r0[x] = g[x]


@njit(**_NB)
def _flush(n, Lb, lk, X, T, rho, pref, mid, H, tab, nT, off, rec, par_off, sum_idx, fm, R, wk, V):
    """Add the potential of ``n`` auxiliary primitives of angular momentum ``lk`` to ``V[tuv]``."""
    L = Lb + lk
    _boys_lanes(n, L, T, rho, pref, mid, tab, nT, fm, wk)
    nb = off[Lb + 1]
    if L == 0:
        s = 0.0
        g = fm[0]
        for x in range(n):
            s += g[x]
        V[0] += s
        return
    _hermite_coulomb(n, L, X, fm, off, rec, R)
    if lk == 0:
        for e in range(nb):
            Re = R[e]
            s = 0.0
            for x in range(n):
                s += Re[x]
            V[e] += s
        return
    k0 = par_off[lk]
    nk = par_off[lk + 1] - k0
    for e in range(nb):
        s = 0.0
        for k in range(nk):
            Re = R[sum_idx[e, k0 + k]]
            Hk = H[k]
            for x in range(n):
                s += Hk[x] * Re[x]
        V[e] += s


@njit(**_NB)
def _hermite_product(a, b, PA, PB, la, lb, E):
    """``E[i, j, t]`` of ``(x - A)^i (x - B)^j exp(-p (x - P)^2)`` for ``i <= la``, ``j <= lb``."""
    h = 0.5 / (a + b)
    for i in range(la + 1):
        for j in range(lb + 1):
            if i == 0 and j == 0:
                E[0, 0, 0] = 1.0
                continue
            if j == 0:
                x = PA
                i1 = i - 1
                j1 = 0
            else:
                x = PB
                i1 = i
                j1 = j - 1
            n = i1 + j1
            for t in range(n + 2):
                s = 0.0
                if t > 0:
                    s += h * E[i1, j1, t - 1]
                if t <= n:
                    s += x * E[i1, j1, t]
                if t + 1 <= n:
                    s += (t + 1) * E[i1, j1, t + 1]
                E[i, j, t] = s


@njit(parallel=True, **_NB)
def _pair_kernel(pair_I, pair_J, chunk_ptr, chunk_order,
                 sh_cen, sh_l, sh_off, sh_nbf, sh_nprim, sh_exp, sh_cmax, bf_coef, bf_lmn,
                 atom_xyz, atom_ptr, q_inv, q_l, q_h, q_log, inv_max, log_max, h_,
                 lo, h, dims, box_id, cen, box_ptr, box_atoms, box_dist, local, r_near, r_box,
                 cut_overlap, cut_potential, log_thr, lmax_ket, lmax, n_big, pair_off, ent_LM, ent_coef,
                 tab, off, tuv, rec, par_off, par_tuv, sum_idx, D_reg, S, F, counts, nthreads):
    """Lower triangles (``I > J``) of the overlap ``S`` and of kinetic energy plus potential, added to ``F``."""
    nT = tab.shape[0]
    lmaxo = 0
    for s_ in range(sh_l.shape[0]):
        lmaxo = max(lmaxo, sh_l[s_])
    Lt = 2 * lmaxo + lmax_ket
    nchunk = chunk_order.shape[0]
    counter = np.zeros(1, dtype=np.int64)
    inv_all = 0.0
    log_all = -1e30
    for A in range(inv_max.shape[0]):
        inv_all = max(inv_all, inv_max[A])
        log_all = max(log_all, log_max[A])
    for t_ in prange(nthreads):
        nc = (lmaxo + 1) * (lmaxo + 2) // 2
        Ex = np.empty((lmaxo + 1, lmaxo + 3, 2 * lmaxo + 4))
        Ey = np.empty((lmaxo + 1, lmaxo + 3, 2 * lmaxo + 4))
        Ez = np.empty((lmaxo + 1, lmaxo + 3, 2 * lmaxo + 4))
        bS = np.empty((nc, nc))
        bF = np.empty((nc, nc))
        V = np.empty(off[2 * lmaxo + 1])
        fm = np.empty((Lt + 1, LANES))
        R = np.empty((off[Lt + 1], LANES))
        wk = np.empty((4, LANES))
        # lanes of every auxiliary angular momentum
        nl = np.zeros(lmax_ket + 1, dtype=np.int64)
        aX = np.empty((lmax_ket + 1, 3, LANES))
        aT = np.empty((lmax_ket + 1, LANES))
        aR = np.empty((lmax_ket + 1, LANES))
        aP = np.empty((lmax_ket + 1, LANES))
        aM = np.empty((lmax_ket + 1, LANES))
        nkm = 0
        for l in range(lmax_ket + 1):
            nkm = max(nkm, par_off[l + 1] - par_off[l])
        aH = np.empty((lmax_ket + 1, nkm, LANES))
        Rd = np.empty(n_big)
        Lp = np.empty((2 * lmaxo + 1) ** 2)
        n_prim = 0
        n_short = 0
        while True:
            x_ = fetch_increment(counter)
            if x_ >= nchunk:
                break
            c_ = chunk_order[x_]
            for ip_ in range(chunk_ptr[c_], chunk_ptr[c_ + 1]):
                I = pair_I[ip_]
                J = pair_J[ip_]
                la = sh_l[I]
                lb = sh_l[J]
                L = la + lb
                na = sh_nbf[I]
                nb = sh_nbf[J]
                a0 = sh_off[I]
                b0 = sh_off[J]
                Ax = sh_cen[I, 0]
                Ay = sh_cen[I, 1]
                Az = sh_cen[I, 2]
                Bx = sh_cen[J, 0]
                By = sh_cen[J, 1]
                Bz = sh_cen[J, 2]
                r2 = (Ax - Bx) ** 2 + (Ay - By) ** 2 + (Az - Bz) ** 2
                for i in range(na):
                    for j in range(nb):
                        bS[i, j] = 0.0
                        bF[i, j] = 0.0
                for i_ in range(sh_nprim[I]):
                    a = sh_exp[I, i_]
                    for j_ in range(sh_nprim[J]):
                        b = sh_exp[J, j_]
                        w = _primitive_weight(a, b, r2, sh_cmax[I, i_], sh_cmax[J, j_], la, lb)
                        if w <= cut_overlap:
                            continue
                        p = a + b
                        ip = 1.0 / p
                        kab = math.exp(-a * b * ip * r2)
                        Px = (a * Ax + b * Bx) * ip
                        Py = (a * Ay + b * By) * ip
                        Pz = (a * Az + b * Bz) * ip
                        _hermite_product(a, b, Px - Ax, Px - Bx, la, lb + 2, Ex)
                        _hermite_product(a, b, Py - Ay, Py - By, la, lb + 2, Ey)
                        _hermite_product(a, b, Pz - Az, Pz - Bz, la, lb + 2, Ez)
                        pot = w > cut_potential
                        if pot:
                            n_prim += 1
                            nh = off[L + 1]
                            for e in range(nh):
                                V[e] = 0.0
                            ix = int((Px - lo[0]) / h)
                            iy = int((Py - lo[1]) / h)
                            iz = int((Pz - lo[2]) / h)
                            box = box_id[(ix * dims[1] + iy) * dims[2] + iz]
                            # the short-range correction ends where w |h_q| exp(-T) falls below the threshold
                            tc0 = math.log(w) - log_thr
                            reach = _atom_range(p, inv_all, tc0 + log_all) + r_box
                            for l in range(lmax_ket + 1):
                                nl[l] = 0
                            for k_ in range(box_ptr[box], box_ptr[box + 1]):
                                dA = box_dist[k_]
                                near = dA < r_near
                                if not near and dA > reach:
                                    break
                                A = box_atoms[k_]
                                dx = Px - atom_xyz[A, 0]
                                dy = Py - atom_xyz[A, 1]
                                dz = Pz - atom_xyz[A, 2]
                                R2 = dx * dx + dy * dy + dz * dz
                                tA = tc0 + log_max[A]
                                for q in range(atom_ptr[A], atom_ptr[A + 1]):
                                    s2 = 1.0 / (1.0 + p * q_inv[q])
                                    rho = p * s2
                                    T = rho * R2
                                    if not near:
                                        if T > tA:
                                            break
                                        if T > tc0 + q_log[q]:
                                            continue
                                    l = q_l[q]
                                    n = nl[l]
                                    aX[l, 0, n] = dx
                                    aX[l, 1, n] = dy
                                    aX[l, 2, n] = dz
                                    aT[l, n] = T
                                    aR[l, n] = rho
                                    aM[l, n] = 0.0 if near else 1.0
                                    pr = 2.0 * PI * ip * math.sqrt(s2)
                                    if l == 0:
                                        pr *= h_[q_h[q]]
                                    else:
                                        for k in range(par_off[l + 1] - par_off[l]):
                                            aH[l, k, n] = h_[q_h[q] + k]
                                        if l % 2 == 1:
                                            pr = -pr
                                    aP[l, n] = pr
                                    n += 1
                                    n_short += 1
                                    if n == LANES:
                                        _flush(n, L, l, aX[l], aT[l], aR[l], aP[l], aM[l], aH[l], tab, nT, off, rec,
                                               par_off, sum_idx, fm, R, wk, V)
                                        n = 0
                                    nl[l] = n
                            for l in range(lmax_ket + 1):
                                if nl[l] > 0:
                                    _flush(nl[l], L, l, aX[l], aT[l], aR[l], aP[l], aM[l], aH[l], tab, nT, off, rec,
                                           par_off, sum_idx, fm, R, wk, V)
                            # point multipoles beyond the near range
                            mp.regular_harmonics(Px - cen[box, 0], Py - cen[box, 1], Pz - cen[box, 2], lmax, Rd)
                            mp.translate_local(local[box], lmax, Rd, L, n_big, pair_off, ent_LM, ent_coef, Lp)
                            f = (PI * ip) ** 1.5
                            for m in range(L + 1):
                                for e in range(off[m], off[m + 1]):
                                    s = 0.0
                                    for lm in range(m * m, (m + 1) * (m + 1)):
                                        s += D_reg[e, lm] * Lp[lm]
                                    V[e] += f * s
                        ov = (PI * ip) ** 1.5
                        for i in range(na):
                            fi = a0 + i
                            ax = bf_lmn[fi, 0]
                            ay = bf_lmn[fi, 1]
                            az = bf_lmn[fi, 2]
                            ci = bf_coef[fi, i_] * kab
                            for j in range(nb):
                                fj = b0 + j
                                bx = bf_lmn[fj, 0]
                                by = bf_lmn[fj, 1]
                                bz = bf_lmn[fj, 2]
                                cij = ci * bf_coef[fj, j_]
                                sx = Ex[ax, bx, 0]
                                sy = Ey[ay, by, 0]
                                sz = Ez[az, bz, 0]
                                tx = b * (2 * bx + 1) * sx - 2.0 * b * b * Ex[ax, bx + 2, 0]
                                if bx > 1:
                                    tx -= 0.5 * bx * (bx - 1) * Ex[ax, bx - 2, 0]
                                ty = b * (2 * by + 1) * sy - 2.0 * b * b * Ey[ay, by + 2, 0]
                                if by > 1:
                                    ty -= 0.5 * by * (by - 1) * Ey[ay, by - 2, 0]
                                tz = b * (2 * bz + 1) * sz - 2.0 * b * b * Ez[az, bz + 2, 0]
                                if bz > 1:
                                    tz -= 0.5 * bz * (bz - 1) * Ez[az, bz - 2, 0]
                                bS[i, j] += cij * ov * sx * sy * sz
                                v = ov * (tx * sy * sz + sx * ty * sz + sx * sy * tz)
                                if pot:
                                    for e in range(off[ax + ay + az + bx + by + bz + 1]):
                                        t = tuv[e, 0]
                                        u = tuv[e, 1]
                                        z = tuv[e, 2]
                                        if t <= ax + bx and u <= ay + by and z <= az + bz:
                                            v += Ex[ax, bx, t] * Ey[ay, by, u] * Ez[az, bz, z] * V[e]
                                bF[i, j] += cij * v
                for i in range(na):
                    for j in range(nb):
                        S[a0 + i, b0 + j] = bS[i, j]
                        F[a0 + i, b0 + j] += bF[i, j]
        counts[t_, 0] = n_prim
        counts[t_, 1] = n_short


class _Shells:
    """Arrays of the shells of ``basis`` (the shells of every group consecutive) for the pair kernels, and the
    division of space into boxes of edge ``h`` with the corner ``lo`` and ``dims`` boxes per direction."""

    def __init__(self, basis, shell_groups, box_size):
        coords, contr_norms, lmn, nprim, coeffs, prim_norms, expnts = pack_basis_arrays(basis)
        self.bf_coef = np.ascontiguousarray(contr_norms[:, None] * coeffs * prim_norms)
        self.bf_lmn = np.ascontiguousarray(lmn, dtype=np.int64)
        self.off, self.nbf, self.l = (np.ascontiguousarray(x, dtype=np.int64) for x in aux_shell_arrays(basis))
        self.cen = np.ascontiguousarray(coords[self.off])
        self.exp = np.ascontiguousarray(expnts[self.off])
        self.nprim = np.ascontiguousarray(np.asarray(nprim)[self.off], dtype=np.int64)
        self.cmax = np.maximum.reduceat(np.abs(self.bf_coef), self.off, axis=0)
        self.amin = np.array([self.exp[s, :self.nprim[s]].min() for s in range(self.off.shape[0])])
        self.group = np.ascontiguousarray(shell_groups, dtype=np.int64)
        self.lmax = int(self.l.max())
        self.lo = self.cen.min(axis=0) - 1e-6
        h = float(box_size)
        extent = self.cen.max(axis=0) - self.lo + 2e-6
        while np.prod(np.floor(extent / h) + 1.0) > 1e8:          # a very sparse system: larger boxes
            h *= 1.5
        self.h = h
        self.dims = (np.floor(extent / h) + 1).astype(np.int64)

    def pairs(self, cut_overlap, cut_potential, nthreads):
        """The significant pairs of shells and the boxes that contain a product of primitives:
        ``(pair_I, pair_J, cost, box_id, cen)`` with the index ``box_id`` of the box in the list of centres ``cen``."""
        occupied = np.zeros(int(np.prod(self.dims)), dtype=np.int32)
        row_ptr = np.zeros(self.off.shape[0] + 1, dtype=np.int64)
        empty = np.zeros(0, dtype=np.int64)
        args = (self.cen, self.l, self.nprim, self.exp, self.cmax, self.amin, self.group, float(cut_overlap),
                float(cut_potential))
        _find_pairs(False, *args, row_ptr, empty, empty, np.zeros(0), self.lo, self.h, self.dims, occupied, nthreads)
        row_ptr = np.cumsum(row_ptr)
        npairs = int(row_ptr[-1])
        pair_I = np.empty(npairs, dtype=np.int64)
        pair_J = np.empty(npairs, dtype=np.int64)
        cost = np.empty(npairs)
        if npairs:
            _find_pairs(True, *args, row_ptr, pair_I, pair_J, cost, self.lo, self.h, self.dims, occupied, nthreads)
        boxes = np.flatnonzero(occupied)
        occupied[boxes] = np.arange(boxes.shape[0])
        cen = np.empty((boxes.shape[0], 3))
        cen[:, 2] = self.lo[2] + (boxes % self.dims[2] + 0.5) * self.h
        cen[:, 1] = self.lo[1] + (boxes // self.dims[2] % self.dims[1] + 0.5) * self.h
        cen[:, 0] = self.lo[0] + (boxes // (self.dims[1] * self.dims[2]) + 0.5) * self.h
        return pair_I, pair_J, cost, occupied, cen


@functools.lru_cache(maxsize=4)
def _translation_table(l_small, l_big):
    """:func:`~pyfock.Integrals.multipole_helpers.translation_table`, kept for the next call (read-only arrays)."""
    return mp.translation_table(l_small, l_big)


class _HermiteTables:
    """Index tables of the Hermite functions for orbital shells up to ``lmaxo`` and the auxiliary primitives of
    ``potential``: ``tuv``, ``off``, ``rec`` (:func:`_hermite_index`), ``sum_idx[e, k]`` (the function with the sum of
    the indices of ``e`` and of row ``k`` of ``par_tuv``), ``D_reg`` (:func:`_harmonic_derivatives`) and ``boys``
    (the table of :func:`_boys_lanes`)."""

    def __init__(self, lmaxo, potential):
        self.order = 2 * lmaxo + potential.lmax
        self.tuv, self.off, self.rec = _hermite_index(self.order)
        pos = {tuple(int(x) for x in k): e for e, k in enumerate(self.tuv)}
        nb = int(self.off[2 * lmaxo + 1])
        self.sum_idx = np.array([[pos[tuple(int(x) + int(y) for x, y in zip(self.tuv[e], k))]
                                  for k in potential.par_tuv] for e in range(nb)], dtype=np.int64)
        self.D_reg = _harmonic_derivatives(2 * lmaxo, self.tuv[:nb])
        F_tab = _boys_table(self.order)
        nT = int(round(T_ASYM / BOYS_DT)) + 1
        self.boys = np.empty((nT, F_tab.shape[0] + 1))
        self.boys[:, :-1] = F_tab[:, :nT].T
        self.boys[:, -1] = np.exp(-BOYS_DT * np.arange(nT))


def add_intersubsystem_matrices(basis, shell_groups, potential, S, F, ncores=1, threshold=1e-11, cut_overlap=1e-14,
                                cut_potential=1e-11, box_size=2.0, separation=4.0, lmax=12, info=None):
    """
    Overlap, kinetic energy and potential between the shells of different groups.

    Parameters
    ----------
    basis : Basis
        Orbital basis (Cartesian functions), the shells of every group consecutive.
    shell_groups : (nshells,) int array
        Group (subsystem) of every shell, ascending.
    potential : FittedPotential
        The electrostatic potential.
    S, F : (nao, nao) ndarray
        The elements ``i > j`` between different groups are set in ``S`` and added to ``F`` (kinetic
        energy plus potential). Nothing else is touched.
    threshold : float
        Terms of the short-range correction that are neglected.
    cut_overlap, cut_potential : float
        Products of primitives are neglected when their overlap is smaller, for the overlap and kinetic
        energy and for the potential. The first must be tight, or ``S`` may lose its positive definiteness.
    box_size, separation, lmax
        Edge of the boxes (bohr), smallest distance of an atom that acts as a point multipole in units of the
        radius of a box, and order of the local expansions.
    info : dict, optional
        Receives counts and timings.
    """
    from timeit import default_timer as timer
    t0 = timer()
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    sh = _Shells(basis, shell_groups, box_size)
    pair_I, pair_J, cost, box_id, cen = sh.pairs(cut_overlap, cut_potential, nthreads)
    npairs = pair_I.shape[0]
    if npairs == 0:
        return
    t1 = timer()
    # ---- boxes
    nbox = cen.shape[0]
    r_box = 0.5 * math.sqrt(3.0) * sh.h
    r_near = float(separation) * r_box
    pot = potential
    inv_max = np.maximum.reduceat(pot.q_inv, pot.atom_ptr[:-1])
    log_max = np.maximum.reduceat(pot.q_log, pot.atom_ptr[:-1])
    log_thr = math.log(float(threshold))
    n_big = (lmax + 1) ** 2
    empty = np.zeros(0, dtype=np.int64)
    pair_off, ent_LM, ent_coef = _translation_table(max(pot.lmax, 2 * sh.lmax), int(lmax))
    p_min = 2.0 * float(sh.amin.min())
    w_max = 1.0
    tcut_max = math.log(w_max) - log_thr + float(log_max.max())
    cnt = np.zeros(nbox, dtype=np.int64)
    local = np.empty((nbox, n_big))
    bargs = (cen, r_near, r_box, pot.coords, pot.atom_l, pot.moments, inv_max, p_min, tcut_max, int(lmax), n_big,
             pair_off, ent_LM, ent_coef, float(separation) ** (-(lmax + 1.0)), nthreads)
    _box_data(*bargs, cnt, cnt, empty, np.zeros(0), local, False)
    box_ptr = np.zeros(nbox + 1, dtype=np.int64)
    box_ptr[1:] = np.cumsum(cnt)
    box_atoms = np.empty(int(box_ptr[-1]), dtype=np.int64)
    box_dist = np.empty(int(box_ptr[-1]))
    _box_data(*bargs, cnt, box_ptr, box_atoms, box_dist, local, True)
    t2 = timer()
    # ---- chunks of pairs of about equal cost, the most expensive first
    csum = np.cumsum(cost)
    nch = max(1, min(npairs, 64 * nthreads))
    cuts = np.searchsorted(csum, csum[-1] * np.arange(1, nch) / nch)
    chunk_ptr = np.unique(np.concatenate(([0], cuts, [npairs]))).astype(np.int64)
    chunk_order = np.ascontiguousarray(np.argsort(-np.add.reduceat(cost, chunk_ptr[:-1]), kind='stable'),
                                       dtype=np.int64)
    tb = _HermiteTables(sh.lmax, pot)
    counts = np.zeros((nthreads, 2), dtype=np.int64)
    _pair_kernel(pair_I, pair_J, chunk_ptr, chunk_order, sh.cen, sh.l, sh.off, sh.nbf, sh.nprim, sh.exp, sh.cmax,
                 sh.bf_coef, sh.bf_lmn, pot.coords, pot.atom_ptr, pot.q_inv, pot.q_l, pot.q_h, pot.q_log, inv_max,
                 log_max, pot.h, sh.lo, sh.h, sh.dims, box_id, cen, box_ptr, box_atoms, box_dist, local, r_near,
                 r_box, float(cut_overlap), float(cut_potential), log_thr, int(pot.lmax), int(lmax), n_big, pair_off,
                 ent_LM, ent_coef, tb.boys, tb.off, tb.tuv, tb.rec, pot.par_off, pot.par_tuv, tb.sum_idx, tb.D_reg,
                 S, F, counts, nthreads)
    if info is not None:
        info.update(pairs=npairs, boxes=nbox, products=int(counts[:, 0].sum()), short_range=int(counts[:, 1].sum()),
                    t_pairs=t1 - t0, t_boxes=t2 - t1, t_kernel=timer() - t2)
