"""
Batched four-center Coulomb (J) and exchange (K) matrices by the McMurchie-Davidson scheme: the default integral
scheme (``'md'``) of :mod:`~pyfock.Integrals.jk_4c2e`.

Many shell quartets of the same type are evaluated together, one per SIMD *lane* (:data:`LANES` lanes), so that the
vector units of the CPU are used in every step (:mod:`~pyfock.Integrals.simd_lanes`), whatever the contraction
length. The matrices are ``J_ab = sum_cd (ab|cd) D_cd`` and ``K_ac = sum_bd (ab|cd) D_bd`` over the Cartesian
functions for a symmetric ``D``.

Integrals
---------
The product of two primitives is expanded in Hermite Gaussians ``Lambda_tuv = (d/dP)^tuv exp(-p r_P^2)``, whose
coefficients ``E^ab_t`` depend on the shell pair alone and are computed once. Between Hermite Gaussians the integrals
are ``R_{t+u}(P - Q)``, from the Boys functions by one short recurrence, and

    (ab|cd) = sum_t E^ab_t sum_u (-1)^u E^cd_u R_{t+u} .

One bra pair is combined with a batch of ket pairs of one family. For every primitive pair of the bra the ket sum
over ``u`` (and over the ket primitives) gives ``(t|cd)``, the bra sum over ``t`` then the integrals. The expansions
are stored without their zeros: ``E^ab_t`` vanishes unless ``t_x <= a_x + b_x`` (and so on for y and z).

The operator is ``c1 / r + c2 erf(omega r) / r`` (``exchange``). It enters only through the Boys functions, whose two
sets are added before the recurrence. The exchange matrix of a range-separated hybrid therefore needs one pass over
the quartets instead of one for ``1 / r`` and one for the long-range operator.

Families, batches and screening
-------------------------------
The shell pairs are grouped in *families* of equal angular momenta and similar contraction length, sorted by their
Schwarz factor ``Q = sqrt(max |(ab|ab)|)``. For a bra pair the significant range of a family is found by bisection.
Its quartets are then selected by the density-weighted bounds of :mod:`~pyfock.Integrals.jk_4c2e` and packed into
batches, whose lanes are full except in the last one. Primitive pairs are sorted by their own Schwarz factor, which
ends the loops over the primitives early.

Coulomb matrix without integral blocks
--------------------------------------
For J alone the density is transformed instead of the integrals: ``D_u = sum_cd (-1)^u E^cd_u D_cd`` for every
primitive pair, then ``V_t = sum_kets sum_u R_{t+u} D_u``, and ``J_ab = sum_t E^ab_t V_t``. No integral of the original
functions is formed. This is the path of the functionals without exact exchange, and of the J of the range-separated
hybrids, whose exchange operator is not that of J. When K is needed with ``1 / r``, J comes from the same quartets.

Stored integrals
----------------
:meth:`BatchedPlan.store` keeps the blocks with ``Q_ab Q_cd`` above a threshold in their lane layout, so that the later
contractions run on whole batches. Blocks with ``Q_ab Q_cd`` below :data:`SINGLE_STORE` are kept in single precision,
whose rounding error is then below the screening threshold. The matrices are accumulated in double precision.

Threads take groups of bra pairs from a shared counter, the most expensive families first, and accumulate into
matrices of their own.

L. E. McMurchie and E. R. Davidson, J. Comput. Phys. 26, 218 (1978);
G. R. Ahmadi and J. Almlof, Chem. Phys. Lett. 246, 364 (1995) (density in Hermite Gaussians);
M. Haeser and R. Ahlrichs, J. Comput. Chem. 10, 104 (1989) (density-weighted screening).
"""
import math

import numba
import numpy as np
from numba import njit, prange, types

from .parallel_helpers import fetch_increment, function_address, indirect_call
from .simd_lanes import (BLOCK, add_scaled, boys_function, bra_tiles, gather_records, hermite_function, ket_tiles,
                         pair_tiles, recurrence_row, scale_rows, sum_indexed, sum_strided)

__all__ = ['BatchedPlan', 'LANES']

FAST = dict(cache=True, fastmath=True, nogil=True, error_model='numpy', boundscheck=False)
# Shell quartets evaluated together.
LANES = 32
# Boys function table: Taylor coefficients on the grid 0, BOYS_SPACING, ..., BOYS_TMAX (asymptotic form beyond).
BOYS_SPACING = 0.1
BOYS_TMAX = 120.0
BOYS_TERMS = 7
# Primitive quartets are skipped below these fractions of the threshold of their shell quartet (K, J with K) or of the
# threshold itself (J alone).
PRIMITIVE_FACTOR = 1e-2
PRIMITIVE_FACTOR_J = 1e-1
# Stored blocks whose integrals are below this are kept in single precision.
SINGLE_STORE = 1e-6
# Upper ends of the contraction lengths (primitive pairs) that share a family.
CONTRACTION_CLASSES = (1, 2, 4, 9)
# Bra pairs per task of the dynamic schedule.
TASK_PAIRS = 4
# Numbers per primitive pair before its expansion coefficients: p, P_x, P_y, P_z, Schwarz factor and padding.
HEADER = 8

TWO_PI_52 = 2.0 * math.pi ** 2.5
BOYS_INVERSE = np.array([0.0] + [1.0 / (2 * m - 1) for m in range(1, 40)])

_boys_coulomb, _boys_long_range, _boys_mixed = (boys_function(k, BOYS_SPACING, BOYS_TMAX, BOYS_TERMS) for k in range(3))
(_hermite_0, _hermite_1, _hermite_2, _hermite_3, _hermite_4, _hermite_5, _hermite_6, _hermite_7,
 _hermite_8) = (hermite_function(L) for L in range(9))


# ----------------------------------------------------------------------------
# Tables of the shell classes
# ----------------------------------------------------------------------------
class ShellClasses:
    """
    Cartesian triples up to order ``4 lmax + 1`` and, for every class of shell pairs ``(l_a >= l_b)``, the Hermite
    indices of the nonzero expansion coefficients of every component pair.
    """

    def __init__(self, lmax, components):
        from .jk_4c2e import _boys_table, _cart_tables
        order = 4 * lmax + 1
        self.lmax = lmax
        self.xyz, self.offset, index, self.lower, self.direction = _cart_tables(order)
        # row t, column u: the index of the triple t + u (t up to 2 lmax + 1, for derivatives)
        nt, nu = self.offset[2 * lmax + 2], self.offset[2 * lmax + 1]
        s = self.xyz[:nt, None, :] + self.xyz[None, :nu, :]
        self.sums = np.ascontiguousarray(index[s[..., 0], s[..., 1], s[..., 2]])
        self.sign = (-1.0) ** self.xyz.sum(axis=1)
        self.shells = np.array([(a, b) for a in range(lmax + 1) for b in range(a + 1)], dtype=np.int64)
        self.order = self.shells.sum(axis=1)
        self.nfunc = (self.shells + 1) * (self.shells + 2) // 2
        starts, first, hermite, triples = [0], [0], [], []
        ends = []
        for a, b in self.shells:
            n0 = len(hermite)
            for A in components[a]:
                for B in components[b]:
                    ends.append(len(hermite) - n0)
                    m = [int(A[d] + B[d]) for d in range(3)]
                    terms = sorted((int(index[t, u, v]), t, u, v) for t in range(m[0] + 1) for u in range(m[1] + 1)
                                   for v in range(m[2] + 1))
                    hermite += [t[0] for t in terms]
                    triples += [t[1:] for t in terms]
            ends.append(len(hermite) - n0)
            starts.append(len(ends))
            first.append(len(hermite))
        self.comp0 = np.array(starts, dtype=np.int64)       # class -> its component pointers
        self.comp_ptr = np.array(ends, dtype=np.int64)      # component -> its coefficients, relative to the class
        self.coef0 = np.array(first, dtype=np.int64)        # class -> its coefficients
        self.hermite = np.array(hermite, dtype=np.int64)
        self.triples = np.array(triples, dtype=np.int64).reshape(-1, 3)
        self.nrec = HEADER + np.diff(self.coef0)
        rows = [self.sums[:, self.hermite[self.coef0[c]:self.coef0[c + 1]]].ravel() for c in range(len(self.shells))]
        self.sums0 = np.concatenate(([0], np.cumsum([r.size for r in rows]))).astype(np.int64)
        self.ket_sums = np.concatenate(rows)
        table = _boys_table(order)[:, ::2]                  # spacing 0.05 -> BOYS_SPACING
        T = np.arange(table.shape[1]) * BOYS_SPACING
        self.boys = np.empty((order + 1, T.size, BLOCK))
        for k in range(BOYS_TERMS):
            self.boys[:, :, k] = table[k:k + order + 1] / math.factorial(k)
        self.boys[:, :, BOYS_TERMS] = np.exp(-T)
        nmax = (lmax + 1) * (lmax + 2) // 2
        # rows of the work arrays: coefficients of one primitive pair, Boys functions, Hermite integrals, (t|cd), (ab|cd),
        # shell blocks
        self.sizes = np.array([self.nrec.max() + BLOCK, 2 * (order + 2), self.offset[order + 1], nt * nmax ** 2, nmax ** 4,
                               4 * nmax ** 2 + 1], dtype=np.int64)
        self.tables = (self.shells, self.order, self.nfunc, self.nrec, self.comp0, self.comp_ptr, self.coef0, self.hermite,
                       self.sums0, self.ket_sums, self.sign, self.sums, self.offset, self.xyz, self.lower, self.direction)


@njit(**FAST)
def _expansion(la, lb, p, xa, xb, E):
    """``E[i, j, t]`` of ``(x - A)^i (x - B)^j`` over a primitive pair, without its exponential prefactor
    (``xa = P - A``, ``xb = P - B``)."""
    h = 0.5 / p
    for i in range(la + 1):
        for j in range(lb + 1):
            for t in range(la + lb + 2):
                E[i, j, t] = 0.0
    E[0, 0, 0] = 1.0
    for i in range(1, la + 1):
        for t in range(i + 1):
            E[i, 0, t] = (h * E[i - 1, 0, t - 1] if t > 0 else 0.0) + xa * E[i - 1, 0, t] + (t + 1) * E[i - 1, 0, t + 1]
    for i in range(la + 1):
        for j in range(1, lb + 1):
            for t in range(i + j + 1):
                E[i, j, t] = ((h * E[i, j - 1, t - 1] if t > 0 else 0.0) + xb * E[i, j - 1, t]
                              + (t + 1) * E[i, j - 1, t + 1])


@njit(parallel=True, **FAST)
def _pair_records(pair_sh, pair_cls, pp0, ppn, rec, pp_p, pp_x, pp_y, pp_z, pp_c, sh_cen, sh_off, sh_nbf, sh_l,
                  bfs_lmn, comp_scale, nrec, comp0, comp_ptr, coef0, triples, total, nchunk):
    """
    The record of every primitive pair ``k`` at ``rec[k]``: the header and its expansion coefficients, in the ket form
    ``(-1)^u E_u``. They contain the contraction coefficients, the normalization and ``sqrt(2 pi^(5/2)) / p``.
    """
    data = np.zeros(total)
    npair = pair_sh.shape[0]
    f = math.sqrt(TWO_PI_52)
    for ch in prange(nchunk):
        E = np.zeros((3, 6, 6, 12))
        for i in range(ch * npair // nchunk, (ch + 1) * npair // nchunk):
            X, Y = pair_sh[i, 0], pair_sh[i, 1]
            c = pair_cls[i]
            for k in range(pp0[i], pp0[i] + ppn[i]):
                o = rec[k]
                p = pp_p[k]
                P = (pp_x[k], pp_y[k], pp_z[k])
                data[o] = p
                for d in range(3):
                    data[o + 1 + d] = P[d]
                    _expansion(sh_l[X], sh_l[Y], p, P[d] - sh_cen[X, d], P[d] - sh_cen[Y, d], E[d])
                o += HEADER
                n = comp0[c]
                for x in range(sh_off[X], sh_off[X] + sh_nbf[X]):
                    for y in range(sh_off[Y], sh_off[Y] + sh_nbf[Y]):
                        s = f * pp_c[k] / p * comp_scale[x] * comp_scale[y]
                        for r in range(comp_ptr[n], comp_ptr[n + 1]):
                            t, u, v = triples[coef0[c] + r]
                            e = (s * E[0, bfs_lmn[x, 0], bfs_lmn[y, 0], t] * E[1, bfs_lmn[x, 1], bfs_lmn[y, 1], u]
                                 * E[2, bfs_lmn[x, 2], bfs_lmn[y, 2], v])
                            data[o + r] = -e if (t + u + v) & 1 else e
                        n += 1
    return data


# ----------------------------------------------------------------------------
# One batch
# ----------------------------------------------------------------------------
@njit(**FAST)
def _padded(n):
    """``n`` rounded up to a multiple of the block of lanes: :func:`~pyfock.Integrals.simd_lanes.gather_records` writes
    whole blocks of rows."""
    return (n + BLOCK - 1) // BLOCK * BLOCK


@njit(**FAST)
def _work_arrays(sizes, coefficient_rows):
    """Work arrays of one thread. ``coefficient_rows``: the rows of the coefficients of a batch, all primitive pairs."""
    return (np.zeros((coefficient_rows, LANES)), np.zeros((3, LANES)), np.zeros((sizes[1], LANES)),
            np.zeros((sizes[2], LANES)), np.zeros((sizes[3], LANES)), np.zeros((sizes[4], LANES)),
            np.zeros((sizes[5], LANES)), np.zeros((sizes[5], LANES)), np.zeros(sizes[0]))


@njit(**FAST)
def _boys(n, L, pairs, dist, F, boys, p, px, py, pz, operator):
    c1, c2, omega2 = operator
    if omega2 == 0.0:
        _boys_coulomb(n, L, pairs, dist, F, boys, BOYS_INVERSE, p, px, py, pz, c1, c2, omega2)
    elif c1 == 0.0:
        _boys_long_range(n, L, pairs, dist, F, boys, BOYS_INVERSE, p, px, py, pz, c1, c2, omega2)
    else:
        _boys_mixed(n, L, pairs, dist, F, boys, BOYS_INVERSE, p, px, py, pz, c1, c2, omega2)


@njit(**FAST)
def _hermite(n, L, F, dist, R, factor, row, mode, scratch, offset, xyz, lower, direction):
    """Hermite integrals of :func:`~pyfock.Integrals.simd_lanes.hermite_function` for any ``L``."""
    n = (n + BLOCK - 1) // BLOCK * BLOCK
    if L == 0:
        _hermite_0(n, F, dist, R, factor, row, mode)
    elif L == 1:
        _hermite_1(n, F, dist, R, factor, row, mode)
    elif L == 2:
        _hermite_2(n, F, dist, R, factor, row, mode)
    elif L == 3:
        _hermite_3(n, F, dist, R, factor, row, mode)
    elif L == 4:
        _hermite_4(n, F, dist, R, factor, row, mode)
    elif L == 5:
        _hermite_5(n, F, dist, R, factor, row, mode)
    elif L == 6:
        _hermite_6(n, F, dist, R, factor, row, mode)
    elif L == 7:
        _hermite_7(n, F, dist, R, factor, row, mode)
    elif L == 8:
        _hermite_8(n, F, dist, R, factor, row, mode)
    else:
        S = R if mode == 0 else scratch
        for k in range(n):
            S[0, k] = F[L, k]
        for m in range(L - 1, -1, -1):
            for g in range(offset[L - m + 1] - 1, 0, -1):
                d = direction[g]
                low = lower[g, d]
                recurrence_row(n, S, g, dist, d, low, lower[low, d], xyz[low, d])
            for k in range(n):
                S[0, k] = F[m, k]
        if mode != 0:
            scale_rows(n, offset[L + 1], R, S, factor, row, 1 if mode == 2 else 0)


@njit(**FAST)
def _batch(n, i, kets, thr_prim, ci, cj, ppn, rec0, data, operator, T, pairs, first, work, boys):
    """
    Normalized integrals ``(ab|cd)`` of bra pair ``i`` (class ``ci``) and the ``n`` ket pairs ``kets`` (class ``cj``) in
    ``V[ab ncd + cd, lane]``, ``V = work[5]``.
    """
    (shells, order, nfunc, nrec, comp0, comp_ptr, coef0, hermite, sums0, ket_sums, sign, sums, offset, xyz, lower,
     direction) = T
    coef, dist, F, R, H, V, D, S, e = work
    nr = nrec[cj]
    ne = nr - HEADER
    height = _padded(ne)
    padding = data.shape[0] - nrec.max() - 2 * BLOCK       # a record with p = 1 and no coefficients
    nb = 0
    for k in range(n):
        nb = max(nb, ppn[kets[k]])
    full = (n + BLOCK - 1) // BLOCK * BLOCK
    for b in range(nb):
        for k in range(full):
            first[k] = rec0[kets[k]] + b * nr if k < n and b < ppn[kets[k]] else padding
        gather_records(n, pairs[b], data, first, HEADER)
        for k in range(full):
            first[k] += HEADER
        gather_records(n, coef[b * height:(b + 1) * height], data, first, ne)
    li, lj = order[ci], order[cj]
    L = li + lj
    nt = offset[li + 1]
    nab = nfunc[ci, 0] * nfunc[ci, 1]
    ncd = nfunc[cj, 0] * nfunc[cj, 1]
    ket_ptr = comp_ptr[comp0[cj]:comp0[cj + 1]]
    bra_ptr = comp_ptr[comp0[ci]:comp0[ci + 1]]
    bra_t = hermite[coef0[ci]:coef0[ci + 1]]
    k0 = sums0[cj]
    started = 0
    for a in range(ppn[i]):
        o = rec0[i] + a * nrec[ci]
        qa = data[o + 4]
        summed = 0
        for b in range(nb):
            q = 0.0
            for k in range(n):
                q = max(q, pairs[b, 4, k])
            if qa * q < thr_prim:
                break
            _boys(n, L, pairs[b], dist, F, boys, data[o], data[o + 1], data[o + 2], data[o + 3], operator)
            if lj == 0:
                _hermite(n, L, F, dist, H, coef, b * height, 1 + summed, R, offset, xyz, lower, direction)
            else:
                _hermite(n, L, F, dist, R, coef, 0, 0, R, offset, xyz, lower, direction)
                for c in range(ncd):
                    ket_tiles(n, nt, H, c, ncd, summed, coef, b * height + ket_ptr[c], 1, R, ket_sums, k0 + ket_ptr[c], ne,
                              ket_ptr[c + 1] - ket_ptr[c])
            summed = 1
        if summed == 0:
            break
        o += HEADER
        for t in range(bra_t.shape[0]):
            e[t] = data[o + t] * sign[bra_t[t]]
        for c in range(nab):
            bra_tiles(n, ncd, V, c * ncd, started, e, H, bra_t, bra_ptr[c], bra_ptr[c + 1] - bra_ptr[c])
        started = 1
    if started == 0:
        for c in range(nab * ncd):
            for k in range(full):
                V[c, k] = 0.0


def _signatures():
    """The argument types of :func:`_batch` and :func:`_coulomb_block`."""
    i, f = types.int64, types.float64
    vector, matrix, table, integers = f[::1], f[:, ::1], f[:, :, ::1], i[::1]
    operator = types.UniTuple(f, 3)
    tables = types.Tuple((i[:, ::1], integers, i[:, ::1], *[integers] * 7, vector, i[:, ::1], integers, i[:, ::1], i[:, ::1],
                          integers))
    work = types.Tuple((*[matrix] * 8, vector))
    return ((i, i, integers, f, i, i, integers, integers, vector, operator, tables, table, integers, work, table),
            (i, types.boolean, *[i] * 8, matrix, matrix, vector, tables, matrix, matrix, matrix, table, operator))


# The two kernels are called through their addresses: one compiled copy of each then serves all passes, which would
# otherwise compile them again and again.
_BATCH, _COULOMB_BLOCK = _signatures()
_call_batch, _call_block = indirect_call([_BATCH]), indirect_call([_COULOMB_BLOCK])


# ----------------------------------------------------------------------------
# Contraction of a batch
# ----------------------------------------------------------------------------
@njit(inline='always', **FAST)
def _take(n, D, o, source, at, m):
    """``D[o + r, k] = source[at[k] + r]``, ``r < m``."""
    for r in range(m):
        d = D[o + r]
        for k in range(n):
            d[k] = source[at[k] + r]


@njit(inline='always', **FAST)
def _put(n, S, o, target, at, m):
    """``target[at[k] + r] += S[o + r, k]``, ``r < m``."""
    for r in range(m):
        s = S[o + r]
        for k in range(n):
            target[at[k] + r] += s[k]


@njit(**FAST)
def _contract_k(n, x0, nx, y0, ny, z0, nz, w0, nw, V, dmat, G, D, S):
    """Adds the exchange contributions of a batch to the half matrix ``G`` (``K = G + G^T``)."""
    ncd = nz * nw
    d_yz = ny * nw
    d_xw = d_yz + ny * nz
    d_xz = d_xw + nx * nw
    for y in range(ny):
        _take(n, D, y * nw, dmat[y0 + y], w0, nw)
        _take(n, D, d_yz + y * nz, dmat[y0 + y], z0, nz)
    for x in range(nx):
        _take(n, D, d_xw + x * nw, dmat[x0 + x], w0, nw)
        _take(n, D, d_xz + x * nz, dmat[x0 + x], z0, nz)
    for x in range(nx):
        o = x * ny * ncd
        pair_tiles(n, nz, S, 0, V, o, nw, ncd, 1, D, 0, ny, nw)
        pair_tiles(n, nw, S, nz, V, o, 1, ncd, nw, D, d_yz, ny, nz)
        _put(n, S, 0, G[x0 + x], z0, nz)
        _put(n, S, nz, G[x0 + x], w0, nw)
    for y in range(ny):
        o = y * ncd
        pair_tiles(n, nz, S, 0, V, o, nw, ny * ncd, 1, D, d_xw, nx, nw)
        pair_tiles(n, nw, S, nz, V, o, 1, ny * ncd, nw, D, d_xz, nx, nz)
        _put(n, S, 0, G[y0 + y], z0, nz)
        _put(n, S, nz, G[y0 + y], w0, nw)


@njit(**FAST)
def _contract_j(n, nab, ncd, V, pair_d, bra, kets, pair_h, D, S):
    """Adds the Coulomb contributions of a batch to the half matrix ``pair_h`` (``J = 2 (H + H^T)``), which like the
    density ``pair_d`` is stored in the order of the shell pairs."""
    _take(n, D, 0, pair_d, kets, ncd)
    for ab in range(nab):
        pair_tiles(n, 1, S, 0, V, ab * ncd, 0, 0, 1, D, 0, 1, ncd)
        h = 0.0
        for k in range(n):
            h += S[0, k]
        pair_h[bra + ab] += h
    for c in range(ncd):
        sum_strided(n, S, c, pair_d, bra, V, c, ncd, nab)
    _put(n, S, 0, pair_h, kets, ncd)


# ----------------------------------------------------------------------------
# Schwarz factors
# ----------------------------------------------------------------------------
@njit(parallel=True, **FAST)
def _schwarz(address, cls, ppn, rec0, data, operator, T, sizes, maxprim, coefficient_rows, boys, nchunk):
    """``sqrt(max |(ab|ab)|)`` of every (shell or primitive) pair."""
    npair = cls.shape[0]
    nfunc = T[2]
    Q = np.empty(npair)
    for ch in prange(nchunk):
        work = _work_arrays(sizes, coefficient_rows)
        pairs = np.zeros((maxprim, HEADER, LANES))
        first = np.empty(LANES, dtype=np.int64)
        kets = np.empty(LANES, dtype=np.int64)
        V = work[5]
        for i in range(ch * npair // nchunk, (ch + 1) * npair // nchunk):
            c = cls[i]
            kets[0] = i
            _call_batch(address, (1, i, kets, 0.0, c, c, ppn, rec0, data, operator, T, pairs, first, work, boys))
            nab = nfunc[c, 0] * nfunc[c, 1]
            m = 0.0
            for ab in range(nab):
                m = max(m, abs(V[ab * nab + ab, 0]))
            Q[i] = math.sqrt(m)
    return Q


# ----------------------------------------------------------------------------
# Passes over the quartets
# ----------------------------------------------------------------------------
@njit(**FAST)
def _pair_density(dmat, pair_sh, pair_off, sh_off, sh_nbf):
    """The density elements of every shell pair, in the order of the pairs."""
    pair_d = np.empty(pair_off[-1])
    for j in range(pair_sh.shape[0]):
        o = pair_off[j]
        for z in range(sh_off[pair_sh[j, 0]], sh_off[pair_sh[j, 0]] + sh_nbf[pair_sh[j, 0]]):
            for w in range(sh_off[pair_sh[j, 1]], sh_off[pair_sh[j, 1]] + sh_nbf[pair_sh[j, 1]]):
                pair_d[o] = dmat[z, w]
                o += 1
    return pair_d


@njit(**FAST)
def _range_end(Q, j0, j1, limit):
    """First pair in ``j0..j1`` (``Q`` decreasing) with ``Q < limit``."""
    while j0 < j1:
        mid = (j0 + j1) >> 1
        if Q[mid] >= limit:
            j0 = mid + 1
        else:
            j1 = mid
    return j0


@njit(**FAST)
def _select(j0, j1, qi, thr, Q, sz, sw, d_bra, d_pair, d_xy4, with_j, with_k, kets, bounds):
    """The significant ket pairs of ``j0..j1`` and the density factors of their bounds. No branches, so that the loop does
    not stall."""
    n = 0
    for j in range(j0, j1):
        d = 0.0
        if with_k:
            d = max(d_bra[sz[j]], d_bra[sw[j]])
        if with_j:
            d = max(d, max(d_pair[j], d_xy4))
        kets[n] = j
        bounds[n] = d
        n += qi * Q[j] * d >= thr
    return n


@njit(**FAST)
def _evaluate_list(address, kets, bounds, nket, i, ci, cj, thr, lanes, P, T, operator, pairs, work, boys, dmat, G, pair_d,
                   pair_h, with_j, with_k):
    """Evaluates and contracts the quartets of bra pair ``i`` with a list of ket pairs."""
    sh_off, sh_nbf, pair_sh, pair_off, ppn, rec0, data = P
    first, z0, w0, at = lanes
    V, D, S = work[5], work[6], work[7]
    X, Y = pair_sh[i, 0], pair_sh[i, 1]
    nx, ny = sh_nbf[X], sh_nbf[Y]
    nz, nw = T[2][cj, 0], T[2][cj, 1]
    for s in range(0, nket, LANES):
        n = min(LANES, nket - s)
        d = 0.0
        plain = X != Y
        for k in range(n):
            j = kets[s + k]
            Z, W = pair_sh[j, 0], pair_sh[j, 1]
            z0[k] = sh_off[Z]
            w0[k] = sh_off[W]
            at[k] = pair_off[j]
            plain = plain and Z != W and i != j
            d = max(d, bounds[s + k])
        _call_batch(address, (n, i, kets[s:s + n], PRIMITIVE_FACTOR * thr / d, ci, cj, ppn, rec0, data, operator, T, pairs,
                              first, work, boys))
        if not plain:
            for k in range(n):
                f = _degeneracy(i, kets[s + k], pair_sh)
                for c in range(nx * ny * nz * nw):
                    V[c, k] *= f
        if with_k:
            _contract_k(n, sh_off[X], nx, sh_off[Y], ny, z0, nz, w0, nw, V, dmat, G, D, S)
        if with_j:
            _contract_j(n, nx * ny, nz * nw, V, pair_d, pair_off[i], at, pair_h, D, S)


@njit(inline='always', **FAST)
def _degeneracy(i, j, pair_sh):
    """1/2 for equal shells in the bra, equal shells in the ket and equal pairs, each."""
    f = 1.0
    if pair_sh[i, 0] == pair_sh[i, 1]:
        f *= 0.5
    if pair_sh[j, 0] == pair_sh[j, 1]:
        f *= 0.5
    if i == j:
        f *= 0.5
    return f


@njit(parallel=True, **FAST)
def _direct_pass(address, nthreads, counter, tasks, families, family_cls, Q, P, T, operator, sizes, maxprim,
                 coefficient_rows, boys, dmat, d_shell, d_max, thr, with_j, with_k, group, quartets):
    """Half matrices of every thread. ``quartets`` 1 (2): only those whose two pairs carry the same (different)
    labels ``group``."""
    sh_off, sh_nbf, pair_sh, pair_off, ppn, rec0, data = P
    nbf, npair = dmat.shape[0], pair_sh.shape[0]
    G = np.zeros((nthreads, nbf, nbf) if with_k else (nthreads, 1, 1))
    H = np.zeros((nthreads, pair_off[npair]) if with_j else (nthreads, 1))
    pair_d = _pair_density(dmat, pair_sh, pair_off, sh_off, sh_nbf)
    sz, sw = pair_sh[:, 0].copy(), pair_sh[:, 1].copy()
    d_pair = np.empty(npair)
    for j in range(npair):
        d_pair[j] = 4.0 * d_shell[sz[j], sw[j]]
    d_limit = 4.0 * d_max if with_j else d_max
    for th in prange(nthreads):
        work = _work_arrays(sizes, coefficient_rows)
        pairs = np.zeros((maxprim, HEADER, LANES))
        lanes = (np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64),
                 np.empty(LANES, dtype=np.int64))
        d_bra = np.empty(d_shell.shape[0])
        kets = np.empty(npair + 1, dtype=np.int64)
        bounds = np.empty(npair + 1)
        while True:
            t = fetch_increment(counter)
            if t >= tasks.shape[0]:
                break
            fi = tasks[t, 0]
            for i in range(tasks[t, 1], tasks[t, 2]):
                X, Y = pair_sh[i, 0], pair_sh[i, 1]
                for A in range(d_bra.shape[0]):
                    d_bra[A] = max(d_shell[X, A], d_shell[Y, A])
                for fj in range(fi + 1):
                    j0 = i if fj == fi else families[fj]
                    j1 = _range_end(Q, j0, families[fj + 1], thr / (Q[i] * d_limit))
                    if j1 == j0:
                        continue
                    n = _select(j0, j1, Q[i], thr, Q, sz, sw, d_bra, d_pair, d_pair[i], with_j, with_k, kets, bounds)
                    if quartets != 0:
                        n = _filter(kets, bounds, n, group, group[i], quartets)
                    if n > 0:
                        _evaluate_list(address, kets, bounds, n, i, family_cls[fi], family_cls[fj], thr, lanes, P, T, operator,
                                       pairs, work, boys, dmat, G[th], pair_d, H[th], with_j, with_k)
    return H, G


@njit(**FAST)
def _filter(kets, bounds, n, group, label, quartets):
    m = 0
    for k in range(n):
        same = group[kets[k]] == label
        if same == (quartets == 1):
            kets[m] = kets[k]
            bounds[m] = bounds[k]
            m += 1
    return m


@njit(parallel=True, **FAST)
def _sum_exchange(G):
    """``K = G + G^T`` of the half matrices of the threads."""
    nbf = G.shape[1]
    half = np.empty((nbf, nbf))
    for a in prange(nbf):
        for b in range(nbf):
            half[a, b] = G[0, a, b]
        for th in range(1, G.shape[0]):
            for b in range(nbf):
                half[a, b] += G[th, a, b]
    K = np.empty((nbf, nbf))
    for a in prange(nbf):
        for b in range(nbf):
            K[a, b] = half[a, b] + half[b, a]
    return K


@njit(parallel=True, **FAST)
def _sum_coulomb(H, factor, nbf, pair_sh, pair_off, sh_off, sh_nbf):
    """The symmetric matrix with the elements ``factor sum_threads H`` of the shell pairs (added over both orders)."""
    J = np.zeros((nbf, nbf))
    for i in prange(pair_sh.shape[0]):
        x0, y0 = sh_off[pair_sh[i, 0]], sh_off[pair_sh[i, 1]]
        nx, ny = sh_nbf[pair_sh[i, 0]], sh_nbf[pair_sh[i, 1]]
        for x in range(nx):
            for y in range(ny):
                s = 0.0
                for th in range(H.shape[0]):
                    s += H[th, pair_off[i] + x * ny + y]
                    if x0 == y0:
                        s += H[th, pair_off[i] + y * ny + x]
                J[x0 + x, y0 + y] = factor * s
                J[y0 + y, x0 + x] = factor * s
    return J


# ----------------------------------------------------------------------------
# Stored integrals
# ----------------------------------------------------------------------------
@njit(parallel=True, **FAST)
def _store_sizes(tasks, families, family_cls, Q, nfunc, thr, npair):
    """Elements of every bra pair in the double and in the single precision store."""
    sizes = np.zeros((2, npair + 1), dtype=np.int64)
    for t in prange(tasks.shape[0]):
        fi = tasks[t, 0]
        ci = family_cls[fi]
        for i in range(tasks[t, 1], tasks[t, 2]):
            for fj in range(fi + 1):
                cj = family_cls[fj]
                j0 = i if fj == fi else families[fj]
                j1 = _range_end(Q, j0, families[fj + 1], thr / Q[i])
                nc = nfunc[ci, 0] * nfunc[ci, 1] * nfunc[cj, 0] * nfunc[cj, 1]
                for s in range(j0, j1, LANES):
                    width = (min(LANES, j1 - s) + BLOCK - 1) // BLOCK * BLOCK
                    sizes[1 if Q[i] * Q[s] < SINGLE_STORE else 0, i + 1] += nc * width
    return sizes


@njit(**FAST)
def _store_block(address, n, i, s, ci, cj, thr, P, T, operator, pairs, first, kets, work, boys, out):
    pair_sh, ppn, rec0, data = P[2], P[4], P[5], P[6]
    V = work[5]
    for k in range(n):
        kets[k] = s + k
    _call_batch(address, (n, i, kets, PRIMITIVE_FACTOR * thr, ci, cj, ppn, rec0, data, operator, T, pairs, first, work, boys))
    width = (n + BLOCK - 1) // BLOCK * BLOCK
    nc = out.shape[0] // width
    for c in range(nc):
        for k in range(width):
            out[c * width + k] = V[c, k] if k < n else 0.0
    for k in range(n):
        f = _degeneracy(i, s + k, pair_sh)
        if f != 1.0:
            for c in range(nc):
                out[c * width + k] *= f


@njit(parallel=True, **FAST)
def _store_pass(address, nthreads, counter, tasks, families, family_cls, Q, P, T, operator, sizes, maxprim,
                coefficient_rows, boys, thr, offsets, values, values_single):
    nfunc = T[2]
    for th in prange(nthreads):
        work = _work_arrays(sizes, coefficient_rows)
        pairs = np.zeros((maxprim, HEADER, LANES))
        first = np.empty(LANES, dtype=np.int64)
        kets = np.empty(LANES, dtype=np.int64)
        while True:
            t = fetch_increment(counter)
            if t >= tasks.shape[0]:
                break
            fi = tasks[t, 0]
            ci = family_cls[fi]
            for i in range(tasks[t, 1], tasks[t, 2]):
                o0, o1 = offsets[0, i], offsets[1, i]
                for fj in range(fi + 1):
                    cj = family_cls[fj]
                    j0 = i if fj == fi else families[fj]
                    j1 = _range_end(Q, j0, families[fj + 1], thr / Q[i])
                    nc = nfunc[ci, 0] * nfunc[ci, 1] * nfunc[cj, 0] * nfunc[cj, 1]
                    for s in range(j0, j1, LANES):
                        n = min(LANES, j1 - s)
                        size = nc * ((n + BLOCK - 1) // BLOCK * BLOCK)
                        if Q[i] * Q[s] < SINGLE_STORE:
                            _store_block(address, n, i, s, ci, cj, thr, P, T, operator, pairs, first, kets, work, boys,
                                         values_single[o1:o1 + size])
                            o1 += size
                        else:
                            _store_block(address, n, i, s, ci, cj, thr, P, T, operator, pairs, first, kets, work, boys,
                                         values[o0:o0 + size])
                            o0 += size


@njit(**FAST)
def _contract_block(n, i, s, ci, cj, P, T, V, lanes, rows, dmat, G, pair_d, pair_h, with_j, with_k):
    sh_off, sh_nbf, pair_sh, pair_off = P[0], P[1], P[2], P[3]
    z0, w0, at = lanes[1], lanes[2], lanes[3]
    D, S = rows
    X, Y = pair_sh[i, 0], pair_sh[i, 1]
    nx, ny = sh_nbf[X], sh_nbf[Y]
    nz, nw = T[2][cj, 0], T[2][cj, 1]
    for k in range(n):
        z0[k] = sh_off[pair_sh[s + k, 0]]
        w0[k] = sh_off[pair_sh[s + k, 1]]
        at[k] = pair_off[s + k]
    if with_k:
        _contract_k(n, sh_off[X], nx, sh_off[Y], ny, z0, nz, w0, nw, V, dmat, G, D, S)
    if with_j:
        _contract_j(n, nx * ny, nz * nw, V, pair_d, pair_off[i], at, pair_h, D, S)


@njit(parallel=True, **FAST)
def _stored_pass(nthreads, counter, tasks, families, family_cls, Q, P, T, sizes, thr_store, offsets, values,
                 values_single, dmat, d_shell, d_max, thr, with_j, with_k):
    sh_off, sh_nbf, pair_sh, pair_off, ppn, rec0, data = P
    nfunc = T[2]
    nbf, npair = dmat.shape[0], pair_sh.shape[0]
    G = np.zeros((nthreads, nbf, nbf) if with_k else (nthreads, 1, 1))
    H = np.zeros((nthreads, pair_off[npair]) if with_j else (nthreads, 1))
    pair_d = _pair_density(dmat, pair_sh, pair_off, sh_off, sh_nbf)
    d_limit = 4.0 * d_max if with_j else d_max
    for th in prange(nthreads):
        rows = np.empty((sizes[5], LANES)), np.empty((sizes[5], LANES))
        rows_single = np.empty((sizes[5], LANES), dtype=np.float32), np.empty((sizes[5], LANES), dtype=np.float32)
        lanes = (np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64),
                 np.empty(LANES, dtype=np.int64))
        d_bra = np.empty(d_shell.shape[0])
        while True:
            t = fetch_increment(counter)
            if t >= tasks.shape[0]:
                break
            fi = tasks[t, 0]
            ci = family_cls[fi]
            for i in range(tasks[t, 1], tasks[t, 2]):
                X, Y = pair_sh[i, 0], pair_sh[i, 1]
                for A in range(d_bra.shape[0]):
                    d_bra[A] = max(d_shell[X, A], d_shell[Y, A])
                d_xy4 = 4.0 * d_shell[X, Y]
                o0, o1 = offsets[0, i], offsets[1, i]
                for fj in range(fi + 1):
                    cj = family_cls[fj]
                    j0 = i if fj == fi else families[fj]
                    j1 = _range_end(Q, j0, families[fj + 1], thr_store / Q[i])
                    nc = nfunc[ci, 0] * nfunc[ci, 1] * nfunc[cj, 0] * nfunc[cj, 1]
                    for s in range(j0, j1, LANES):
                        n = min(LANES, j1 - s)
                        width = (n + BLOCK - 1) // BLOCK * BLOCK
                        in_single = Q[i] * Q[s] < SINGLE_STORE
                        largest = 0.0
                        if Q[i] * Q[s] * d_limit >= thr:
                            for j in range(s, s + n):
                                Z, W = pair_sh[j, 0], pair_sh[j, 1]
                                d = max(d_bra[Z], d_bra[W]) if with_k else 0.0
                                if with_j:
                                    d = max(d, max(d_xy4, 4.0 * d_shell[Z, W]))
                                largest = max(largest, Q[j] * d)
                        if largest * Q[i] >= thr:
                            if in_single:
                                V1 = values_single[o1:o1 + nc * width].reshape((nc, width))
                                _contract_block(n, i, s, ci, cj, P, T, V1, lanes, rows_single, dmat, G[th], pair_d, H[th],
                                                with_j, with_k)
                            else:
                                V0 = values[o0:o0 + nc * width].reshape((nc, width))
                                _contract_block(n, i, s, ci, cj, P, T, V0, lanes, rows, dmat, G[th], pair_d, H[th], with_j,
                                                with_k)
                        if in_single:
                            o1 += nc * width
                        else:
                            o0 += nc * width
    return H, G


# ----------------------------------------------------------------------------
# Coulomb matrix from the density in Hermite Gaussians
# ----------------------------------------------------------------------------
@njit(parallel=True, **FAST)
def _hermite_density(owner, rec, cls, row, lane, block, data, pair_d, pair_off, twice, d_pair, T, blocks, d_block, nchunk):
    """The ket form of the density of every primitive pair, in the rows after the header of its block."""
    order, nfunc, comp0, comp_ptr, coef0, hermite, offset = T[1], T[2], T[4], T[5], T[6], T[7], T[12]
    n = owner.shape[0]
    for ch in prange(nchunk):
        for k in range(ch * n // nchunk, (ch + 1) * n // nchunk):
            c, j = cls[k], owner[k]
            r, l = row[k] + 4, lane[k]
            for u in range(offset[order[c] + 1]):
                blocks[r + u, l] = 0.0
            o = rec[k] + HEADER
            for ab in range(nfunc[c, 0] * nfunc[c, 1]):
                d = pair_d[pair_off[j] + ab] * twice[j]
                for q in range(comp_ptr[comp0[c] + ab], comp_ptr[comp0[c] + ab + 1]):
                    blocks[r + hermite[coef0[c] + q], l] += d * data[o + q]
    for b in range(d_block.shape[0]):
        d_block[b] = 0.0
    for k in range(n):
        d_block[block[k]] = max(d_block[block[k]], d_pair[owner[k]])


@njit(**FAST)
def _coulomb_block(n, diagonal, L, nt, nk, mt, mk, own_row, own_lane, r, blocks, potential, density, T, dist, F, R, boys,
                   operator):
    """Potential (``mt`` Hermite components) of the ``n`` primitive pairs of a block at the primitive pair (``own_row``,
    ``own_lane``), and its own (``mk`` components) at them. ``nt`` and ``nk`` are the components of the densities.
    ``diagonal``: the last lane is the pair itself."""
    sign, sums, offset, xyz, lower, direction = T[10], T[11], T[12], T[13], T[14], T[15]
    _boys(n, L, blocks[r:r + 4], dist, F, boys, blocks[own_row, own_lane], blocks[own_row + 1, own_lane],
          blocks[own_row + 2, own_lane], blocks[own_row + 3, own_lane], operator)
    if diagonal:
        for m in range(L + 1):
            F[m, n - 1] *= 0.5
    full = (n + BLOCK - 1) // BLOCK * BLOCK
    for m in range(L + 1):
        for k in range(n, full):
            F[m, k] = 0.0
    _hermite(n, L, F, dist, R, dist, 0, 0, R, offset, xyz, lower, direction)
    for t in range(mt):
        potential[own_row + 4 + t, own_lane] += sum_indexed(n, blocks, r + 4, R, sums[t], nk) * sign[t]
    for u in range(mk):
        add_scaled(n, potential, r + 4 + u, density, R, sums[u], nt)


@njit(parallel=True, **FAST)
def _coulomb_pass(address, nthreads, counter, tasks, first, first_block, first_row, class_order, extra, blocks, q_block,
                  d_block, q_pair, d_own, T, operator, sizes, boys, thr, d_max):
    """
    Hermite potential of every primitive pair, in the layout of ``blocks``. The pairs of a class are stored in blocks of
    :data:`LANES` in the order of their Schwarz factors, so that a block needs no gathering; it is skipped when the
    largest bound of its pairs is negligible. Every pair of primitive pairs is visited once.

    ``extra`` 0: the components needed for the Coulomb matrix. 1: those of one order more, for its derivatives with the
    density; the bounds then contain both densities.
    """
    sign, offset = T[10], T[12]
    parts = np.zeros((nthreads,) + blocks.shape)
    ncls = class_order.shape[0]
    for th in prange(nthreads):
        potential = parts[th]
        dist, F, R = np.zeros((3, LANES)), np.zeros((sizes[1], LANES)), np.zeros((sizes[2], LANES))
        density = np.empty(sizes[0] + offset[-1])
        while True:
            task = fetch_increment(counter)
            if task >= tasks.shape[0]:
                break
            ci = tasks[task, 0]
            nt, mt = offset[class_order[ci] + 1], offset[class_order[ci] + 1 + extra]
            for a in range(tasks[task, 1], tasks[task, 2]):
                block, own_lane = (a - first[ci]) // LANES, (a - first[ci]) % LANES
                own_row = first_row[ci] + block * (4 + mt)
                for t in range(nt):
                    density[t] = blocks[own_row + 4 + t, own_lane] * sign[t]
                for cj in range(ci + 1):
                    if first[cj + 1] == first[cj]:
                        continue
                    nk, mk = offset[class_order[cj] + 1], offset[class_order[cj] + 1 + extra]
                    L = class_order[ci] + class_order[cj] + extra
                    last = block if cj == ci else first_block[cj + 1] - first_block[cj] - 1
                    for b in range(last + 1):
                        q = q_pair[a] * q_block[first_block[cj] + b]
                        d_ket = d_block[first_block[cj] + b]
                        if q * (d_max if extra == 0 else d_own[a] * d_max) < thr:
                            break
                        if q * (max(d_own[a], d_ket) if extra == 0 else d_own[a] * d_ket) < thr:
                            continue
                        n = LANES
                        if b == last:
                            n = own_lane + 1 if cj == ci else (first[cj + 1] - first[cj] - 1) % LANES + 1
                        r = first_row[cj] + b * (4 + mk)
                        _call_block(address, (n, cj == ci and b == last, L, nt, nk, mt, mk, own_row, own_lane, r, blocks,
                                              potential, density, T, dist, F, R, boys, operator))
    total = parts[0]
    for r in prange(blocks.shape[0]):
        for th in range(1, nthreads):
            for k in range(LANES):
                total[r, k] += parts[th, r, k]
    return total


@njit(**FAST)
def _from_hermite(owner, rec, cls, row, lane, data, potential, pair_off, twice, T):
    """``sum_t E^ab_t V_t`` over the primitive pairs of every shell pair, in the order of the pairs (half of it for a
    pair of equal shells, to which :func:`_sum_coulomb` adds the transpose)."""
    nfunc, comp0, comp_ptr, coef0, hermite = T[2], T[4], T[5], T[6], T[7]
    out = np.zeros((1, pair_off[-1]))
    for k in range(owner.shape[0]):
        c, o, r, l = cls[k], rec[k] + HEADER, row[k] + 4, lane[k]
        for ab in range(nfunc[c, 0] * nfunc[c, 1]):
            s = 0.0
            for q in range(comp_ptr[comp0[c] + ab], comp_ptr[comp0[c] + ab + 1]):
                s += potential[r + hermite[coef0[c] + q], l] * data[o + q]
            out[0, pair_off[owner[k]] + ab] += 0.5 * twice[owner[k]] * s
    return out


class CoulombBlocks:
    """Primitive pairs of a :class:`BatchedPlan`, sorted by their class and Schwarz factor, in blocks of lanes.
    ``extra``: see :func:`_coulomb_pass`."""

    def __init__(self, plan, records, owner, cls, q, threshold, extra=0):
        classes = plan.classes
        self.extra = extra
        order = np.argsort(classes.order, kind='stable')
        rank = np.argsort(order, kind='stable')
        keep = np.flatnonzero(q * q.max() >= threshold)
        keep = keep[np.lexsort((-q[keep], rank[cls[keep]]))]
        self.kept = keep
        self.rec, self.owner, self.cls, self.q = records[keep], owner[keep], cls[keep], q[keep]
        r = rank[self.cls]
        count = np.bincount(r, minlength=order.size)
        nblock = (count + LANES - 1) // LANES
        height = 4 + classes.offset[classes.order[order] + 1 + extra]
        self.first = np.concatenate(([0], np.cumsum(count))).astype(np.int64)
        self.first_block = np.concatenate(([0], np.cumsum(nblock))).astype(np.int64)
        self.first_row = np.concatenate(([0], np.cumsum(nblock * height))).astype(np.int64)
        self.class_order = classes.order[order]
        k = np.arange(r.size) - self.first[r]
        self.block = self.first_block[r] + k // LANES
        self.row = self.first_row[r] + k // LANES * height[r]
        self.lane = k % LANES
        self.blocks = np.zeros((int(self.first_row[-1]), LANES))
        for c in range(4):
            self.blocks[self.row + c, self.lane] = plan.data[self.rec + c]
        for c in np.flatnonzero(count % LANES):
            self.blocks[self.first_row[c + 1] - height[c], count[c] % LANES:] = 1.0    # exponents of the empty lanes
        self.q_block = np.zeros(int(self.first_block[-1]))
        np.maximum.at(self.q_block, self.block, self.q)
        self.d_block = np.zeros_like(self.q_block)
        self.tasks = _tasks(self.first, 2 * TASK_PAIRS)


def _tasks(first, size):
    """Tasks ``(family, start, end)`` of at most ``size`` pairs, the last family first."""
    parts = []
    for f in range(first.size - 2, -1, -1):
        start = np.arange(first[f], first[f + 1], size, dtype=np.int64)
        parts.append(np.stack([np.full(start.size, f, dtype=np.int64), start, np.minimum(start + size, first[f + 1])], axis=1))
    return np.ascontiguousarray(np.concatenate(parts)) if parts else np.empty((0, 3), dtype=np.int64)


def _shell_maxima(dmat, sh_off, sh_nbf):
    from .jk_4c2e import _shell_dmax
    d = _shell_dmax(dmat, sh_off, sh_nbf)
    return d, float(d.max()) if d.size else 0.0


class BatchedPlan:
    """
    Shell pairs, Hermite expansions and stored integrals of one basis set (built by
    :func:`~pyfock.Integrals.jk_4c2e.build_plan` with ``scheme='md'``).

    ``coulomb`` and ``exchange`` are the operators of the two matrices, ``(c1, c2, omega)`` for
    ``c1 / r + c2 erf(omega r) / r``. When they are the same, J and K come from the same quartets.
    """

    def __init__(self, shells, pairs, bfs_lmn, comp_scale, threshold, coulomb, exchange):
        sh_l, sh_off, sh_nbf, sh_cen = shells
        pair_sh, pp0, ppn, _, pp_p, pp_x, pp_y, pp_z, pp_c, pp_a = pairs
        self.scheme = 'md'
        self.threshold = float(threshold)
        # as (c1, c2, omega^2); omega^2 = 0 stands for a multiple of 1/r
        self.coulomb_operator, self.operator = (
            (float(c1), float(c2), float(omega) ** 2) if c2 != 0.0 and omega != 0.0 else (float(c1), 0.0, 0.0)
            for c1, c2, omega in (coulomb, exchange))
        self.same_operator = self.coulomb_operator == self.operator
        self.sh_l, self.sh_off, self.sh_nbf, self.sh_cen = sh_l, sh_off, sh_nbf, sh_cen
        self.nao, self.nshells, self.lmax = int(sh_nbf.sum()), int(sh_l.size), int(sh_l.max())
        self.npairs_total = int(pair_sh.shape[0])
        self.pair_group = None
        self.values = self.values_single = None
        self.store_dense = None

        components = [None] * (self.lmax + 1)
        for s in range(sh_l.size):
            xyz = bfs_lmn[sh_off[s]:sh_off[s] + sh_nbf[s]]
            if components[sh_l[s]] is None:
                components[sh_l[s]] = xyz
            elif not np.array_equal(components[sh_l[s]], xyz):
                raise ValueError('The Cartesian components of shells with equal angular momentum must have the same order.')
        for l in range(self.lmax + 1):
            if components[l] is None:
                components[l] = np.array([(x, y, l - x - y) for x in range(l, -1, -1) for y in range(l - x, -1, -1)])
        self.classes = classes = ShellClasses(self.lmax, components)

        cls = sh_l[pair_sh[:, 0]] * (sh_l[pair_sh[:, 0]] + 1) // 2 + sh_l[pair_sh[:, 1]]
        owner = np.repeat(np.arange(cls.size), ppn)
        padding = int(classes.nrec.max()) + 2 * BLOCK
        nthreads = int(numba.get_num_threads())

        def records(pair_order, exponent_order):
            """Records of the primitive pairs ``exponent_order`` (grouped by the shell pairs ``pair_order``)"""
            own = owner[exponent_order]
            size = classes.nrec[cls[own]]
            start = np.concatenate(([0], np.cumsum(size))).astype(np.int64)
            n = ppn[pair_order]
            begin = np.concatenate(([0], np.cumsum(n))).astype(np.int64)[:-1]
            pp = (np.ascontiguousarray(a[exponent_order]) for a in (pp_p, pp_x, pp_y, pp_z, pp_c))
            total = int(start[-1]) + padding
            data = _pair_records(np.ascontiguousarray(pair_sh[pair_order]), np.ascontiguousarray(cls[pair_order]), begin, n,
                                 start[:-1], *pp, sh_cen, sh_off, sh_nbf, sh_l, bfs_lmn, comp_scale, classes.nrec,
                                 classes.comp0, classes.comp_ptr, classes.coef0, classes.triples, total, 8 * nthreads)
            data[start[-1]] = 1.0
            return data, start[:-1], begin, n

        def bounds(cls_, n, start, data, operator):
            chunks = max(1, min(cls_.size, 8 * nthreads))
            cls_, n, start = (np.ascontiguousarray(a) for a in (cls_, n, start))
            return _schwarz(function_address(_batch, _BATCH), cls_, n, start, data, operator, classes.tables, classes.sizes,
                            int(n.max()), int((n * _padded(classes.nrec[cls_] - HEADER)).max()), classes.boys, chunks)

        # Schwarz factors of the primitive pairs, which order them within their shell pair, then of the shell pairs
        natural = np.arange(cls.size)
        data, start, _, _ = records(natural, np.arange(owner.size))
        one = np.ones(owner.size, dtype=np.int64)
        q_j = bounds(cls[owner], one, start, data, self.coulomb_operator)
        q_k = q_j if self.same_operator else bounds(cls[owner], one, start, data, self.operator)
        by_bound = np.lexsort((-q_k, owner))
        data, start, begin, n = records(natural, by_bound)
        data[start + 4] = q_k[by_bound]
        Q = bounds(cls, ppn, start[begin], data, self.operator)

        # families: equal classes and similar contraction lengths, by increasing angular momentum, long contractions first
        rank = np.argsort(np.argsort(classes.order, kind='stable'), kind='stable')
        nlength = len(CONTRACTION_CLASSES) + 1
        key = rank[cls] * nlength + nlength - 1 - np.searchsorted(CONTRACTION_CLASSES, ppn)
        keep = np.flatnonzero(Q * Q.max() >= 1e-3 * self.threshold)
        if not self.same_operator:
            # a pair that matters for J alone has to stay as well
            largest = np.maximum.reduceat(q_j, pp0)
            keep = np.flatnonzero((Q * Q.max() >= 1e-3 * self.threshold)
                                  | (largest * q_j.max() * ppn >= 1e-3 * self.threshold))
        order = keep[np.lexsort((-Q[keep], key[keep]))]
        families, begin_f = np.unique(key[order], return_index=True)
        self.family_cls = np.argsort(classes.order, kind='stable')[families // nlength]
        self.families = np.append(begin_f, order.size).astype(np.int64)
        self.pair_cls = np.ascontiguousarray(cls[order])
        self.pair_sh = np.ascontiguousarray(pair_sh[order])
        self.Q = np.ascontiguousarray(Q[order])
        self.ppn = np.ascontiguousarray(ppn[order])
        self.rec0 = np.ascontiguousarray(start[begin][order])
        self.data = data
        self.npairs = int(order.size)
        self.maxprim = int(ppn.max())
        self.coefficient_rows = int((self.ppn * _padded(classes.nrec[self.pair_cls] - HEADER)).max())
        self.pair_off = np.concatenate(([0], np.cumsum(sh_nbf[self.pair_sh].prod(axis=1)))).astype(np.int64)
        self.tasks = _tasks(self.families, TASK_PAIRS)
        # of every primitive pair: record, shell pair, Schwarz factor of the Coulomb operator, exponent on the first shell and
        # coefficient; first_prim is the first one of every shell pair
        self._primitives = (start, owner[by_bound], q_j[by_bound], np.ascontiguousarray(pp_a[by_bound]),
                            np.ascontiguousarray(pp_c[by_bound]))
        self.first_prim = np.ascontiguousarray(begin[order])
        self.bfs_lmn, self.comp_scale = bfs_lmn, comp_scale
        self._new_index = np.full(cls.size, -1, dtype=np.int64)
        self._new_index[order] = np.arange(order.size)
        self._coulomb = None

    # ------------------------------------------------------------------
    @property
    def _pairs(self):
        return (self.sh_off, self.sh_nbf, self.pair_sh, self.pair_off, self.ppn, self.rec0, self.data)

    @property
    def store_gb(self):
        return 0.0 if self.values is None else (self.values.nbytes + self.values_single.nbytes) / 1e9

    def coulomb_blocks(self, extra=0):
        """The primitive pairs in the layout of the Coulomb pass (built at the first use)."""
        if self._coulomb is None or self._coulomb.extra != extra:
            start, owner, q = self._primitives[:3]
            pair = self._new_index[owner]
            kept = np.flatnonzero(pair >= 0)
            self._coulomb = CoulombBlocks(self, start[kept], pair[kept], self.pair_cls[pair[kept]], q[kept],
                                          1e-3 * self.threshold, extra)
            self._coulomb.primitive = kept[self._coulomb.kept]
        return self._coulomb

    def restrict(self, groups):
        """Keep the shell pairs within the groups of shells and remember their labels."""
        keep = np.flatnonzero(groups[self.pair_sh[:, 0]] == groups[self.pair_sh[:, 1]])
        family = np.searchsorted(self.families, keep, side='right') - 1
        used, begin = np.unique(family, return_index=True)
        self.family_cls = self.family_cls[used]
        self.families = np.append(begin, keep.size).astype(np.int64)
        for name in ('pair_cls', 'pair_sh', 'Q', 'ppn', 'rec0', 'first_prim'):
            setattr(self, name, np.ascontiguousarray(getattr(self, name)[keep]))
        old = np.full(self.npairs, -1, dtype=np.int64)
        old[keep] = np.arange(keep.size)
        self._new_index = np.where(self._new_index >= 0, old[self._new_index], -1)
        self.npairs = int(keep.size)
        self.pair_off = np.concatenate(([0], np.cumsum(self.sh_nbf[self.pair_sh].prod(axis=1)))).astype(np.int64)
        self.tasks = _tasks(self.families, TASK_PAIRS)
        self.pair_group = np.ascontiguousarray(groups[self.pair_sh[:, 0]])
        self.values = self.values_single = self._coulomb = None
        self.store_dense = None

    # ------------------------------------------------------------------
    def hermite_potential(self, dmat, threshold, extra=0):
        """``(blocks, V)``: the primitive pairs with the density in Hermite Gaussians, and its potential."""
        B, classes = self.coulomb_blocks(extra), self.classes
        pair_d = _pair_density(dmat, self.pair_sh, self.pair_off, self.sh_off, self.sh_nbf)
        d_pair = (4.0 if extra == 0 else 2.0) * np.maximum.reduceat(np.abs(pair_d), self.pair_off[:-1])
        nthreads = int(numba.get_num_threads())
        _hermite_density(B.owner, B.rec, B.cls, B.row, B.lane, B.block, self.data, pair_d, self.pair_off, self.pair_weight,
                         d_pair, classes.tables, B.blocks, B.d_block, 8 * nthreads)
        return B, _coulomb_pass(function_address(_coulomb_block, _COULOMB_BLOCK), nthreads, np.zeros(1, dtype=np.int64),
                                B.tasks, B.first, B.first_block, B.first_row, B.class_order, extra, B.blocks, B.q_block,
                                B.d_block, B.q, d_pair[B.owner], classes.tables, self.coulomb_operator, classes.sizes,
                                classes.boys, PRIMITIVE_FACTOR_J * threshold, float(d_pair.max()))

    def coulomb(self, dmat, threshold):
        """``J`` from the density in Hermite Gaussians."""
        B, potential = self.hermite_potential(dmat, threshold)
        H = _from_hermite(B.owner, B.rec, B.cls, B.row, B.lane, self.data, potential, self.pair_off, self.pair_weight,
                          self.classes.tables)
        return _sum_coulomb(H, 1.0, self.nao, self.pair_sh, self.pair_off, self.sh_off, self.sh_nbf)

    @property
    def pair_weight(self):
        """2 for the pairs of different shells, which stand for both orders, and 1 for the others."""
        return np.where(self.pair_sh[:, 0] == self.pair_sh[:, 1], 1.0, 2.0)

    def _finish(self, H, G, with_j, with_k):
        J = _sum_coulomb(H, 2.0, self.nao, self.pair_sh, self.pair_off, self.sh_off, self.sh_nbf) if with_j else None
        return J, _sum_exchange(G) if with_k else None

    def direct(self, dmat, with_j, with_k, threshold, quartets=0):
        """``(J, K)`` from integrals evaluated on the fly (None for a matrix that is not requested)."""
        if with_j and quartets == 0 and not (with_k and self.same_operator):
            J = self.coulomb(dmat, threshold)
            return J, self.direct(dmat, False, True, threshold)[1] if with_k else None
        if with_j and not self.same_operator:
            raise ValueError('Quartets selected by group need the same operator for J and K.')
        d_shell, d_max = _shell_maxima(dmat, self.sh_off, self.sh_nbf)
        if d_max == 0.0:
            zero = np.zeros((self.nao, self.nao))
            return zero if with_j else None, zero.copy() if with_k else None
        classes = self.classes
        group = self.pair_group if self.pair_group is not None else np.zeros(1, dtype=np.int64)
        H, G = _direct_pass(function_address(_batch, _BATCH), int(numba.get_num_threads()), np.zeros(1, dtype=np.int64),
                            self.tasks, self.families, self.family_cls, self.Q, self._pairs, classes.tables, self.operator,
                            classes.sizes, self.maxprim, self.coefficient_rows, classes.boys, dmat, d_shell, d_max, threshold,
                            with_j, with_k, group, quartets)
        return self._finish(H, G, with_j, with_k)

    # ------------------------------------------------------------------
    def _store_offsets(self, threshold):
        sizes = _store_sizes(self.tasks, self.families, self.family_cls, self.Q, self.classes.nfunc, threshold, self.npairs)
        return np.ascontiguousarray(np.cumsum(sizes, axis=1))

    def store_size_gb(self, threshold):
        ends = self._store_offsets(threshold)[:, -1]
        return (8 * float(ends[0]) + 4 * float(ends[1])) / 1e9

    def store(self, threshold):
        """Evaluate and keep the integrals with ``Q_ab Q_cd >= threshold``."""
        self.values = self.values_single = None
        self.offsets = self._store_offsets(threshold)
        values = np.empty(int(self.offsets[0, -1]))
        values_single = np.empty(int(self.offsets[1, -1]), dtype=np.float32)
        classes = self.classes
        _store_pass(function_address(_batch, _BATCH), int(numba.get_num_threads()), np.zeros(1, dtype=np.int64), self.tasks,
                    self.families, self.family_cls, self.Q, self._pairs, classes.tables, self.operator, classes.sizes,
                    self.maxprim, self.coefficient_rows, classes.boys, threshold, self.offsets, values, values_single)
        self.values, self.values_single, self.threshold_store = values, values_single, float(threshold)

    def stored(self, dmat, with_j, with_k, threshold):
        """Like :meth:`direct`, from the stored integrals. A J that does not belong to the operator of the store is
        evaluated by :meth:`coulomb`."""
        if with_j and not self.same_operator:
            J = self.coulomb(dmat, threshold)
            return J, self.stored(dmat, False, True, threshold)[1] if with_k else None
        d_shell, d_max = _shell_maxima(dmat, self.sh_off, self.sh_nbf)
        classes = self.classes
        H, G = _stored_pass(int(numba.get_num_threads()), np.zeros(1, dtype=np.int64), self.tasks, self.families,
                            self.family_cls, self.Q, self._pairs, classes.tables, classes.sizes, self.threshold_store,
                            self.offsets, self.values, self.values_single, dmat, d_shell, d_max, threshold, with_j, with_k)
        return self._finish(H, G, with_j, with_k)
