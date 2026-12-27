"""
Nuclear gradient of the two-electron energy without density fitting for the batched McMurchie-Davidson scheme
(:mod:`~pyfock.Integrals.jk_4c2e_batched`), the default of :func:`~pyfock.Integrals.jk_4c2e_grad.grad_4c2e`.

The energy is ``E_J + E_K = 1/2 sum D_ab D_cd (ab|cd) - 1/4 sum D_ac D_bd (ab|cd)_x``, where the exchange integrals
belong to the operator ``c1 / r + c2 erf(omega r) / r`` of the plan. The exchange of a range-separated hybrid
functional therefore needs one pass.

A product of two primitives depends on their centres A and B through the centre ``P`` of its Hermite Gaussians and
through its expansion coefficients. The derivatives with respect to ``P`` raise the order of the Hermite Gaussians,

    (dA + dB) sum_t E^ab_t Lambda_t = sum_t E^ab_t Lambda_{t+1} ,

and the derivative with respect to A alone is an expansion with coefficients of its own, those of ``dA`` of the first
function. Both contain Hermite integrals of one order more than the energy, and no derivative integral is formed:

* **Coulomb**: with the potential ``V_t`` of the whole density in Hermite Gaussians (one pass over the primitive pairs)
  the force on a pair is ``sum_ab D_ab sum_t dE^ab_t V_t``.
* **Exchange**: every batch of shell quartets has a weight ``Gamma_ab,cd = -s (D_ac D_bd + D_ad D_bc)``, ``s`` the
  degeneracy factor. For the bra it is contracted with ``(t|cd)``, which gives ``G_ab,t = sum_cd Gamma_ab,cd (t|cd)``; the
  forces are sums of a few of its elements times coefficients of the bra. For the ket the contraction with the bra
  comes first. Of the two possible orders (weights or integrals transformed to Hermite Gaussians) the cheaper one is
  taken for every class. The force on the fourth centre follows from translational invariance.

Quartets are screened with ``Q_ab Q_cd (|D_ac| |D_bd| + |D_ad| |D_bc|)`` (largest elements of the shell blocks). Those on a
single atom have no net force and are skipped.
"""
import numba
import numpy as np
from numba import njit, prange, types

from .jk_4c2e_batched import (_BATCH, FAST, HEADER, LANES, PRIMITIVE_FACTOR, _boys, _degeneracy, _expansion, _hermite,
                              _pair_density, _range_end, _padded, _shell_maxima, _take, _work_arrays)
from .parallel_helpers import fetch_increment, function_address, indirect_call
from .simd_lanes import BLOCK, bra_tiles, exchange_products, gather_records, ket_tiles, row_tiles, weighted_rows

__all__ = ['grad_batched']

# Rows of the array that keeps the contracted Hermite integrals of several primitive pairs of the ket.
KET_ROWS = 4096


class DerivativeClasses:
    """Expansion of the derivative of the first function of every class of shell pairs, for the classes of
    :class:`~pyfock.Integrals.jk_4c2e_batched.ShellClasses`."""

    def __init__(self, classes):
        xyz, hermite, triples = classes.xyz, classes.hermite, classes.triples
        index = {tuple(int(k) for k in t): g for g, t in enumerate(xyz)}
        unit = np.eye(3, dtype=np.int64)
        needed, needed_ptr, component0, shift = [], [0], [0], np.zeros((hermite.size, 3), dtype=np.int64)
        position, derivative, dtriples, derivative_ptr, record0, length = [], [], [], [0], [0], []
        by_order, by_coefficient, by_component, order0 = [], [], [], [0]
        for c in range(len(classes.shells)):
            pointers = classes.comp_ptr[classes.comp0[c]:classes.comp0[c + 1]]
            start = classes.coef0[c]
            entries = [[] for _ in range(classes.offset[classes.order[c] + 1])]
            for ab in range(pointers.size - 1):
                rows = range(start + pointers[ab], start + pointers[ab + 1])
                m = triples[start + pointers[ab]:start + pointers[ab + 1]].max(axis=0)
                boxes = [sorted(index[t, u, v] for t in range(b[0] + 1) for u in range(b[1] + 1) for v in range(b[2] + 1))
                         for b in m + unit]
                union = sorted(set().union(*boxes))
                place = {g: k for k, g in enumerate(union)}
                needed += union
                needed_ptr.append(len(needed))
                for q in rows:
                    entries[hermite[q]].append((q - start, ab))
                    for d in range(3):
                        shift[q, d] = place[index[tuple(int(k) for k in triples[q] + unit[d])]]
                for d in range(3):
                    position += [place[g] for g in boxes[d]]
                    derivative += boxes[d]
                    derivative_ptr.append(len(derivative))
            component0.append(len(needed_ptr) - 1)
            length.append(len(derivative) - record0[-1])
            record0.append(len(derivative))
            for e in entries:
                by_order.append(len(by_coefficient))
                by_coefficient += [k for k, _ in e]
                by_component += [ab for _, ab in e]
            by_order.append(len(by_coefficient))
            order0.append(len(by_order))
        self.length = np.array(length, dtype=np.int64)
        self.xyz = np.ascontiguousarray(xyz[np.array(derivative)])
        self.tables = tuple(np.ascontiguousarray(np.array(a, dtype=np.int64)) for a in (
            component0,         # class -> its first component
            needed_ptr,         # component -> its Hermite indices up to one order more ...
            needed,             # ... and these indices
            shift.ravel(),      # coefficient, direction -> place of t + 1 among them
            record0,            # class -> the coefficients of its derivatives
            derivative_ptr,     # component, direction -> its coefficients
            position,           # coefficient of a derivative -> place of its Hermite index among those of the component
            derivative,         # and the Hermite index
            order0,             # class -> pointers of the list of coefficients sorted by Hermite index
            by_order,           # Hermite index -> its entries
            by_coefficient,     # entry -> coefficient
            by_component))      # entry -> component


@njit(parallel=True, **FAST)
def _derivative_records(pair_sh, pair_cls, first_prim, ppn, rec0, nrec, drec0, length, data, pp_a, pp_c, sh_cen, sh_off, sh_nbf,
                        sh_l, bfs_lmn, comp_scale, component0, record0, derivative_ptr, dxyz, total, nchunk):
    """Expansion coefficients of the derivatives of the first functions of all primitive pairs, in the form of
    :func:`~pyfock.Integrals.jk_4c2e_batched._pair_records` (three directions per component pair)."""
    out = np.zeros(total)
    npair = pair_sh.shape[0]
    f = np.sqrt(2.0 * np.pi ** 2.5)
    for ch in prange(nchunk):
        E = np.zeros((3, 7, 7, 14))
        for i in range(ch * npair // nchunk, (ch + 1) * npair // nchunk):
            X, Y = pair_sh[i, 0], pair_sh[i, 1]
            c = pair_cls[i]
            for k in range(ppn[i]):
                o = rec0[i] + k * nrec[c]
                p = data[o]
                for d in range(3):
                    _expansion(sh_l[X] + 1, sh_l[Y], p, data[o + 1 + d] - sh_cen[X, d], data[o + 1 + d] - sh_cen[Y, d], E[d])
                a2 = 2.0 * pp_a[first_prim[i] + k]
                o = drec0[i] + k * length[c] - record0[c]
                n = 3 * component0[c]
                for x in range(sh_off[X], sh_off[X] + sh_nbf[X]):
                    for y in range(sh_off[Y], sh_off[Y] + sh_nbf[Y]):
                        s = f * pp_c[first_prim[i] + k] / p * comp_scale[x] * comp_scale[y]
                        for d in range(3):
                            for r in range(derivative_ptr[n], derivative_ptr[n + 1]):
                                e = s
                                for l in range(3):
                                    t, m = dxyz[r, l], bfs_lmn[x, l]
                                    if l == d:
                                        v = a2 * E[l, m + 1, bfs_lmn[y, l], t]
                                        if m > 0:
                                            v -= m * E[l, m - 1, bfs_lmn[y, l], t]
                                        e *= v
                                    else:
                                        e *= E[l, m, bfs_lmn[y, l], t]
                                out[o + r] = -e if (dxyz[r, 0] + dxyz[r, 1] + dxyz[r, 2]) & 1 else e
                            n += 1
    return out


@njit(**FAST)
def _coulomb_forces(owner, primitive, cls, row, lane, blocks, potential, first_prim, drec0, length, ddata, pair_d, pair_off,
                    twice, pair_sh, sh_atom, natoms, T, DT):
    """Forces from the potential (one order more than the density) of every primitive pair."""
    order, nfunc, sums, offset = T[1], T[2], T[11], T[12]
    component0, record0, derivative_ptr, derivative = DT[0], DT[4], DT[5], DT[7]
    grad = np.zeros((natoms, 3))
    for k in range(owner.shape[0]):
        j, c, r, l = owner[k], cls[k], row[k] + 4, lane[k]
        A, B = sh_atom[pair_sh[j, 0]], sh_atom[pair_sh[j, 1]]
        for d in range(3):
            # order 1 is (x, y, z) in the rows 1, 2, 3; both factors carry the sign (-1)^t of the ket form
            total = 0.0
            for t in range(offset[order[c] + 1]):
                total -= blocks[r + t, l] * potential[r + sums[1 + d, t], l]
            first = 0.0
            if A != B:
                o = drec0[j] + (primitive[k] - first_prim[j]) * length[c] - record0[c]
                for ab in range(nfunc[c, 0] * nfunc[c, 1]):
                    n = 3 * (component0[c] + ab) + d
                    s = 0.0
                    for q in range(derivative_ptr[n], derivative_ptr[n + 1]):
                        s += ddata[o + q] * potential[r + derivative[q], l]
                    first += s * pair_d[pair_off[j] + ab]
                first *= twice[j]
            grad[A, d] += first
            grad[B, d] += total - first
    return grad


@njit(**FAST)
def _force_batch(n, i, kets, thr_prim, two_bra, two_ket, ci, cj, ppn, rec0, drec0, length, data, ddata, operator, T, DT, pairs,
                 first, work, extra, boys, force):
    """
    Forces of a batch of quartets with the weights in ``V = work[5]``: ``force[0:3]`` on the bra pair and ``force[3:6]`` on
    the first shell of the ket, per lane, and ``force[6:9, 0]`` on the first shell of the bra, summed over the lanes.
    ``two_bra``, ``two_ket``: the two shells of the pair are on different atoms.
    """
    (_, order, nfunc, nrec, comp0, comp_ptr, coef0, hermite, sums0, ket_sums, sign, sums, offset, xyz, lower, direction) = T
    (component0, needed_ptr, needed, shift, record0, derivative_ptr, position, derivative, order0, by_order, by_coefficient,
     by_component) = DT
    coef, dist, F, R, H, V, _, G, e = work
    dcoef, W, spread, half, es, seen = extra
    all_sums, ncol = sums.ravel(), sums.shape[1]
    nr, nd = nrec[cj], length[cj]
    height, dheight = _padded(nr - HEADER), _padded(nd)
    padding = data.shape[0] - nrec.max() - 2 * BLOCK
    dpadding = ddata.shape[0] - length.max() - BLOCK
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
        gather_records(n, coef[b * height:(b + 1) * height], data, first, nr - HEADER)
        if two_ket:
            for k in range(full):
                first[k] = drec0[kets[k]] + b * nd if k < n and b < ppn[kets[k]] else dpadding
            gather_records(n, dcoef[b * dheight:(b + 1) * dheight], ddata, first, nd)
    li, lj = order[ci], order[cj]
    L = li + lj + 1
    nt, nt1, nu1 = offset[li + 1], offset[li + 2], offset[lj + 2]
    nab, ncd = nfunc[ci, 0] * nfunc[ci, 1], nfunc[cj, 0] * nfunc[cj, 1]
    bra_ptr, ket_ptr = comp_ptr[comp0[ci]:comp0[ci + 1]], comp_ptr[comp0[cj]:comp0[cj + 1]]
    bra_t = hermite[coef0[ci]:coef0[ci + 1]]
    ni, nj = bra_t.shape[0], nr - HEADER
    # ket forces: the weights are transformed to Hermite Gaussians of the bra (True), or the integrals to its functions
    transform_weights = ncd * nt < ni
    nrow = (ncd if transform_weights else nab) * nu1
    chunk = max(1, W.shape[0] // nrow)
    f0 = f1 = f2 = 0.0
    for r in range(6):
        for k in range(full):
            force[r, k] = 0.0
    for b0 in range(0, nb, chunk):
        b1 = min(nb, b0 + chunk)
        for b in range(b0, b1):
            seen[b - b0] = 0
        for a in range(ppn[i]):
            o = rec0[i] + a * nrec[ci]
            qa = data[o + 4]
            q = 0.0
            for k in range(n):
                q = max(q, pairs[b0, 4, k])
            if qa * q < thr_prim:
                break
            for t in range(ni):
                e[t] = data[o + HEADER + t] * sign[bra_t[t]]
            if two_ket and transform_weights:
                for t in range(nt):
                    q0, q1 = by_order[order0[ci] + t], by_order[order0[ci] + t + 1]
                    for m in range(q0, q1):
                        es[m - q0] = e[by_coefficient[m]]
                    bra_tiles(n, ncd, half, t * ncd, 0, es, V, by_component[q0:q1], 0, q1 - q0)
            for t in range(ni):
                for k in range(full):
                    spread[t, k] = e[t]
            summed = 0
            for b in range(b0, b1):
                q = 0.0
                for k in range(n):
                    q = max(q, pairs[b, 4, k])
                if qa * q < thr_prim:
                    break
                _boys(n, L, pairs[b], dist, F, boys, data[o], data[o + 1], data[o + 2], data[o + 3], operator)
                _hermite(n, L, F, dist, R, dist, 0, 0, R, offset, xyz, lower, direction)
                for c in range(ncd):
                    ket_tiles(n, nt1, H, c, ncd, summed, coef, b * height + ket_ptr[c], 1, R, ket_sums, sums0[cj] + ket_ptr[c],
                              nj, ket_ptr[c + 1] - ket_ptr[c])
                if two_ket:
                    w0 = (b - b0) * nrow
                    if transform_weights:
                        for c in range(ncd):
                            ket_tiles(n, nu1, W, w0 + c * nu1, 1, seen[b - b0], half, c, ncd, R, all_sums, 0, ncol, nt)
                    else:
                        for c in range(nab):
                            ket_tiles(n, nu1, W, w0 + c * nu1, 1, seen[b - b0], spread, bra_ptr[c], 1, R, ket_sums,
                                      sums0[ci] + bra_ptr[c], ni, bra_ptr[c + 1] - bra_ptr[c])
                    seen[b - b0] = 1
                summed = 1
            if summed == 0:
                break
            do = drec0[i] + a * length[ci] - record0[ci]
            for c in range(nab):
                u0 = needed_ptr[component0[ci] + c]
                nu = needed_ptr[component0[ci] + c + 1] - u0
                row_tiles(n, nu, G, 0, H, needed, u0, ncd, 1, V, c * ncd, 1, ncd)
                for d in range(3):
                    weighted_rows(n, force, d, spread, bra_ptr[c], G, 0, shift, 3 * (coef0[ci] + bra_ptr[c]) + d, 3,
                                  bra_ptr[c + 1] - bra_ptr[c])
                if two_bra:
                    for t in range(nu):
                        s = 0.0
                        for k in range(n):
                            s += G[t, k]
                        es[t] = s
                    m = 3 * (component0[ci] + c)
                    for r in range(derivative_ptr[m], derivative_ptr[m + 1]):
                        f0 += ddata[do + r] * sign[derivative[r]] * es[position[r]]
                    for r in range(derivative_ptr[m + 1], derivative_ptr[m + 2]):
                        f1 += ddata[do + r] * sign[derivative[r]] * es[position[r]]
                    for r in range(derivative_ptr[m + 2], derivative_ptr[m + 3]):
                        f2 += ddata[do + r] * sign[derivative[r]] * es[position[r]]
        if two_ket:
            for b in range(b0, b1):
                if seen[b - b0] == 0:
                    continue
                w0 = (b - b0) * nrow
                for c in range(ncd):
                    m = 3 * (component0[cj] + c)
                    if transform_weights:
                        for d in range(3):
                            r = derivative_ptr[m + d]
                            weighted_rows(n, force, 3 + d, dcoef, b * dheight + r - record0[cj], W, w0 + c * nu1, derivative, r,
                                          1, derivative_ptr[m + d + 1] - r)
                    else:
                        u0 = needed_ptr[component0[cj] + c]
                        row_tiles(n, needed_ptr[component0[cj] + c + 1] - u0, G, 0, W[w0:w0 + nrow], needed, u0, 1, nu1, V, c,
                                  ncd, nab)
                        for d in range(3):
                            r = derivative_ptr[m + d]
                            weighted_rows(n, force, 3 + d, dcoef, b * dheight + r - record0[cj], G, 0, position, r, 1,
                                          derivative_ptr[m + d + 1] - r)
    force[6, 0], force[7, 0], force[8, 0] = f0, f1, f2


def _force_signature():
    n, i, kets, thr, ci, cj, ppn, rec0, data, operator, tables, pairs, first, work, boys = _BATCH
    integers, rows, flag = types.int64[::1], types.float64[:, ::1], types.boolean
    extra = types.Tuple((rows, rows, rows, rows, types.float64[::1], integers))
    return (n, i, kets, thr, flag, flag, ci, cj, ppn, rec0, integers, integers, data, data, operator, tables,
            types.UniTuple(integers, 12), pairs, first, work, extra, boys, rows)


# called through its address, see jk_4c2e_batched
_FORCE = _force_signature()
_call_force = indirect_call([_FORCE])


@njit(**FAST)
def _force_list(address, kets, bounds, nket, i, ci, cj, thr, lanes, P, drec0, length, ddata, operator, T, DT, pairs, work,
                extra, boys, dmat, sh_atom, force, grad):
    """Adds the forces of the quartets of bra pair ``i`` with a list of ket pairs to ``grad``."""
    sh_off, sh_nbf, pair_sh, _, ppn, rec0, data = P
    first, z0, w0, _ = lanes
    V, D = work[5], work[6]
    X, Y = pair_sh[i, 0], pair_sh[i, 1]
    A, B = sh_atom[X], sh_atom[Y]
    x0, y0, nx, ny = sh_off[X], sh_off[Y], sh_nbf[X], sh_nbf[Y]
    nz, nw = T[2][cj, 0], T[2][cj, 1]
    d_xw = nx * nz
    d_yz = d_xw + nx * nw
    d_yw = d_yz + ny * nz
    factor = d_yw + ny * nw
    for s in range(0, nket, LANES):
        n = min(LANES, nket - s)
        d = 0.0
        two_ket = False
        for k in range(n):
            j = kets[s + k]
            Z, W = pair_sh[j, 0], pair_sh[j, 1]
            z0[k], w0[k] = sh_off[Z], sh_off[W]
            two_ket = two_ket or sh_atom[Z] != sh_atom[W]
            d = max(d, bounds[s + k])
            D[factor, k] = -_degeneracy(i, j, pair_sh)
        for x in range(nx):
            _take(n, D, x * nz, dmat[x0 + x], z0, nz)
            _take(n, D, d_xw + x * nw, dmat[x0 + x], w0, nw)
        for y in range(ny):
            _take(n, D, d_yz + y * nz, dmat[y0 + y], z0, nz)
            _take(n, D, d_yw + y * nw, dmat[y0 + y], w0, nw)
        for x in range(nx):
            for y in range(ny):
                exchange_products(n, nz, nw, V, (x * ny + y) * nz * nw, D, x * nz, d_xw + x * nw, d_yz + y * nz, d_yw + y * nw,
                                  D, factor)
        _call_force(address, (n, i, kets[s:s + n], PRIMITIVE_FACTOR * thr / d, A != B, two_ket, ci, cj, ppn, rec0, drec0,
                              length, data, ddata, operator, T, DT, pairs, first, work, extra, boys, force))
        for c in range(3):
            total = 0.0
            for k in range(n):
                total += force[c, k]
                Z, W = sh_atom[pair_sh[kets[s + k], 0]], sh_atom[pair_sh[kets[s + k], 1]]
                fz = force[3 + c, k] if Z != W else 0.0
                grad[Z, c] += fz
                grad[W, c] -= fz + force[c, k]
            fa = force[6 + c, 0]
            grad[A, c] += fa
            grad[B, c] += total - fa


@njit(parallel=True, **FAST)
def _exchange_forces(address, nthreads, counter, tasks, families, family_cls, Q, P, drec0, length, ddata, operator, T, DT,
                     sizes, maxprim, coefficient_rows, boys, dmat, d_shell, d_max, thr, sh_atom, natoms):
    pair_sh = P[2]
    npair = pair_sh.shape[0]
    grads = np.zeros((nthreads, natoms, 3))
    sz, sw = pair_sh[:, 0].copy(), pair_sh[:, 1].copy()
    lmax_order = T[1].max()
    derivative_rows = 0
    for f in range(family_cls.shape[0]):
        for j in range(families[f], families[f + 1]):
            derivative_rows = max(derivative_rows, P[4][j] * _padded(length[family_cls[f]]))
    nrow = max(KET_ROWS, T[2].max() ** 2 * T[12][lmax_order + 2])
    for th in prange(nthreads):
        work = _work_arrays(sizes, coefficient_rows)
        extra = (np.zeros((derivative_rows, LANES)), np.zeros((nrow, LANES)), np.zeros((sizes[0], LANES)),
                 np.zeros((T[12][lmax_order + 1] * T[2].max() ** 2, LANES)), np.zeros(sizes[0]),
                 np.zeros(maxprim, dtype=np.int64))
        pairs = np.zeros((maxprim, HEADER, LANES))
        lanes = (np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64), np.empty(LANES, dtype=np.int64),
                 np.empty(LANES, dtype=np.int64))
        force = np.zeros((9, LANES))
        kets = np.empty(npair + 1, dtype=np.int64)
        bounds = np.empty(npair + 1)
        grad = grads[th]
        while True:
            t = fetch_increment(counter)
            if t >= tasks.shape[0]:
                break
            fi = tasks[t, 0]
            for i in range(tasks[t, 1], tasks[t, 2]):
                X, Y = pair_sh[i, 0], pair_sh[i, 1]
                dx, dy = d_shell[X], d_shell[Y]
                atom = sh_atom[X] if sh_atom[X] == sh_atom[Y] else -1
                for fj in range(fi + 1):
                    j0 = i if fj == fi else families[fj]
                    j1 = _range_end(Q, j0, families[fj + 1], thr / (Q[i] * 2.0 * d_max * d_max))
                    n = 0
                    for j in range(j0, j1):
                        Z, W = sz[j], sw[j]
                        d = dx[Z] * dy[W] + dx[W] * dy[Z]
                        kets[n] = j
                        bounds[n] = d
                        n += (Q[i] * Q[j] * d >= thr) & ((sh_atom[Z] != atom) | (sh_atom[W] != atom))
                    if n > 0:
                        _force_list(address, kets, bounds, n, i, family_cls[fi], family_cls[fj], thr, lanes, P, drec0,
                                    length, ddata, operator, T, DT, pairs, work, extra, boys, dmat, sh_atom, force, grad)
    total = np.zeros((natoms, 3))
    for th in range(nthreads):
        total += grads[th]
    return total


def grad_batched(plan, dmat, exx_coef, threshold, coulomb_coef, device=None):
    """``coulomb_coef dE_J/dR + exx_coef dE_K/dR`` for a symmetric Cartesian density matrix and a
    :class:`~pyfock.Integrals.jk_4c2e_batched.BatchedPlan`. With its ``device`` plan
    (:class:`~pyfock.Integrals.jk_4c2e_cupy.DevicePlan`) the integrals are evaluated on the GPU."""
    classes = plan.classes
    derivatives = DerivativeClasses(classes)
    sh_atom = np.ascontiguousarray(plan.bfs_atoms[plan.sh_off])
    natoms = int(plan.bfs_atoms.max()) + 1
    nthreads = int(numba.get_num_threads())
    length = derivatives.length
    size = plan.ppn * length[plan.pair_cls]
    end = np.concatenate(([0], np.cumsum(size))).astype(np.int64)
    drec0 = np.ascontiguousarray(end[:-1])
    DT = derivatives.tables
    ddata = _derivative_records(plan.pair_sh, plan.pair_cls, plan.first_prim, plan.ppn, plan.rec0, classes.nrec, drec0, length,
                                plan.data, plan._primitives[3], plan._primitives[4], plan.sh_cen, plan.sh_off, plan.sh_nbf,
                                plan.sh_l, plan.bfs_lmn, plan.comp_scale, DT[0], DT[4], DT[5], derivatives.xyz,
                                int(end[-1]) + int(length.max()) + BLOCK, 8 * nthreads)
    grad = np.zeros((natoms, 3))
    if coulomb_coef != 0.0:
        B, potential = (plan if device is None else device).hermite_potential(dmat, threshold, extra=1)
        pair_d = _pair_density(dmat, plan.pair_sh, plan.pair_off, plan.sh_off, plan.sh_nbf)
        grad += coulomb_coef * _coulomb_forces(B.owner, B.primitive, B.cls, B.row, B.lane, B.blocks, potential, plan.first_prim,
                                               drec0, length, ddata, pair_d, plan.pair_off, plan.pair_weight, plan.pair_sh,
                                               sh_atom, natoms, classes.tables, DT)
    if exx_coef != 0.0:
        d_shell, d_max = _shell_maxima(dmat, plan.sh_off, plan.sh_nbf)
        thr = threshold / abs(exx_coef)
        if device is not None:
            grad += exx_coef * device.exchange_gradient(dmat, thr)
        elif d_max > 0.0:
            grad += exx_coef * _exchange_forces(
                function_address(_force_batch, _FORCE), nthreads, np.zeros(1, dtype=np.int64), plan.tasks, plan.families,
                plan.family_cls, plan.Q, plan._pairs, drec0, length, ddata, plan.operator, classes.tables, DT, classes.sizes,
                plan.maxprim, plan.coefficient_rows, classes.boys, dmat, d_shell, d_max, thr, sh_atom, natoms)
    return grad
