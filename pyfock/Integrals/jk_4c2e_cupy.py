"""
Coulomb and exchange matrices from four-center integrals on the GPU, evaluated in every SCF iteration (nothing is stored),
and the gradient of the energies that belong to them.
The shell pairs, their primitive pairs and Schwarz factors come from a plan of :func:`~pyfock.Integrals.jk_4c2e.build_plan`
with ``scheme='md'`` (:class:`~pyfock.Integrals.jk_4c2e_batched.BatchedPlan`), and the results and the screening are those
of its :meth:`~pyfock.Integrals.jk_4c2e_batched.BatchedPlan.direct`.

Coulomb matrix
    The density is expanded in the Hermite Gaussians of the primitive pairs (McMurchie and Davidson, J. Comput. Phys. 26,
    218 (1978); Ahmadi and Almlof, Chem. Phys. Lett. 246, 364 (1995)). One thread evaluates the potential of up to
    :data:`KETS` primitive pairs at one primitive pair, for every pair of Hermite orders.

Exchange matrix
    The shell quartets are screened with the density on the device, for one pair of shell-pair families (a class of
    angular momenta, contracted or not) at a time, and evaluated by Rys quadrature (Dupuis, Rys and King, J. Chem. Phys.
    65, 111 (1976)) with a kernel compiled for their angular momenta. A small quartet takes one thread. A larger one is
    shared by the threads of a block: every thread has one component pair of the bra shells, and the two-dimensional
    integrals are common.

Gradient
    The Coulomb part needs the Hermite potential of one order more, which the host contracts with the derivatives of the
    expansion coefficients. The exchange part is evaluated like the matrix, from the two-dimensional integrals of one order
    more on both sides; the fourth center follows from translational invariance.

The operator of the exchange is ``c1 / r + c2 erf(omega r) / r``, the exact exchange of a range-separated hybrid in one pass.
"""
import contextlib
import math
import warnings

import numba
import numpy as np
from numba import cuda
from numba.core.errors import NumbaPerformanceWarning

try:
    import cupy as cp
except Exception:                                  # pragma: no cover - CPU-only install
    cp = None

from .cuda_stream import gradient_stream
from .jk_4c2e_batched import (BOYS_SPACING, BOYS_TERMS, BOYS_TMAX, PRIMITIVE_FACTOR, PRIMITIVE_FACTOR_J, TWO_PI_52,
                              _from_hermite, _hermite_density, _pair_density, _shell_maxima, _sum_coulomb)
from .jk_4c2e_grad_batched import grad_batched
from .rys_attenuation_cuda import attenuate, attenuation_theta
from .rys_helpers_cuda import DATA_W, DATA_X, Roots

__all__ = ['DevicePlan', 'direct_jk_cupy', 'grad_4c2e_device']

# Primitive pairs of the ket per thread of the Coulomb kernel at most, and shell pairs of the ket per thread of the screening.
KETS = 64
# Threads of the Coulomb kernel for one pair of Hermite orders: with fewer pairs a thread takes less than KETS of them.
COULOMB_THREADS = 2 ** 18
# Quartets with more components than this are shared by the threads of a block.
ONE_THREAD = 108
# Threads of such a block at most.
BLOCK_THREADS = 128
# Shell quartets screened at once.
POOL = 32 * 1024 * 1024
# Copies of the forces, over which the threads are spread.
FORCE_COPIES = 64

# The kernels of this process. They are compiled when a class of angular momenta first occurs (one to two seconds each) and
# kept in the cache of Numba on disk. Its key contains the values that a kernel takes from the function around it, so these
# must be integers only: the pickle of a function differs between a module read from its source and from its .pyc file.
_KERNELS = {}


def _nb(array):
    """Numba view of a CuPy array without the synchronization of the current stream."""
    return cuda.as_cuda_array(array, sync=False)


def _nfunc(l):
    return (l + 1) * (l + 2) // 2


# ----------------------------------------------------------------------------
# Coulomb: potential of the density in Hermite Gaussians
# ----------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _index(t, u, v):
    """Place of a Hermite Gaussian among those of all orders."""
    n, k = t + u + v, u + v
    return n * (n + 1) * (n + 2) // 6 + k * (k + 1) // 2 + v


def _coulomb_kernel(lb, lk):
    """Kernel of the potential (Hermite order ``lb``) of the primitive pairs of order ``lk``."""
    key = 'J', lb, lk
    if key in _KERNELS:
        return _KERNELS[key]
    L = lb + lk
    nb, nr = ((n + 1) * (n + 2) * (n + 3) // 6 for n in (lb, L))
    nboys = L + 1       # the sizes of local arrays have to be constants of their own

    @cuda.jit(fastmath=True, cache=True)
    def kernel(nbra, nket, kets, bra, q_bra, ket, q_ket, d_bra, d_ket, d_max, thr, boys, potential):
        it = cuda.grid(1)
        i = it % nbra
        first = it // nbra * kets
        if first >= nket:
            return
        qi, di = q_bra[i], d_bra[i]
        if qi * q_ket[first] * d_max < thr:
            return
        V = cuda.local.array(nb, numba.float64)
        R = cuda.local.array(nr, numba.float64)
        F = cuda.local.array(nboys, numba.float64)
        for t in range(nb):
            V[t] = 0.0
        p, px, py, pz = bra[0, i], bra[1, i], bra[2, i], bra[3, i]
        for j in range(first, min(first + kets, nket)):
            qq = qi * q_ket[j]
            if qq * d_max < thr:
                break
            if qq * max(di, d_ket[j]) < thr:
                continue
            q = ket[0, j]
            x, y, z = px - ket[1, j], py - ket[2, j], pz - ket[3, j]
            rho = p * q / (p + q)
            T = rho * (x * x + y * y + z * z)
            c = 1.0 / math.sqrt(p + q)      # the expansion coefficients contain the other factors
            if T < BOYS_TMAX - 0.5 * BOYS_SPACING:
                g = int(T / BOYS_SPACING + 0.5)
                d = g * BOYS_SPACING - T
                f = boys[L, g, BOYS_TERMS - 1]
                for k in range(BOYS_TERMS - 2, -1, -1):
                    f = f * d + boys[L, g, k]
                F[L] = f
                if L > 0:
                    e = math.exp(-T)
                    for m in range(L - 1, -1, -1):
                        F[m] = (2.0 * T * F[m + 1] + e) / (2 * m + 1)
            else:
                f = 0.5 * math.sqrt(math.pi / T)
                F[0] = f
                for m in range(1, L + 1):
                    f *= (2 * m - 1) / (2.0 * T)
                    F[m] = f
            for m in range(L + 1):
                F[m] *= c
                c *= -2.0 * rho
            # R^(m)_tuv for m = L ... 0, the higher orders first, in place
            R[0] = F[L]
            for k in range(1, L + 1):
                for n in range(k, 0, -1):
                    for t in range(n, -1, -1):
                        for u in range(n - t, -1, -1):
                            v = n - t - u
                            if t > 0:
                                r = x * R[_index(t - 1, u, v)]
                                if t > 1:
                                    r += (t - 1) * R[_index(t - 2, u, v)]
                            elif u > 0:
                                r = y * R[_index(t, u - 1, v)]
                                if u > 1:
                                    r += (u - 1) * R[_index(t, u - 2, v)]
                            else:
                                r = z * R[_index(t, u, v - 1)]
                                if v > 1:
                                    r += (v - 1) * R[_index(t, u, v - 2)]
                            R[_index(t, u, v)] = r
                R[0] = F[L - k]
            row = 4
            for n in range(lk + 1):
                for t in range(n, -1, -1):
                    for u in range(n - t, -1, -1):
                        v = n - t - u
                        d = ket[row, j]
                        row += 1
                        s = 0
                        for n1 in range(lb + 1):
                            for t1 in range(n1, -1, -1):
                                for u1 in range(n1 - t1, -1, -1):
                                    V[s] += d * R[_index(t + t1, u + u1, v + n1 - t1 - u1)]
                                    s += 1
        for t in range(nb):
            cuda.atomic.add(potential, (t, i), V[t])

    _KERNELS[key] = kernel
    return kernel


# ----------------------------------------------------------------------------
# Exchange: screening
# ----------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _density_bound(gradient, d_shell, X, Y, Z, W):
    """Largest factor of an exchange integral in the matrix or, with ``gradient``, in the energy."""
    if gradient:
        return d_shell[X, Z] * d_shell[Y, W] + d_shell[X, W] * d_shell[Y, Z]
    return max(max(d_shell[X, Z], d_shell[X, W]), max(d_shell[Y, Z], d_shell[Y, W]))


@cuda.jit(fastmath=True, cache=True)
def _select_quartets(i0, i1, j0, j1, same, gradient, Q, pair_sh, sh_atom, d_shell, d_max, thr, tasks, count):
    """Appends the quartets of the pairs ``[i0, i1)`` with ``[j0, j1)`` that are not negligible to ``tasks``.
    ``same``: only those with ``j >= i``. ``gradient``: without those on one atom, which have no net force."""
    it = cuda.grid(1)
    n = i1 - i0
    i = i0 + it % n
    first = j0 + it // n * KETS
    if first >= j1 or Q[i] * Q[first] * d_max < thr:
        return
    found = cuda.local.array(KETS, numba.int32)
    nfound = 0
    X, Y = pair_sh[i, 0], pair_sh[i, 1]
    atom = sh_atom[X] if gradient and sh_atom[X] == sh_atom[Y] else -1
    for j in range(first, min(first + KETS, j1)):
        if same and j < i:
            continue
        qq = Q[i] * Q[j]
        if qq * d_max < thr:
            break
        Z, W = pair_sh[j, 0], pair_sh[j, 1]
        if qq * _density_bound(gradient, d_shell, X, Y, Z, W) >= thr and (sh_atom[Z] != atom or sh_atom[W] != atom):
            found[nfound] = j
            nfound += 1
    if nfound > 0:
        start = cuda.atomic.add(count, 0, nfound)
        for k in range(nfound):
            tasks[start + k, 0] = i
            tasks[start + k, 1] = found[k]


# ----------------------------------------------------------------------------
# Exchange: quartets
# ----------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _degeneracy(i, j, X, Y, Z, W):
    s = 1.0
    if X == Y:
        s *= 0.5
    if Z == W:
        s *= 0.5
    if i == j:
        s *= 0.5
    return s


@cuda.jit(device=True, inline=True)
def _recurrence(LB, LK, g, first, c0, d0, b00, b10, b01):
    """``g[n, m]``: the two-dimensional integral of the orders ``n`` and ``m``."""
    g[0, 0] = first
    if LB > 0:
        g[1, 0] = c0 * first
    for n in range(1, LB):
        g[n + 1, 0] = c0 * g[n, 0] + n * b10 * g[n - 1, 0]
    if LK > 0:
        g[0, 1] = d0 * first
        for n in range(1, LB + 1):
            g[n, 1] = d0 * g[n, 0] + n * b00 * g[n - 1, 0]
        for m in range(1, LK):
            g[0, m + 1] = d0 * g[0, m] + m * b01 * g[0, m - 1]
            for n in range(1, LB + 1):
                g[n, m + 1] = d0 * g[n, m] + m * b01 * g[n, m - 1] + n * b00 * g[n - 1, m]


@cuda.jit(device=True, inline=True)
def _powers(component, l):
    """Exponents of a Cartesian component of a shell."""
    k = 0
    for a in range(l, -1, -1):
        for b in range(l - a, -1, -1):
            if k == component:
                return a, b, l - a - b
            k += 1
    return 0, 0, 0


@cuda.jit(device=True, inline=True)
def _to_second(g, m, a, b, ab):
    """The integral of the powers ``(a, b)`` from ``g[a + b, m]``, ... by the binomial formula."""
    # with the coefficients written out: a division in double precision costs as much as the rest of this function
    if b == 0:
        return g[a, m]
    if b == 1:
        return g[a + 1, m] + ab * g[a, m]
    if b == 2:
        return g[a + 2, m] + ab * (2.0 * g[a + 1, m] + ab * g[a, m])
    if b == 3:
        return g[a + 3, m] + ab * (3.0 * g[a + 2, m] + ab * (3.0 * g[a + 1, m] + ab * g[a, m]))
    if b == 4:
        return g[a + 4, m] + ab * (4.0 * g[a + 3, m] + ab * (6.0 * g[a + 2, m] + ab * (4.0 * g[a + 1, m] + ab * g[a, m])))
    return g[a + 5, m] + ab * (5.0 * g[a + 4, m] + ab * (10.0 * g[a + 3, m] + ab * (
        10.0 * g[a + 2, m] + ab * (5.0 * g[a + 1, m] + ab * g[a, m]))))


@cuda.jit(device=True, inline=True)
def _transfer(lx, ly, lz, lw, g, ab, cd, t, h):
    """``h[a, b, c, d]`` from ``g[a + b, c + d]``, which is overwritten."""
    LB, LK = lx + ly, lz + lw
    for b in range(ly + 1):
        if b > 0:
            for a in range(LB - b + 1):
                for m in range(LK + 1):
                    g[a, m] = g[a + 1, m] + ab * g[a, m]
        for a in range(lx + 1):
            for m in range(LK + 1):
                t[0, m] = g[a, m]
            for d in range(1, lw + 1):
                for m in range(LK - d + 1):
                    t[d, m] = t[d - 1, m + 1] + cd * t[d - 1, m]
            for d in range(lw + 1):
                for c in range(lz + 1):
                    h[a, b, c, d] = t[d, c]


def _exchange_kernel(lx, ly, lz, lw):
    """``(kernel, threads per block, quartets per block)`` for the shells ``(lx ly|lz lw)``."""
    key = 'K', lx, ly, lz, lw
    if key in _KERNELS:
        return _KERNELS[key]
    nx, ny, nz, nw = (_nfunc(l) for l in (lx, ly, lz, lw))
    nxy, nzw = nx * ny, nz * nw
    LB, LK = lx + ly, lz + lw
    NR = (LB + LK) // 2 + 1
    # sizes of the local arrays, which have to be constants of their own
    size, nn, nm, nroots = nxy * nzw, LB + 1, LK + 1, 3 * NR
    na_, nb_, nc_, nd_ = lx + 1, ly + 1, lz + 1, lw + 1

    @cuda.jit(fastmath=True, cache=True)
    def one_thread(tasks, ntask, c1, c2, omega2, thr, pair_sh, pair_pp0, pair_ppn, pair_ab, prim, sh_off, sh_cen, sh_atom,
                   dmat, d_shell, data_x, data_w, G):
        it = cuda.grid(1)
        if it >= ntask:
            return
        i, j = tasks[it, 0], tasks[it, 1]
        X, Y, Z, W = pair_sh[i, 0], pair_sh[i, 1], pair_sh[j, 0], pair_sh[j, 1]
        x0, y0, z0, w0 = sh_off[X], sh_off[Y], sh_off[Z], sh_off[W]
        V = cuda.local.array(size, numba.float64)
        for k in range(nxy * nzw):
            V[k] = 0.0
        g = cuda.local.array((nn, nm), numba.float64)
        t = cuda.local.array((nd_, nm), numba.float64)
        hx = cuda.local.array((na_, nb_, nc_, nd_), numba.float64)
        hy = cuda.local.array((na_, nb_, nc_, nd_), numba.float64)
        hz = cuda.local.array((na_, nb_, nc_, nd_), numba.float64)
        roots = cuda.local.array(NR, numba.float64)
        weights = cuda.local.array(NR, numba.float64)
        limit = thr / _density_bound(False, d_shell, X, Y, Z, W)
        abx, aby, abz = pair_ab[i, 0], pair_ab[i, 1], pair_ab[i, 2]
        cdx, cdy, cdz = pair_ab[j, 0], pair_ab[j, 1], pair_ab[j, 2]
        a0, b0 = pair_pp0[i], pair_pp0[j]
        for a in range(a0, a0 + pair_ppn[i]):
            qa = prim[a, 5]
            if qa * prim[b0, 5] < limit:
                break
            p, px, py, pz = prim[a, 0], prim[a, 1], prim[a, 2], prim[a, 3]
            for b in range(b0, b0 + pair_ppn[j]):
                if qa * prim[b, 5] < limit:
                    break
                q = prim[b, 0]
                x, y, z = px - prim[b, 1], py - prim[b, 2], pz - prim[b, 3]
                inv = 1.0 / (p + q)
                rho = p * q * inv
                T = rho * (x * x + y * y + z * z)
                pref = TWO_PI_52 / (p * q) * math.sqrt(inv) * prim[a, 4] * prim[b, 4]
                for part in range(2):
                    c = c1 if part == 0 else c2
                    if c == 0.0:
                        continue
                    theta = 1.0 if part == 0 else attenuation_theta(rho, omega2)
                    Roots(NR, theta * T, data_x, data_w, roots, weights)
                    if part == 1:
                        attenuate(NR, theta, roots, weights)
                    for r in range(NR):
                        t2 = roots[r] / (1.0 + roots[r])
                        fb, fk = q * t2 * inv, p * t2 * inv
                        b00, b10, b01 = 0.5 * t2 * inv, 0.5 * (1.0 - fb) / p, 0.5 * (1.0 - fk) / q
                        _recurrence(LB, LK, g, 1.0, px - sh_cen[X, 0] - fb * x, prim[b, 1] - sh_cen[Z, 0] + fk * x,
                                    b00, b10, b01)
                        _transfer(lx, ly, lz, lw, g, abx, cdx, t, hx)
                        _recurrence(LB, LK, g, 1.0, py - sh_cen[X, 1] - fb * y, prim[b, 2] - sh_cen[Z, 1] + fk * y,
                                    b00, b10, b01)
                        _transfer(lx, ly, lz, lw, g, aby, cdy, t, hy)
                        _recurrence(LB, LK, g, weights[r] * pref * c, pz - sh_cen[X, 2] - fb * z,
                                    prim[b, 3] - sh_cen[Z, 2] + fk * z, b00, b10, b01)
                        _transfer(lx, ly, lz, lw, g, abz, cdz, t, hz)
                        k = 0
                        for ax in range(lx, -1, -1):
                            for ay in range(lx - ax, -1, -1):
                                for bx in range(ly, -1, -1):
                                    for by in range(ly - bx, -1, -1):
                                        for cx in range(lz, -1, -1):
                                            for cy in range(lz - cx, -1, -1):
                                                for dx in range(lw, -1, -1):
                                                    for dy in range(lw - dx, -1, -1):
                                                        V[k] += (hx[ax, bx, cx, dx] * hy[ay, by, cy, dy]
                                                                 * hz[lx - ax - ay, ly - bx - by, lz - cx - cy, lw - dx - dy])
                                                        k += 1
        s = _degeneracy(i, j, X, Y, Z, W)
        yw = cuda.local.array((ny, nw), numba.float64)
        yz = cuda.local.array((ny, nz), numba.float64)
        for y in range(ny):
            for w in range(nw):
                yw[y, w] = 0.0
            for z in range(nz):
                yz[y, z] = 0.0
        k = 0
        for x in range(nx):
            xz = cuda.local.array(nz, numba.float64)
            xw = cuda.local.array(nw, numba.float64)
            for z in range(nz):
                xz[z] = 0.0
            for w in range(nw):
                xw[w] = 0.0
            for y in range(ny):
                for z in range(nz):
                    d_xz, d_yz = dmat[x0 + x, z0 + z], dmat[y0 + y, z0 + z]
                    for w in range(nw):
                        v = V[k]
                        k += 1
                        xz[z] += v * dmat[y0 + y, w0 + w]
                        yz[y, z] += v * dmat[x0 + x, w0 + w]
                        xw[w] += v * d_yz
                        yw[y, w] += v * d_xz
            for z in range(nz):
                cuda.atomic.add(G, (x0 + x, z0 + z), s * xz[z])
            for w in range(nw):
                cuda.atomic.add(G, (x0 + x, w0 + w), s * xw[w])
        for y in range(ny):
            for z in range(nz):
                cuda.atomic.add(G, (y0 + y, z0 + z), s * yz[y, z])
            for w in range(nw):
                cuda.atomic.add(G, (y0 + y, w0 + w), s * yw[y, w])

    share = max(1, BLOCK_THREADS // nxy)

    @cuda.jit(fastmath=True, cache=True)
    def shared(tasks, ntask, c1, c2, omega2, thr, pair_sh, pair_pp0, pair_ppn, pair_ab, prim, sh_off, sh_cen, sh_atom,
               dmat, d_shell, data_x, data_w, G):
        lane = cuda.threadIdx.x
        own, xy = lane // nxy, lane % nxy
        it = cuda.blockIdx.x * share + own
        # the powers of the component pair of this thread
        x, y = xy // ny, xy % ny
        ax, ay, az = _powers(x, lx)
        bx, by, bz = _powers(y, ly)
        # shared by the threads of a quartet: nodes and weights, then the two-dimensional integrals
        nodes = cuda.shared.array((share, 2, NR), numba.float64)
        weight = cuda.shared.array((share, 2, NR), numba.float64)
        g = cuda.shared.array((share, nroots, nn, nm), numba.float64)
        V = cuda.local.array(nzw, numba.float64)
        t = cuda.local.array(nm, numba.float64)
        h = cuda.local.array((3, nc_, nd_), numba.float64)
        for k in range(nzw):
            V[k] = 0.0
        # the primitive quartets of the longest quartet of the block
        nloop = 0
        first = cuda.blockIdx.x * share
        for k in range(first, min(first + share, ntask)):
            nloop = max(nloop, pair_ppn[tasks[k, 0]] * pair_ppn[tasks[k, 1]])
        used = it < ntask
        i, j = 0, 0
        if used:
            i, j = tasks[it, 0], tasks[it, 1]
        X, Y, Z, W = pair_sh[i, 0], pair_sh[i, 1], pair_sh[j, 0], pair_sh[j, 1]
        limit = thr / _density_bound(False, d_shell, X, Y, Z, W)
        na, nb = pair_ppn[i], pair_ppn[j]
        for loop in range(nloop):
            active = used and loop < na * nb
            a, b = pair_pp0[i], pair_pp0[j]
            if active:
                a += loop // nb
                b += loop % nb
                active = prim[a, 5] * prim[b, 5] >= limit
            p, q = prim[a, 0], prim[b, 0]
            px, py, pz = prim[a, 1], prim[a, 2], prim[a, 3]
            qx, qy, qz = prim[b, 1], prim[b, 2], prim[b, 3]
            inv = 1.0 / (p + q)
            rho = p * q * inv
            for part in range(2):
                c = c1 if part == 0 else c2
                if c == 0.0:
                    continue
                if active and xy == part:
                    theta = 1.0 if part == 0 else attenuation_theta(rho, omega2)
                    T = rho * ((px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2)
                    Roots(NR, theta * T, data_x, data_w, nodes[own, part], weight[own, part])
                    if part == 1:
                        attenuate(NR, theta, nodes[own, part], weight[own, part])
            cuda.syncthreads()
            for part in range(2):
                c = c1 if part == 0 else c2
                if c == 0.0:
                    continue
                if active:
                    for k in range(xy, 3 * NR, nxy):
                        r, d = k // 3, k % 3
                        t2 = nodes[own, part, r] / (1.0 + nodes[own, part, r])
                        fb, fk = q * t2 * inv, p * t2 * inv
                        value = 1.0
                        if d == 2:
                            value = weight[own, part, r] * c * TWO_PI_52 / (p * q) * math.sqrt(inv) * prim[a, 4] * prim[b, 4]
                        P, Qd = prim[a, 1 + d], prim[b, 1 + d]
                        _recurrence(LB, LK, g[own, k], value, P - sh_cen[X, d] - fb * (P - Qd),
                                    Qd - sh_cen[Z, d] + fk * (P - Qd), 0.5 * t2 * inv, 0.5 * (1.0 - fb) / p,
                                    0.5 * (1.0 - fk) / q)
                cuda.syncthreads()
                if active:
                    for r in range(NR):
                        for d in range(3):
                            e, f = (ax, bx) if d == 0 else ((ay, by) if d == 1 else (az, bz))
                            ab, cd = pair_ab[i, d], pair_ab[j, d]
                            for m in range(LK + 1):
                                t[m] = _to_second(g[own, 3 * r + d], m, e, f, ab)
                            for m in range(lz + 1):
                                h[d, m, 0] = t[m]
                            for n in range(1, lw + 1):
                                for m in range(LK - n + 1):
                                    t[m] = t[m + 1] + cd * t[m]
                                for m in range(lz + 1):
                                    h[d, m, n] = t[m]
                        k = 0
                        for cx in range(lz, -1, -1):
                            for cy in range(lz - cx, -1, -1):
                                for dx in range(lw, -1, -1):
                                    for dy in range(lw - dx, -1, -1):
                                        V[k] += h[0, cx, dx] * h[1, cy, dy] * h[2, lz - cx - cy, lw - dx - dy]
                                        k += 1
                cuda.syncthreads()
        if not used:
            return
        s = _degeneracy(i, j, X, Y, Z, W)
        x, y = sh_off[X] + x, sh_off[Y] + y
        z0, w0 = sh_off[Z], sh_off[W]
        xw = cuda.local.array(nw, numba.float64)
        yw = cuda.local.array(nw, numba.float64)
        for w in range(nw):
            xw[w] = 0.0
            yw[w] = 0.0
        k = 0
        for z in range(z0, z0 + nz):
            xz, yz = 0.0, 0.0
            d_xz, d_yz = dmat[x, z], dmat[y, z]
            for w in range(nw):
                v = V[k]
                k += 1
                xz += v * dmat[y, w0 + w]
                yz += v * dmat[x, w0 + w]
                xw[w] += v * d_yz
                yw[w] += v * d_xz
            cuda.atomic.add(G, (x, z), s * xz)
            cuda.atomic.add(G, (y, z), s * yz)
        for w in range(nw):
            cuda.atomic.add(G, (x, w0 + w), s * xw[w])
            cuda.atomic.add(G, (y, w0 + w), s * yw[w])

    if nxy * nzw <= ONE_THREAD:
        _KERNELS[key] = one_thread, 128, 128
    else:
        _KERNELS[key] = shared, share * nxy, share
    return _KERNELS[key]


# ----------------------------------------------------------------------------
# Exchange: gradient
# ----------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _add_forces(forces, A, B, C, D, f, factor):
    """Adds the derivatives ``f`` for the first three centers, and that for the fourth from translational invariance."""
    copy = cuda.blockIdx.x % FORCE_COPIES
    for d in range(3):
        a, b, c = factor * f[d], factor * f[3 + d], factor * f[6 + d]
        cuda.atomic.add(forces, (copy, A, d), a)
        cuda.atomic.add(forces, (copy, B, d), b)
        cuda.atomic.add(forces, (copy, C, d), c)
        cuda.atomic.add(forces, (copy, D, d), -a - b - c)


@cuda.jit(device=True, inline=True)
def _all_tables(lx, ly, lz, lw, g, ab, cd, alpha, beta, gamma, s, t, h):
    """``h[k, a, b, c, d]`` for every power: the integral (``k`` = 0) and its derivatives for the first three centers. The
    exponents are doubled; ``g`` is overwritten."""
    LB, LK = lx + ly, lz + lw
    for b in range(ly + 2):
        if b > 0:
            for a in range(LB + 2 - b):
                for m in range(LK + 2):
                    g[a, m] = g[a + 1, m] + ab * g[a, m]
        for a in range(min(lx + 1, LB + 1 - b) + 1):
            for m in range(LK + 2):
                t[m] = g[a, m]
            for d in range(lw + 1):
                if d > 0:
                    for m in range(LK + 2 - d):
                        t[m] = t[m + 1] + cd * t[m]
                for c in range(lz + 2):
                    s[a, b, c, d] = t[c]
    for a in range(lx + 1):
        for b in range(ly + 1):
            for c in range(lz + 1):
                for d in range(lw + 1):
                    h[0, a, b, c, d] = s[a, b, c, d]
                    v = alpha * s[a + 1, b, c, d]
                    if a > 0:
                        v -= a * s[a - 1, b, c, d]
                    h[1, a, b, c, d] = v
                    v = beta * s[a, b + 1, c, d]
                    if b > 0:
                        v -= b * s[a, b - 1, c, d]
                    h[2, a, b, c, d] = v
                    v = gamma * s[a, b, c + 1, d]
                    if c > 0:
                        v -= c * s[a, b, c - 1, d]
                    h[3, a, b, c, d] = v


@cuda.jit(device=True, inline=True)
def _tables(LK, lz, lw, g, a, b, ab, cd, alpha, beta, gamma, h, t):
    """``h[k, c, d]`` for the powers ``a`` and ``b``: the integral and its derivatives for the first three centers.
    The exponents are doubled."""
    for k in range(3):
        top = LK + 1 if k == 0 else LK
        for m in range(top + 1):
            if k == 0:
                v = _to_second(g, m, a, b, ab)
            elif k == 1:
                v = alpha * _to_second(g, m, a + 1, b, ab)
                if a > 0:
                    v -= a * _to_second(g, m, a - 1, b, ab)
            else:
                v = beta * _to_second(g, m, a, b + 1, ab)
                if b > 0:
                    v -= b * _to_second(g, m, a, b - 1, ab)
            t[m] = v
        for d in range(lw + 1):
            if d > 0:
                for m in range(top - d + 1):
                    t[m] = t[m + 1] + cd * t[m]
            for c in range(lz + 1):
                h[k, c, d] = t[c]
                if k == 0:
                    v = gamma * t[c + 1]
                    if c > 0:
                        v -= c * t[c - 1]
                    h[3, c, d] = v


@cuda.jit(device=True, inline=True)
def _contract(lz, lw, hx, hy, hz, weight, f):
    """Adds the products of one component pair of the first two shells with all of the others."""
    k = 0
    for cx in range(lz, -1, -1):
        for cy in range(lz - cx, -1, -1):
            cz = lz - cx - cy
            for dx in range(lw, -1, -1):
                for dy in range(lw - dx, -1, -1):
                    dz = lw - dx - dy
                    w = weight[k]
                    k += 1
                    ix, iy, iz = hx[0, cx, dx], hy[0, cy, dy], hz[0, cz, dz]
                    yz, xz, xy = w * iy * iz, w * ix * iz, w * ix * iy
                    for n in range(3):
                        f[3 * n] += hx[n + 1, cx, dx] * yz
                        f[3 * n + 1] += hy[n + 1, cy, dy] * xz
                        f[3 * n + 2] += hz[n + 1, cz, dz] * xy


def _gradient_kernel(lx, ly, lz, lw):
    """As :func:`_exchange_kernel`, for the derivatives of the exchange energy. The derivative for a center raises and lowers
    the power of its function, ``d/dA_x = 2 alpha (a + 1) - a (a - 1)``, one direction at a time."""
    key = 'G', lx, ly, lz, lw
    if key in _KERNELS:
        return _KERNELS[key]
    nx, ny, nz, nw = (_nfunc(l) for l in (lx, ly, lz, lw))
    nxy, nzw = nx * ny, nz * nw
    LB, LK = lx + ly, lz + lw
    NR = (LB + LK + 1) // 2 + 1
    # sizes of the local arrays, which have to be constants of their own
    nn, nm, nroots, nc_, nd_ = LB + 2, LK + 2, 3 * NR, lz + 1, lw + 1
    na_, nb_, na1, nb1, nc1 = lx + 1, ly + 1, lx + 2, ly + 2, lz + 2

    @cuda.jit(fastmath=True, cache=True)
    def one_thread(tasks, ntask, c1, c2, omega2, thr, pair_sh, pair_pp0, pair_ppn, pair_ab, prim, sh_off, sh_cen, sh_atom,
                   dmat, d_shell, data_x, data_w, forces):
        it = cuda.grid(1)
        if it >= ntask:
            return
        i, j = tasks[it, 0], tasks[it, 1]
        X, Y, Z, W = pair_sh[i, 0], pair_sh[i, 1], pair_sh[j, 0], pair_sh[j, 1]
        x0, y0, z0, w0 = sh_off[X], sh_off[Y], sh_off[Z], sh_off[W]
        gamma = cuda.local.array((nxy, nzw), numba.float64)
        for xy in range(nxy):
            x, y = x0 + xy // ny, y0 + xy % ny
            for zw in range(nzw):
                z, w = z0 + zw // nw, w0 + zw % nw
                gamma[xy, zw] = dmat[x, z] * dmat[y, w] + dmat[x, w] * dmat[y, z]
        g = cuda.local.array((nn, nm), numba.float64)
        s = cuda.local.array((na1, nb1, nc1, nd_), numba.float64)
        hx = cuda.local.array((4, na_, nb_, nc_, nd_), numba.float64)
        hy = cuda.local.array((4, na_, nb_, nc_, nd_), numba.float64)
        hz = cuda.local.array((4, na_, nb_, nc_, nd_), numba.float64)
        t = cuda.local.array(nm, numba.float64)
        f = cuda.local.array(9, numba.float64)
        roots = cuda.local.array(NR, numba.float64)
        weights = cuda.local.array(NR, numba.float64)
        for k in range(9):
            f[k] = 0.0
        limit = thr / _density_bound(True, d_shell, X, Y, Z, W)
        a0, b0 = pair_pp0[i], pair_pp0[j]
        for a in range(a0, a0 + pair_ppn[i]):
            qa = prim[a, 5]
            if qa * prim[b0, 5] < limit:
                break
            p, px, py, pz, alpha = prim[a, 0], prim[a, 1], prim[a, 2], prim[a, 3], 2.0 * prim[a, 6]
            beta = 2.0 * p - alpha
            for b in range(b0, b0 + pair_ppn[j]):
                if qa * prim[b, 5] < limit:
                    break
                q = prim[b, 0]
                x, y, z = px - prim[b, 1], py - prim[b, 2], pz - prim[b, 3]
                inv = 1.0 / (p + q)
                rho = p * q * inv
                T = rho * (x * x + y * y + z * z)
                pref = TWO_PI_52 / (p * q) * math.sqrt(inv) * prim[a, 4] * prim[b, 4]
                for part in range(2):
                    c = c1 if part == 0 else c2
                    if c == 0.0:
                        continue
                    theta = 1.0 if part == 0 else attenuation_theta(rho, omega2)
                    Roots(NR, theta * T, data_x, data_w, roots, weights)
                    if part == 1:
                        attenuate(NR, theta, roots, weights)
                    for r in range(NR):
                        t2 = roots[r] / (1.0 + roots[r])
                        fb, fk = q * t2 * inv, p * t2 * inv
                        b00, b10, b01 = 0.5 * t2 * inv, 0.5 * (1.0 - fb) / p, 0.5 * (1.0 - fk) / q
                        _recurrence(LB + 1, LK + 1, g, 1.0, px - sh_cen[X, 0] - fb * x, prim[b, 1] - sh_cen[Z, 0] + fk * x,
                                    b00, b10, b01)
                        _all_tables(lx, ly, lz, lw, g, pair_ab[i, 0], pair_ab[j, 0], alpha, beta, 2.0 * prim[b, 6], s, t, hx)
                        _recurrence(LB + 1, LK + 1, g, 1.0, py - sh_cen[X, 1] - fb * y, prim[b, 2] - sh_cen[Z, 1] + fk * y,
                                    b00, b10, b01)
                        _all_tables(lx, ly, lz, lw, g, pair_ab[i, 1], pair_ab[j, 1], alpha, beta, 2.0 * prim[b, 6], s, t, hy)
                        _recurrence(LB + 1, LK + 1, g, weights[r] * pref * c, pz - sh_cen[X, 2] - fb * z,
                                    prim[b, 3] - sh_cen[Z, 2] + fk * z, b00, b10, b01)
                        _all_tables(lx, ly, lz, lw, g, pair_ab[i, 2], pair_ab[j, 2], alpha, beta, 2.0 * prim[b, 6], s, t, hz)
                        xy = 0
                        for ax in range(lx, -1, -1):
                            for ay in range(lx - ax, -1, -1):
                                for bx in range(ly, -1, -1):
                                    for by in range(ly - bx, -1, -1):
                                        _contract(lz, lw, hx[:, ax, bx], hy[:, ay, by], hz[:, lx - ax - ay, ly - bx - by],
                                                  gamma[xy], f)
                                        xy += 1
        _add_forces(forces, sh_atom[X], sh_atom[Y], sh_atom[Z], sh_atom[W], f, -_degeneracy(i, j, X, Y, Z, W))

    share = max(1, BLOCK_THREADS // nxy)

    @cuda.jit(fastmath=True, cache=True)
    def shared(tasks, ntask, c1, c2, omega2, thr, pair_sh, pair_pp0, pair_ppn, pair_ab, prim, sh_off, sh_cen, sh_atom,
               dmat, d_shell, data_x, data_w, forces):
        lane = cuda.threadIdx.x
        own, xy = lane // nxy, lane % nxy
        it = cuda.blockIdx.x * share + own
        x, y = xy // ny, xy % ny
        ax, ay, az = _powers(x, lx)
        bx, by, bz = _powers(y, ly)
        nodes = cuda.shared.array((share, 2, NR), numba.float64)
        weight = cuda.shared.array((share, 2, NR), numba.float64)
        g = cuda.shared.array((share, nroots, nn, nm), numba.float64)
        gamma = cuda.local.array(nzw, numba.float64)
        h = cuda.local.array((3, 4, nc_, nd_), numba.float64)
        t = cuda.local.array(nm, numba.float64)
        f = cuda.local.array(9, numba.float64)
        for k in range(9):
            f[k] = 0.0
        nloop = 0
        first = cuda.blockIdx.x * share
        for k in range(first, min(first + share, ntask)):
            nloop = max(nloop, pair_ppn[tasks[k, 0]] * pair_ppn[tasks[k, 1]])
        used = it < ntask
        i, j = 0, 0
        if used:
            i, j = tasks[it, 0], tasks[it, 1]
        X, Y, Z, W = pair_sh[i, 0], pair_sh[i, 1], pair_sh[j, 0], pair_sh[j, 1]
        if used:
            x, y = sh_off[X] + x, sh_off[Y] + y
            for zw in range(nzw):
                z, w = sh_off[Z] + zw // nw, sh_off[W] + zw % nw
                gamma[zw] = dmat[x, z] * dmat[y, w] + dmat[x, w] * dmat[y, z]
        limit = thr / _density_bound(True, d_shell, X, Y, Z, W)
        na, nb = pair_ppn[i], pair_ppn[j]
        for loop in range(nloop):
            active = used and loop < na * nb
            a, b = pair_pp0[i], pair_pp0[j]
            if active:
                a += loop // nb
                b += loop % nb
                active = prim[a, 5] * prim[b, 5] >= limit
            p, q = prim[a, 0], prim[b, 0]
            inv = 1.0 / (p + q)
            rho = p * q * inv
            for part in range(2):
                c = c1 if part == 0 else c2
                if c == 0.0:
                    continue
                if active and xy == part:
                    theta = 1.0 if part == 0 else attenuation_theta(rho, omega2)
                    T = rho * ((prim[a, 1] - prim[b, 1]) ** 2 + (prim[a, 2] - prim[b, 2]) ** 2 + (prim[a, 3] - prim[b, 3]) ** 2)
                    Roots(NR, theta * T, data_x, data_w, nodes[own, part], weight[own, part])
                    if part == 1:
                        attenuate(NR, theta, nodes[own, part], weight[own, part])
            cuda.syncthreads()
            for part in range(2):
                c = c1 if part == 0 else c2
                if c == 0.0:
                    continue
                if active:
                    for k in range(xy, 3 * NR, nxy):
                        r, d = k // 3, k % 3
                        t2 = nodes[own, part, r] / (1.0 + nodes[own, part, r])
                        fb, fk = q * t2 * inv, p * t2 * inv
                        value = 1.0
                        if d == 2:
                            value = weight[own, part, r] * c * TWO_PI_52 / (p * q) * math.sqrt(inv) * prim[a, 4] * prim[b, 4]
                        P, Qd = prim[a, 1 + d], prim[b, 1 + d]
                        _recurrence(LB + 1, LK + 1, g[own, k], value, P - sh_cen[X, d] - fb * (P - Qd),
                                    Qd - sh_cen[Z, d] + fk * (P - Qd), 0.5 * t2 * inv, 0.5 * (1.0 - fb) / p,
                                    0.5 * (1.0 - fk) / q)
                cuda.syncthreads()
                if active:
                    alpha = 2.0 * prim[a, 6]
                    for r in range(NR):
                        for d in range(3):
                            e = ax if d == 0 else (ay if d == 1 else az)
                            u = bx if d == 0 else (by if d == 1 else bz)
                            _tables(LK, lz, lw, g[own, 3 * r + d], e, u, pair_ab[i, d], pair_ab[j, d], alpha, 2.0 * p - alpha,
                                   2.0 * prim[b, 6], h[d], t)
                        _contract(lz, lw, h[0], h[1], h[2], gamma, f)
                cuda.syncthreads()
        if used:
            _add_forces(forces, sh_atom[X], sh_atom[Y], sh_atom[Z], sh_atom[W], f, -_degeneracy(i, j, X, Y, Z, W))

    if nxy * nzw <= ONE_THREAD:
        _KERNELS[key] = one_thread, 128, 128
    else:
        _KERNELS[key] = shared, share * nxy, share
    return _KERNELS[key]


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
class DevicePlan:
    """The shell pairs of a :class:`~pyfock.Integrals.jk_4c2e_batched.BatchedPlan` on the device."""

    def __init__(self, plan):
        if cp is None:
            raise RuntimeError('CuPy is required for DevicePlan.')
        if plan.coulomb_operator[1] != 0.0:
            raise ValueError('The Coulomb matrix of the device kernels belongs to 1/r.')
        self.plan = plan
        self.stream, self.nb_stream = gradient_stream()
        self._coulomb = None
        start, _, _, exponent, coefficient = plan._primitives
        # the components of a shell in the order of the kernels
        for l in range(plan.lmax + 1):
            shells = np.flatnonzero(plan.sh_l == l)
            if shells.size:
                first = plan.sh_off[shells[0]]
                expected = [(x, y, l - x - y) for x in range(l, -1, -1) for y in range(l - x, -1, -1)]
                if not np.array_equal(plan.bfs_lmn[first:first + plan.sh_nbf[shells[0]]], expected):
                    raise ValueError('The device kernels need the Cartesian components in lexicographic order.')
        # families: a class of angular momenta, contracted or not, by decreasing Schwarz factor
        rank = np.argsort(np.argsort(plan.classes.order, kind='stable'), kind='stable')
        key = 2 * rank[plan.pair_cls] + (plan.ppn == 1)
        order = np.lexsort((-plan.Q, key))
        used, begin = np.unique(key[order], return_index=True)
        self.first = np.append(begin, order.size)
        self.shells = plan.classes.shells[np.argsort(plan.classes.order, kind='stable')[used // 2]]
        self.Q = plan.Q[order]
        data = plan.data
        primitives = np.stack([data[start + c] for c in range(4)] + [coefficient, data[start + 4], exponent], axis=1)
        pair_sh = plan.pair_sh[order]
        with self.stream:
            self.arrays = {name: cp.asarray(np.ascontiguousarray(value)) for name, value in (
                ('pair_sh', pair_sh.astype(np.int32)), ('pair_pp0', plan.first_prim[order].astype(np.int32)),
                ('pair_ppn', plan.ppn[order].astype(np.int32)), ('Q', self.Q),
                ('pair_ab', plan.sh_cen[pair_sh[:, 0]] - plan.sh_cen[pair_sh[:, 1]]), ('prim', primitives),
                ('sh_off', plan.sh_off.astype(np.int32)), ('sh_cen', plan.sh_cen),
                ('sh_atom', plan.bfs_atoms[plan.sh_off].astype(np.int32)), ('data_x', DATA_X), ('data_w', DATA_W),
                ('boys', plan.classes.boys))}
        self.stream.synchronize()
        self.nb = {name: _nb(value) for name, value in self.arrays.items()}

    # ------------------------------------------------------------------
    def _coulomb_layout(self, extra):
        """Per Hermite order: the primitive pairs (by decreasing Schwarz factor) and their places in the plan."""
        if self._coulomb is None or self._coulomb[0] != extra:
            B = self.plan.coulomb_blocks(extra)
            offset = self.plan.classes.offset
            order = self.plan.classes.order[B.cls]
            groups = []
            for l in np.unique(order):
                k = np.flatnonzero(order == l)
                k = k[np.argsort(-B.q[k], kind='stable')]
                nd, nv = int(offset[l + 1]), int(offset[l + 1 + extra])
                place = (B.row[k] * B.blocks.shape[1] + B.lane[k])[None, :]
                rows = np.arange(4 + nv)[:, None] * B.blocks.shape[1]
                groups.append((int(l), B.q[k], cp.asarray(B.q[k]), B.owner[k], cp.asarray(place + rows[:4 + nd]),
                               cp.asarray(place + rows[4:])))
            self._coulomb = extra, B, groups
        return self._coulomb[1:]

    def hermite_potential(self, dmat, threshold, extra=0):
        """As the method of the host plan, with the potential evaluated on the device."""
        plan, classes = self.plan, self.plan.classes
        with _on(self.stream):
            B, groups = self._coulomb_layout(extra)
            pair_d = _pair_density(dmat, plan.pair_sh, plan.pair_off, plan.sh_off, plan.sh_nbf)
            d_pair = (4.0 if extra == 0 else 2.0) * np.maximum.reduceat(np.abs(pair_d), plan.pair_off[:-1])
            _hermite_density(B.owner, B.rec, B.cls, B.row, B.lane, B.block, plan.data, pair_d, plan.pair_off,
                             plan.pair_weight, d_pair, classes.tables, B.blocks, B.d_block, 8 * numba.get_num_threads())
            d_max, thr = float(d_pair.max()), PRIMITIVE_FACTOR_J * threshold
            blocks = cp.asarray(B.blocks).ravel()
            total = cp.zeros_like(blocks)
            sign = cp.asarray(classes.sign)
            data = [(cp.ascontiguousarray(blocks[density]), cp.asarray(d_pair[owner]))
                    for _, _, _, owner, density, _ in groups]
            for (lb, q, q_dev, _, _, places), (bra, d_bra) in zip(groups, data):
                potential = cp.zeros(places.shape)
                for (lk, q_k, qk_dev, _, _, _), (ket, d_ket) in zip(groups, data):
                    # the pairs of both sides that can contribute at all
                    nbra = int(np.searchsorted(-q, -thr / (q_k[0] * d_max), side='right'))
                    nket = int(np.searchsorted(-q_k, -thr / (q[0] * d_max), side='right'))
                    if nbra == 0 or nket == 0:
                        continue
                    kets = min(KETS, max(4, nbra * nket // COULOMB_THREADS))
                    threads = nbra * ((nket + kets - 1) // kets)
                    _coulomb_kernel(lb + extra, lk)[(threads + 127) // 128, 128, self.nb_stream](
                        nbra, nket, kets, _nb(bra), _nb(q_dev), _nb(ket), _nb(qk_dev), _nb(d_bra), _nb(d_ket), d_max, thr,
                        self.nb['boys'], _nb(potential))
                total[places] = potential * sign[:potential.shape[0], None]
            return B, cp.asnumpy(total).reshape(B.blocks.shape)

    def coulomb(self, dmat, threshold):
        """``J`` (NumPy array)."""
        plan = self.plan
        B, potential = self.hermite_potential(dmat, threshold)
        H = _from_hermite(B.owner, B.rec, B.cls, B.row, B.lane, plan.data, potential, plan.pair_off, plan.pair_weight,
                          plan.classes.tables)
        return _sum_coulomb(H, 1.0, plan.nao, plan.pair_sh, plan.pair_off, plan.sh_off, plan.sh_nbf)

    def _exchange_pass(self, make_kernel, gradient, density, d_shell, d_max, threshold, out):
        """Calls the kernels of ``make_kernel`` for the quartets that matter. ``d_max``: largest density bound."""
        nb, first, Q = self.nb, self.first, self.Q
        c1, c2, omega2 = self.plan.operator
        limit = threshold / d_max
        size = np.diff(first)
        pool = max(min(POOL, int(size.max()) ** 2), int(size.max()))
        tasks, count = cp.empty((pool, 2), dtype=cp.int32), cp.zeros(1, dtype=cp.int32)
        density, d_shell, out, nb_tasks, nb_count = (_nb(a) for a in (density, d_shell, out, tasks, count))
        for fi in range(first.size - 1):
            for fj in range(fi + 1):
                i, i1, j0, j1 = first[fi], first[fi + 1], first[fj], first[fj + 1]
                i1 = i + np.searchsorted(-Q[i:i1], -limit / Q[j0], side='right')
                kernel = None
                while i < i1:
                    j2 = j0 + np.searchsorted(-Q[j0:j1], -limit / Q[i], side='right')
                    if j2 == j0:
                        break
                    n = min(i1 - i, pool // (j2 - j0))
                    count.fill(0)
                    threads = int(n * ((j2 - j0 + KETS - 1) // KETS))
                    _select_quartets[(threads + 127) // 128, 128, self.nb_stream](
                        int(i), int(i + n), int(j0), int(j2), fi == fj, gradient, nb['Q'], nb['pair_sh'], nb['sh_atom'],
                        d_shell, d_max, threshold, nb_tasks, nb_count)
                    found = int(count[0])
                    if found:
                        if kernel is None:
                            kernel, width, quartets = make_kernel(*(int(l) for l in (*self.shells[fi], *self.shells[fj])))
                        kernel[(found + quartets - 1) // quartets, width, self.nb_stream](
                            nb_tasks, found, c1, c2, omega2, PRIMITIVE_FACTOR * threshold, nb['pair_sh'], nb['pair_pp0'],
                            nb['pair_ppn'], nb['pair_ab'], nb['prim'], nb['sh_off'], nb['sh_cen'], nb['sh_atom'], density,
                            d_shell, nb['data_x'], nb['data_w'], out)
                    i += n

    def _density(self, dmat):
        """Density matrix without the scale factors of the Cartesian components, its shell maxima and the largest one."""
        d_shell, d_max = _shell_maxima(dmat, self.plan.sh_off, self.plan.sh_nbf)
        scale = cp.asarray(self.plan.comp_scale)
        return cp.asarray(np.ascontiguousarray(dmat)) * scale[:, None] * scale, cp.asarray(d_shell), d_max, scale

    def exchange(self, dmat, threshold):
        """``K`` (NumPy array) of the exchange operator of the plan."""
        with _on(self.stream):
            density, d_shell, d_max, scale = self._density(dmat)
            G = cp.zeros((self.plan.nao, self.plan.nao))
            if d_max > 0.0:
                self._exchange_pass(_exchange_kernel, False, density, d_shell, d_max, threshold, G)
            return cp.asnumpy((G + G.T) * scale[:, None] * scale)

    def exchange_gradient(self, dmat, threshold):
        """``d/dR`` of ``-1/4 sum D_ac D_bd (ab|cd)`` for the exchange operator of the plan."""
        with _on(self.stream):
            density, d_shell, d_max, _ = self._density(dmat)
            forces = cp.zeros((FORCE_COPIES, int(self.plan.bfs_atoms.max()) + 1, 3))
            if d_max > 0.0:
                self._exchange_pass(_gradient_kernel, True, density, d_shell, 2.0 * d_max * d_max, threshold, forces)
            return cp.asnumpy(forces.sum(axis=0))


@contextlib.contextmanager
def _on(stream):
    """``stream`` as the current stream, without the warnings about the few threads of a small class."""
    with stream, warnings.catch_warnings():
        warnings.simplefilter('ignore', NumbaPerformanceWarning)
        yield


def _device_plan(plan):
    """The device arrays of a plan, which are kept with it."""
    if plan.__dict__.get('device') is None:
        plan.device = DevicePlan(plan)
    return plan.device


def direct_jk_cupy(plan, dmat, with_k=True, threshold=None):
    """
    :func:`~pyfock.Integrals.jk_4c2e.direct_jk` evaluated on the GPU: ``(J, K)``, or ``J`` when ``with_k`` is False, or ``K``
    when it is ``'only'`` (NumPy arrays). ``plan`` has the scheme ``'md'``; its device arrays are kept for the next call.
    """
    device = _device_plan(plan)
    dmat = np.ascontiguousarray(cp.asnumpy(dmat) if isinstance(dmat, cp.ndarray) else dmat, dtype=np.float64)
    threshold = plan.threshold if threshold is None else float(threshold)
    if isinstance(with_k, str) and with_k == 'only':
        return device.exchange(dmat, threshold)
    J = device.coulomb(dmat, threshold)
    return (J, device.exchange(dmat, threshold)) if with_k else J


def grad_4c2e_device(plan, dmat, exx_coef=0.0, threshold=None, coulomb_coef=1.0):
    """:func:`~pyfock.Integrals.jk_4c2e_grad.grad_4c2e` for a plan with the scheme ``'md'``, evaluated on the GPU (NumPy
    array)."""
    dmat = np.ascontiguousarray(cp.asnumpy(dmat) if isinstance(dmat, cp.ndarray) else dmat, dtype=np.float64)
    return grad_batched(plan, dmat, float(exx_coef), plan.threshold if threshold is None else float(threshold),
                        float(coulomb_coef), device=_device_plan(plan))
