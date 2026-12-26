"""
Electron density and molecular orbitals on a regular (cube file) grid on the GPU.

The device counterpart of :mod:`pyfock.Integrals.eval_regular_grid`, in double precision. The boxes of the grid are
grouped into chunks, and the blocks of the density matrix are gathered and multiplied (batched GEMMs) by the parts
of the exchange-correlation algorithm 4 (:mod:`pyfock.Integrals.eval_xc_4_cupy`) that serve its k-d tree leaves. The
kernels that touch the points are written for the regular grid: they find a point from its box and the three axes, so
no list of points is made or copied to the device, and they write the results directly to their place on the grid.
An orbital needs neither chunks nor matrix products: one kernel sums it over the shells of every box.
"""
import math

import numba
import numpy as np
from numba import cuda, njit, prange

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from .cuda_compat import imin
from .eval_regular_grid import _box_shells, _screen, _shell_factors
from .eval_xc_3 import shell_data
from .eval_xc_3_helpers import EXP_CUTOFF, _expand_shells_to_bf_parallel
from .eval_xc_4_cupy import _nb, gemm_runs, make_chunks
from . import eval_xc_4_cuda_kernels as K

__all__ = ['density_on_regular_grid_cupy', 'orbital_on_regular_grid_cupy']

EDGE = 8
"""Points along the edges of a box (the boxes have equal sizes, for the batched matrix products)."""

THREADS = 128
"""Threads per block of the kernels over the points of a box."""

_power = K._ipow_factory(numba.float64)


@njit(parallel=True, cache=True, nogil=True)
def _list_shells(dx2, dy2, dz2, sh_rcut2, sh_nbf, ptr, shells):
    """The shells of every box ``b`` into ``shells[ptr[b]:ptr[b + 1]]``."""
    ny = dy2.shape[0]
    nz = dz2.shape[0]
    for ix in prange(dx2.shape[0]):
        for iy in range(ny):
            for iz in range(nz):
                b = (ix * ny + iy) * nz + iz
                found = np.empty(sh_rcut2.shape[0], np.int64)
                count, _ = _box_shells(dx2[ix], dy2[iy], dz2[iz], sh_rcut2, sh_nbf, found)
                shells[ptr[b]:ptr[b] + count] = found[:count]


# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _grid_point(m, box, shape):
    """Position on the grid of point ``m`` of the box ``(ix, iy, iz)`` (z fastest), and ``ok``: whether the box
    has this point (the last boxes along an axis may be smaller; ``m`` counts the points it has)."""
    iy = (box // shape[5]) % shape[4]
    iz = box % shape[5]
    ix = box // (shape[4] * shape[5])
    nx = imin(EDGE, shape[0] - ix * EDGE)
    ny = imin(EDGE, shape[1] - iy * EDGE)
    nz = imin(EDGE, shape[2] - iz * EDGE)
    i = m // (ny * nz)
    return ix * EDGE + i, iy * EDGE + (m // nz) % ny, iz * EDGE + m % nz, i < nx


@cuda.jit(device=True, inline=True)
def _radial(s, r2, sh_nprim, sh_expnts, sh_coef):
    """Contraction of the first function of shell ``s`` at the squared distance ``r2``."""
    R = 0.0
    for p in range(sh_nprim[s]):
        t = sh_expnts[s, p] * r2
        if t < EXP_CUTOFF:
            R += sh_coef[s, p] * math.exp(-t)
    return R


@cuda.jit(fastmath=True, cache=True)
def _functions_kernel(x, y, z, shape, ent_leaf, ent_shell, ent_col, c_leaves, c_npad, c_off, sh_coords, sh_nprim,
                      sh_expnts, sh_bf0, sh_nbf, sh_coef, bf_lmn, bf_ratio, out):
    """Values of the functions of one shell (one block) at the points of one box of the chunk; the shell fills the
    columns from ``ent_col`` of the ``kpad x npad`` block of the box. The padding is not touched."""
    entry = cuda.blockIdx.x
    b = ent_leaf[entry]
    s = ent_shell[entry]
    m = cuda.threadIdx.x
    while True:
        i, j, k, ok = _grid_point(m, c_leaves[b], shape)
        if not ok:
            return
        dx = x[i] - sh_coords[s, 0]
        dy = y[j] - sh_coords[s, 1]
        dz = z[k] - sh_coords[s, 2]
        R = _radial(s, dx * dx + dy * dy + dz * dz, sh_nprim, sh_expnts, sh_coef)
        first = c_off[b] + m * c_npad[b] + ent_col[entry]
        for c in range(sh_nbf[s]):
            f = sh_bf0[s] + c
            out[first + c] = (bf_ratio[f] * R * _power(dx, bf_lmn[f, 0]) * _power(dy, bf_lmn[f, 1])
                              * _power(dz, bf_lmn[f, 2]))
        m += THREADS


@cuda.jit(fastmath=True, cache=True)
def _density_kernel(F, chi, shape, tile_leaf, tile_ptr, c_leaves, c_kpad, c_npad, c_off, leaf_k, leaf_nbf, rho):
    """``rho = sum_j F_j chi_j`` with ``F = chi D``, one warp per point (block = 4 points of one box)."""
    tile = cuda.blockIdx.x
    b = tile_leaf[tile]
    m = (tile - tile_ptr[b]) * K.PT_TILE + cuda.threadIdx.x // 32
    lane = cuda.threadIdx.x % 32
    box = c_leaves[b]
    if m >= leaf_k[box]:
        return
    row = c_off[b] + m * c_npad[b]
    s = 0.0
    for j in range(lane, leaf_nbf[box], 32):
        s += F[row + j] * chi[row + j]
    o = 16
    while o > 0:
        s += cuda.shfl_down_sync(0xffffffff, s, o)
        o //= 2
    if lane == 0:
        i, j, k, _ = _grid_point(m, box, shape)
        rho[i, j, k] = s


@cuda.jit(fastmath=True, cache=True)
def _orbital_kernel(x, y, z, shape, coeffs, box_ptr, box_shells, sh_coords, sh_nprim, sh_expnts, sh_bf0, sh_nbf,
                    sh_coef, bf_lmn, bf_ratio, psi):
    """``psi = sum_f C_f chi_f`` at the points of one box (one block)."""
    box = cuda.blockIdx.x
    m = cuda.threadIdx.x
    while True:
        i, j, k, ok = _grid_point(m, box, shape)
        if not ok:
            return
        total = 0.0
        for q in range(box_ptr[box], box_ptr[box + 1]):
            s = box_shells[q]
            dx = x[i] - sh_coords[s, 0]
            dy = y[j] - sh_coords[s, 1]
            dz = z[k] - sh_coords[s, 2]
            angular = 0.0
            for f in range(sh_bf0[s], sh_bf0[s] + sh_nbf[s]):
                angular += (coeffs[f] * bf_ratio[f] * _power(dx, bf_lmn[f, 0]) * _power(dy, bf_lmn[f, 1])
                            * _power(dz, bf_lmn[f, 2]))
            total += angular * _radial(s, dx * dx + dy * dy + dz * dz, sh_nprim, sh_expnts, sh_coef)
        psi[i, j, k] = total
        m += THREADS


# ---------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------
class _Boxes:
    """The boxes of a regular grid with their shells, and the shell data, on the host and as Numba views of device
    arrays (``nb``)."""

    def __init__(self, basis, x, y, z, ncores):
        axes = [np.ascontiguousarray(a, dtype=np.float64).reshape(-1) for a in (x, y, z)]
        edges = [np.append(np.arange(0, a.shape[0], EDGE), a.shape[0]) for a in axes]
        self.shape = tuple(a.shape[0] for a in axes)
        sd = shell_data(basis)
        before = numba.get_num_threads()
        numba.set_num_threads(max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS))))
        try:
            distances, self.points, nshells, self.nfun = _screen(axes, edges, sd)
            self.ptr = np.concatenate(([0], np.cumsum(nshells)))
            self.shells = np.empty(int(self.ptr[-1]), dtype=np.int64)
            _list_shells(*distances, sd['sh_rcut2'], sd['sh_nbf'], self.ptr, self.shells)
            self.bf_ptr, self.bf = _expand_shells_to_bf_parallel(self.ptr, self.shells, sd['sh_bf0'], sd['sh_nbf'])
        finally:
            numba.set_num_threads(before)
        self.sh_nbf = sd['sh_nbf']
        sh_coef, bf_ratio = _shell_factors(sd)
        i32, f64 = np.int32, np.float64
        arrays = {'x': (axes[0], f64), 'y': (axes[1], f64), 'z': (axes[2], f64),
                  'shape': (self.shape + tuple(e.shape[0] - 1 for e in edges), i32),
                  'sh_coords': (sd['sh_coords'], f64), 'sh_nprim': (sd['sh_nprim'], i32),
                  'sh_expnts': (sd['sh_expnts'], f64), 'sh_bf0': (sd['sh_bf0'], i32), 'sh_nbf': (sd['sh_nbf'], i32),
                  'sh_coef': (sh_coef, f64), 'bf_lmn': (sd['bf_lmn'], i32), 'bf_ratio': (bf_ratio, f64)}
        self.arrays = {key: cp.asarray(np.ascontiguousarray(a, dtype=t)) for key, (a, t) in arrays.items()}
        self.nb = {key: _nb(a) for key, a in self.arrays.items()}

    def args(self, *names):
        return [self.nb[name] for name in names]


def _stream():
    return cuda.external_stream(cp.cuda.get_current_stream().ptr)


def density_on_regular_grid_cupy(basis, dmat, x, y, z, ncores=1):
    """The density of :func:`~pyfock.Integrals.eval_regular_grid.density_on_regular_grid`, evaluated on the GPU.
    ``dmat`` may be on the host or on the device; ``ncores`` threads screen the shells. Returns a NumPy array."""
    D = cp.ascontiguousarray(cp.asarray(dmat, dtype=cp.float64))
    if D.shape != (basis.bfs_nao, basis.bfs_nao):
        raise ValueError('dmat has the wrong shape.')
    boxes = _Boxes(basis, x, y, z, ncores)
    stream = _stream()
    leaf_k, leaf_nbf, bf_ptr, bf = (cp.asarray(a.astype(np.int32))
                                    for a in (boxes.points, boxes.nfun, boxes.bf_ptr, boxes.bf))
    rho = cp.zeros(boxes.shape)
    # the basis functions and F of a chunk, and its blocks of the density matrix
    chunks, _ = make_chunks(boxes.points, boxes.nfun, lambda kpad, npad: 8 * (2 * kpad * npad + npad * npad))
    for ch in chunks:
        # one entry per shell of every box of the chunk
        count = np.diff(boxes.ptr)[ch.leaves_host]
        start = np.repeat(np.cumsum(count) - count, count)
        ent_leaf = np.repeat(np.arange(ch.count), count)
        ent_shell = boxes.shells[boxes.ptr[ch.leaves_host][ent_leaf] + np.arange(ent_leaf.shape[0]) - start]
        width = boxes.sh_nbf[ent_shell]
        column = np.cumsum(width) - width
        entries = [cp.asarray(a.astype(np.int32)) for a in (ent_leaf, ent_shell, column - column[start])]
        chi = cp.zeros(ch.total_kn)
        _functions_kernel[ent_leaf.shape[0], THREADS, stream](
            *boxes.args('x', 'y', 'z', 'shape'), *(_nb(a) for a in entries), ch.nb['leaves'], ch.nb['npad'],
            ch.nb['off'], *boxes.args('sh_coords', 'sh_nprim', 'sh_expnts', 'sh_bf0', 'sh_nbf', 'sh_coef', 'bf_lmn',
                                      'bf_ratio'), _nb(chi))
        Ds = cp.empty(ch.total_nn)
        K.gather_dmat_kernel[np.dtype(np.float64)][ch.ntiles['sq'], K.SQ_TILE, stream](
            _nb(D), *ch.tiles('sq'), *ch.leaf_args(False), _nb(bf_ptr), _nb(bf), _nb(leaf_nbf), _nb(Ds))
        F = cp.empty(ch.total_kn)
        # column-major F^T (npad x kpad) = Ds (npad x npad) chi^T (npad x kpad)
        gemm_runs(ch, 'N', 'N', lambda kp, n: (n, kp, n, n, n, n, n * n, kp * n, kp * n),
                  Ds, 0, 1, 'nn', chi, 0, 1, 'kn', F, 1, 'kn', np.float64)
        _density_kernel[ch.ntiles['pt'], 32 * K.PT_TILE, stream](
            _nb(F), _nb(chi), boxes.nb['shape'], *ch.tiles('pt'), *ch.leaf_args(), _nb(leaf_k), _nb(leaf_nbf),
            _nb(rho))
        del chi, Ds, F
    return cp.asnumpy(rho)


def orbital_on_regular_grid_cupy(basis, coeffs, x, y, z, ncores=1):
    """The orbital of :func:`~pyfock.Integrals.eval_regular_grid.orbital_on_regular_grid`, evaluated on the GPU.
    ``coeffs`` may be on the host or on the device. Returns a NumPy array."""
    C = cp.ascontiguousarray(cp.asarray(coeffs, dtype=cp.float64))
    if C.shape != (basis.bfs_nao,):
        raise ValueError('coeffs has the wrong shape.')
    boxes = _Boxes(basis, x, y, z, ncores)
    ptr, shells = (cp.asarray(a.astype(np.int32)) for a in (boxes.ptr, boxes.shells))
    psi = cp.empty(boxes.shape)
    _orbital_kernel[boxes.points.shape[0], THREADS, _stream()](
        *boxes.args('x', 'y', 'z', 'shape'), _nb(C), _nb(ptr), _nb(shells),
        *boxes.args('sh_coords', 'sh_nprim', 'sh_expnts', 'sh_bf0', 'sh_nbf', 'sh_coef', 'bf_lmn', 'bf_ratio'),
        _nb(psi))
    return cp.asnumpy(psi)
