"""
Exchange-correlation energy and potential matrix on the GPU: algorithm 4.

The device counterpart of the CPU algorithm 3 (:mod:`pyfock.Integrals.eval_xc_3`), driven by the same
plan (:class:`~pyfock.Integrals.eval_xc_3.XCPlan`): the grid is cut into compact k-d tree leaves, and
every leaf carries the list of shells whose radial cutoff reaches one of its points. A leaf holds a
fraction of the functions that a batch of the previous GPU algorithm (``eval_xc_3_cupy``, fixed batches
of 20480 points screened as a whole) has to carry, so the dense matrix products, which dominate the cost,
shrink by that factor squared.

**Chunks.** Every leaf is padded to ``kpad x npad`` (points x functions, multiples of 8, zero in the
padding). The leaves are sorted by that shape and cut into chunks that fit a memory budget; a chunk is one
flat buffer per quantity, leaf after leaf (:class:`Chunk`). Every kernel covers a whole chunk in one launch
(its blocks are the tiles of all the chunk's leaves), and the leaves of equal shape are the strided batches
of one cuBLAS GEMM (``dgemmStridedBatched``/``sgemmStridedBatched``), so a large grid costs a few launches
per kernel rather than one per group of leaves.

**Per chunk: pass 1, the functional, pass 2.** Pass 1 evaluates the basis functions of a chunk with the
arithmetic of the CPU (a shell beyond its cutoff is zero at a point, a primitive with ``alpha r^2 > 46`` is
dropped): the shell-warp kernel takes tiles of 32 points x 32 functions, evaluates the radial part once per
shell and point and scales it per function. It then gathers the leaves' blocks of the density matrix, forms
``F = chi D`` (and ``H_c = d_c chi D`` for tau) with batched GEMMs and reduces the density, its gradient and
tau (one warp per point) into arrays of the chunk's own points. The functional is pointwise, so it is
evaluated on those (the native CuPy implementations, or pylibxc on the host), and pass 2 contracts the basis
functions of pass 1, still in memory, with its derivatives (``Bm = f0 chi + f . grad chi``), forms
``M = chi^T Bm`` with a batched GEMM and adds the upper triangle of ``M + M^T`` to the potential matrix. The
basis functions are evaluated once per evaluation, at the price of one functional call per chunk (a few for a
large grid; functionals made of many small kernels, such as the meta-GGAs, pay their launches per chunk).

**Precision.** ``precision=cupy.float32`` evaluates the basis functions, the density-matrix blocks and
the GEMMs in single precision (the dynamic precision of the SCF), with the point-to-shell offsets taken
from single-precision coordinates relative to the centre of each leaf; the reductions across functions,
the functional, the energy and the accumulated potential matrix stay in double precision.

The potential matrix is accumulated with atomic additions, so its last bits (1e-16 relative) may vary
from run to run, unlike the CPU algorithm 3.

The kernels are in :mod:`pyfock.Integrals.eval_xc_4_cuda_kernels`; see also ``docs/developers/xc_algo3.md``, section 5.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
    from cupy_backends.cuda.libs import cublas as _cublas
except Exception:                       # pragma: no cover - CPU-only install
    cp = None
    _cublas = None

from pyfock import XC
from .eval_xc_2 import _xc_functionals
from .eval_xc_3 import _get_plan
from .eval_xc_3_helpers import _expand_shells_to_bf_parallel
from . import eval_xc_4_cuda_kernels as K

__all__ = ['eval_xc_4_cupy', 'GPUPlanData', 'Chunk', 'gpu_plan_data', 'functional_on_grid', 'density_pass',
           'gemm_strided_batched', 'gemm_runs']

ALIGN = 8
"""Leaves are padded to multiples of this many points and functions."""

MAX_BATCH_BYTES = 8 * 1024 ** 3
"""Upper bound of the work arrays of one chunk (the actual budget is also limited to 30% of the free device
memory, which decides on cards below ~27 GB). Fewer, larger chunks mean fewer launches and functional calls."""

_RHO_MIN = 1.0e-30

FUSED_DENSITY = False
"""GGA density pass of the gradient (:func:`density_pass`): store only the basis-function values (the GEMM
operand) and evaluate their gradients inside the density reduction (``eval_xc_4_cuda_kernels.density_fused_kernel``)
instead of storing and reading them back. The energy evaluation keeps the gradients, which pass 2 reuses."""

SHELL_AO = True
"""Evaluate the basis functions with the shell-warp kernel (``eval_xc_4_cuda_kernels.ao_shell_kernel``: the radial
part once per shell and point) where the basis allows it; False: the AO kernel (one thread per point and
function)."""


def _ceil_to(x, a):
    return ((np.asarray(x, dtype=np.int64) + a - 1) // a) * a


def _nb(array):
    """A Numba view of a CuPy array that does not synchronize the stream on every kernel launch (Numba
    synchronizes the stream exported in ``__cuda_array_interface__`` unless asked not to)."""
    return cuda.as_cuda_array(array, sync=False)


# ---------------------------------------------------------------------------------------------------
# cuBLAS
# ---------------------------------------------------------------------------------------------------
_ONE = {np.dtype(np.float64): np.array(1.0, np.float64), np.dtype(np.float32): np.array(1.0, np.float32)}
_ZERO = {np.dtype(np.float64): np.array(0.0, np.float64), np.dtype(np.float32): np.array(0.0, np.float32)}


def gemm_strided_batched(transa, transb, m, n, k, a_ptr, lda, stride_a, b_ptr, ldb, stride_b, c_ptr, ldc, stride_c,
                         batch, dtype, beta=0.0):
    """Column-major ``C_i = op(A_i) op(B_i) (+ beta C_i)`` for ``i < batch`` on the current CuPy stream
    (raw pointers; ``transa``/``transb`` are ``'N'`` or ``'T'``)."""
    dtype = np.dtype(dtype)
    handle = cp.cuda.device.get_cublas_handle()
    _cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
    mode = _cublas.getPointerMode(handle)
    _cublas.setPointerMode(handle, _cublas.CUBLAS_POINTER_MODE_HOST)
    ta = _cublas.CUBLAS_OP_T if transa == 'T' else _cublas.CUBLAS_OP_N
    tb = _cublas.CUBLAS_OP_T if transb == 'T' else _cublas.CUBLAS_OP_N
    one = _ONE[dtype]
    zero = _ZERO[dtype] if beta == 0.0 else np.array(beta, dtype)
    fn = _cublas.dgemmStridedBatched if dtype == np.float64 else _cublas.sgemmStridedBatched
    try:
        fn(handle, ta, tb, int(m), int(n), int(k), one.ctypes.data, int(a_ptr), int(lda), int(stride_a),
           int(b_ptr), int(ldb), int(stride_b), zero.ctypes.data, int(c_ptr), int(ldc), int(stride_c), int(batch))
    finally:
        _cublas.setPointerMode(handle, mode)


# ---------------------------------------------------------------------------------------------------
# Device copy of a plan
# ---------------------------------------------------------------------------------------------------
class GPUPlanData:
    """The arrays of an :class:`~pyfock.Integrals.eval_xc_3.XCPlan` on the device (the grid in plan order, the
    leaves' ranges and function lists, the shell data; single-precision offsets from the leaf centres) and
    the chunks of leaves (:meth:`batches`, built on demand per kind of work and memoized)."""

    def __init__(self, plan, max_batch_bytes=None):
        t0 = timer()
        self.plan = plan
        self.device = cp.cuda.Device().id
        self.max_batch_bytes = int(max_batch_bytes or MAX_BATCH_BYTES)
        self.max_leaves_per_batch = 65535
        """Upper bound of the leaves of one batch (the grid dimension of the kernels; lower it to test the
        batching, then clear ``_batches``)."""
        sd = plan.shell
        i32 = np.int32
        leaf_k = (plan.leaf_hi - plan.leaf_lo).astype(np.int64)
        # the functions of every leaf, in the order of its shell list
        leaf_bf_ptr, leaf_bf = _expand_shells_to_bf_parallel(plan.leaf_sh_ptr, plan.leaf_sh, sd['sh_bf0'], sd['sh_nbf'])
        self.leaf_k_host = leaf_k
        self.leaf_lo_host = np.asarray(plan.leaf_lo, dtype=np.int64)
        self.leaf_nbf_host = np.asarray(plan.leaf_nbf, dtype=np.int64)

        def up(a, dtype):
            return cp.asarray(np.ascontiguousarray(a, dtype=dtype))

        self.coords = up(plan.coords, np.float64)
        self.weights = up(plan.weights, np.float64)
        # single precision: offsets of the points and of the shell centres from the centre of their leaf
        by_lo = np.argsort(plan.leaf_lo, kind='stable')               # the leaves cover the points in this order
        leaf_of_point = np.repeat(by_lo, leaf_k[by_lo])
        npts_leaf = np.maximum(leaf_k, 1).astype(np.float64)
        centre = np.zeros((plan.nleaf, 3))
        for c in range(3):
            centre[:, c] = np.bincount(leaf_of_point, weights=plan.coords[:, c], minlength=plan.nleaf) / npts_leaf
        rel_pts = plan.coords - centre[leaf_of_point]
        leaf_of_bf = np.repeat(np.arange(plan.nleaf, dtype=np.int64), np.diff(leaf_bf_ptr))
        bf_shell = np.repeat(np.arange(sd['nsh']), sd['sh_nbf'])
        rel_bf = sd['sh_coords'][bf_shell[leaf_bf]] - centre[leaf_of_bf]
        d = {}
        d['leaf_lo'] = up(plan.leaf_lo, i32)
        d['leaf_k'] = up(leaf_k, i32)
        d['leaf_nbf'] = up(plan.leaf_nbf, i32)
        d['leaf_bf_ptr'] = up(leaf_bf_ptr, i32)
        d['leaf_bf'] = up(leaf_bf, i32)
        d['sh_coords'] = up(sd['sh_coords'], np.float64)
        d['sh_rcut2'] = up(sd['sh_rcut2'], np.float64)
        d['sh_nprim'] = up(sd['sh_nprim'], i32)
        d['bf_lmn'] = up(sd['bf_lmn'], i32)
        d['bf_shell'] = up(bf_shell, i32)
        d['rel_pts'] = up(rel_pts, np.float32)
        d['rel_bf'] = up(rel_bf.reshape(-1, 3), np.float32)
        d['rcut2_f32'] = up(sd['sh_rcut2'], np.float32)
        self.arrays = d
        self.sh_expnts = {np.dtype(np.float64): up(sd['sh_expnts'], np.float64),
                          np.dtype(np.float32): up(sd['sh_expnts'], np.float32)}
        self.bf_coef = {np.dtype(np.float64): up(sd['bf_coef'], np.float64),
                        np.dtype(np.float32): up(sd['bf_coef'], np.float32)}
        # The contraction coefficients of a shell's functions differ by a factor (their normalisation):
        # coef[i] = ratio[i] * coef[first function of the shell]. The shell-warp AO kernel evaluates the radial
        # part once per shell with the latter and scales it per function; a basis without this structure keeps
        # the AO kernel (``shell_ao``).
        ref = sd['bf_coef'][sd['sh_bf0']][bf_shell]
        rows = np.arange(ref.shape[0])
        pmax = np.argmax(np.abs(ref), axis=1)
        ratio = sd['bf_coef'][rows, pmax] / ref[rows, pmax]
        self.shell_ao = bool(np.all(np.abs(sd['bf_coef'] - ratio[:, None] * ref) <= 1e-14 * np.abs(sd['bf_coef'])))
        self.sh_coef = {np.dtype(t): up(sd['bf_coef'][sd['sh_bf0']], t) for t in (np.float64, np.float32)}
        self.bf_ratio = {np.dtype(t): up(ratio, t) for t in (np.float64, np.float32)}
        # Numba views, made once
        self.nb = {key: _nb(value) for key, value in d.items()}
        self.nb['coords'] = _nb(self.coords)
        self.nb_expnts = {key: _nb(value) for key, value in self.sh_expnts.items()}
        self.nb_coef = {key: _nb(value) for key, value in self.bf_coef.items()}
        self.nb_sh_coef = {key: _nb(value) for key, value in self.sh_coef.items()}
        self.nb_ratio = {key: _nb(value) for key, value in self.bf_ratio.items()}
        self._batches = {}
        self._chunk_bytes = {}
        self.ao_cache = None
        """Basis functions kept on the device between evaluations (``save_ao_values``): a dict with the chunk key,
        the number of components, the precision and one flat buffer per chunk (the layout of the AO kernel)."""
        self._ao_cache_refused = set()
        self.build_time = timer() - t0

    def matches(self, plan):
        return plan is self.plan and cp.cuda.Device().id == self.device

    def coord_args(self):
        """The first arguments of the AO kernels: the coordinates in both forms (see the kernels)."""
        nb = self.nb
        return nb['coords'], nb['rel_pts'], nb['rel_bf'], nb['rcut2_f32']

    def ao_args(self, dtype):
        """The arguments of the AO kernels after the chunk's leaf arguments (fixed per plan and precision)."""
        nb = self.nb
        dtype = np.dtype(dtype)
        return (nb['leaf_lo'], nb['leaf_k'], nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], nb['bf_shell'],
                nb['sh_coords'], nb['sh_rcut2'], nb['sh_nprim'], self.nb_expnts[dtype], nb['bf_lmn'], self.nb_coef[dtype])

    def ao_shell_args(self, dtype):
        """The arguments of the shell-warp AO kernel after the chunk's leaf arguments."""
        nb = self.nb
        dtype = np.dtype(dtype)
        return (nb['leaf_lo'], nb['leaf_k'], nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], nb['bf_shell'],
                nb['sh_coords'], nb['sh_rcut2'], nb['sh_nprim'], self.nb_expnts[dtype], self.nb_sh_coef[dtype],
                nb['bf_lmn'], self.nb_ratio[dtype])

    def eval_ao(self, ch, dtype, nd, out, nb_stream):
        """Values (``nd = 1``) or values and gradients (``nd = 4``) of the basis functions of chunk ``ch`` into the
        flat buffer ``out`` (the layout of the AO kernels): the shell-warp kernel where the basis allows it
        (``SHELL_AO``), else the AO kernel."""
        dtype = np.dtype(dtype)
        if SHELL_AO and self.shell_ao:
            K.ao_shell_kernel[(dtype, nd)][ch.ntiles['ao32'], 32 * K.AO2_WARPS[dtype], nb_stream](
                *self.coord_args(), *ch.tiles('ao32'), *ch.leaf_args(), *self.ao_shell_args(dtype), _nb(out))
        else:
            dummy_cot, dummy_w = self._dummies(dtype)
            K.ao_kernel[(dtype, nd, 0)][ch.ntiles['ao'], K.AO_TILE, nb_stream](
                *self.coord_args(), *ch.tiles('ao'), *ch.leaf_args(), *self.ao_args(dtype), nd, _nb(out), 0,
                dummy_cot, dummy_w)

    def _dummies(self, dtype):
        d = self.__dict__.setdefault('_dummy', {})
        if dtype not in d:
            d[dtype] = (_nb(cp.zeros((4, 1))), _nb(cp.zeros(1, dtype=dtype)))
        return d[dtype]

    def batches(self, bytes_per_leaf, key):
        """The chunks of leaves (:class:`Chunk`) for work that needs ``bytes_per_leaf(kpad, npad)`` bytes per
        leaf: the leaves with points and functions, sorted by their padded size ``(npad, kpad)`` (plan order,
        i.e. spatially close leaves together, within one size) and cut into chunks that stay within the
        memory budget (and ``max_leaves_per_batch``). Memoized under ``key``."""
        if key not in self._batches:
            self._batches[key], self._chunk_bytes[key] = make_chunks(
                self.leaf_k_host, self.leaf_nbf_host, bytes_per_leaf, self.max_batch_bytes, self.max_leaves_per_batch)
        return self._batches[key]

    def chunk_points(self, ch):
        """The points of chunk ``ch`` in a contiguous order of their own: leaf ``b`` of the chunk owns the points
        ``off_b + [0, k_b)``. Memoized on the chunk: their number ``n``, ``leaf_lo`` (per plan leaf: the offset in
        this order; the density and pass-2 kernels take it in place of the plan offsets, the AO kernel keeps
        those for the coordinates), the weights in this order and ``index``, the points' positions in the plan."""
        if ch.points is None:
            leaves = ch.leaves_host
            k = self.leaf_k_host[leaves].astype(np.int64)
            off = np.zeros(leaves.shape[0] + 1, dtype=np.int64)
            off[1:] = np.cumsum(k)
            lo_local = np.zeros(self.leaf_k_host.shape[0], dtype=np.int32)
            lo_local[leaves] = off[:-1]
            n = int(off[-1])
            idx = np.repeat(self.leaf_lo_host[leaves] - off[:-1], k) + np.arange(n, dtype=np.int64)
            idx = cp.asarray(idx)
            ch.points = {'n': n, 'leaf_lo': cp.asarray(lo_local), 'weights': self.weights[idx], 'index': idx}
            ch.nb['leaf_lo_local'] = _nb(ch.points['leaf_lo'])
        return ch.points

    def cached_ao(self, key, nd, dtype):
        """The per-chunk buffers of the AO cache when it holds ``nd`` components in ``dtype`` for the chunks of
        ``key``, else None."""
        c = self.ao_cache
        if c is not None and c['key'] == key and c['nd'] == nd and c['dtype'] == np.dtype(dtype):
            return c['buffers']
        return None

    def ao_cache_bytes(self, key, nd, dtype):
        return int(sum(nd * ch.total_kn for ch in self._batches[key])) * np.dtype(dtype).itemsize

    def ao_cache_fits(self, key, nd, dtype):
        """Whether an AO cache of ``nd`` components in ``dtype`` fits beside the work arrays of the largest chunk
        (the device memory of an existing cache of another precision counts as free: it is replaced). The chunks
        run one after the other, their arrays going back to the pool in between, and the estimate of a chunk
        includes its basis functions, which are part of the cache; the margin covers the whole-grid arrays of
        the functional."""
        need = self.ao_cache_bytes(key, nd, dtype) + self._chunk_bytes.get(key, 0) + 512 * 1024 ** 2
        free, _total = cp.cuda.runtime.memGetInfo()
        avail = free + cp.get_default_memory_pool().free_bytes()
        if self.ao_cache is not None:
            avail += sum(b.nbytes for b in self.ao_cache['buffers'])
        return need <= 0.9 * avail

    def release_ao_cache(self):
        """Free the device memory of the AO cache."""
        self.ao_cache = None

    def reserve(self, key):
        """Make sure that the work arrays of the largest chunk of ``key`` fit into free device memory: if they do
        not, the cached free blocks of CuPy's pool are released first. They may belong to other streams (the
        pool keeps them apart, so they would not serve this one), and on Windows the driver pages oversubscribed
        device memory instead of failing an allocation, which slows every kernel down by an order of magnitude."""
        need = int(1.1 * self._chunk_bytes.get(key, 0)) + 64 * 1024 ** 2
        free, _total = cp.cuda.runtime.memGetInfo()
        if free < need:
            cp.get_default_memory_pool().free_all_blocks()


class Chunk:
    """Leaves processed together, one kernel launch per step: leaf ``b`` of the chunk (plan leaf
    ``leaves[b]``) is a ``kpad[b] x npad[b]`` block at offset ``nd * off[b]`` of a flat buffer with ``nd``
    components (``offnn[b]`` for the ``npad x npad`` matrices). ``runs`` are the ranges of leaves of equal
    shape ``(b0, b1, kpad, npad)``, the strided batches of the GEMMs. The tile tables map the blocks of a
    kernel launch to their leaves (``*_leaf``) and the first block of every leaf (``*_ptr``): ``ao`` for the
    (32 functions x 4 points) blocks, ``sq`` for the (32 x 8) blocks of the square matrices, ``pt`` for the
    4-point blocks of the one-warp-per-point kernels, ``fn`` for the 128-function blocks."""

    def __init__(self, leaves, kpad, npad):
        leaves = np.asarray(leaves, dtype=np.int64)
        kpad = np.asarray(kpad, dtype=np.int64)
        npad = np.asarray(npad, dtype=np.int64)
        count = leaves.shape[0]
        self.count = count
        self.leaves_host = leaves
        self.points = None
        kn = kpad * npad
        nn = npad * npad
        off = np.zeros(count + 1, dtype=np.int64)
        off[1:] = np.cumsum(kn)
        offnn = np.zeros(count + 1, dtype=np.int64)
        offnn[1:] = np.cumsum(nn)
        self.total_kn = int(off[-1])
        self.total_nn = int(offnn[-1])
        self.off_host = off
        self.offnn_host = offnn
        change = np.flatnonzero((np.diff(npad) != 0) | (np.diff(kpad) != 0)) + 1
        starts = np.concatenate(([0], change)).astype(np.int64)
        ends = np.concatenate((change, [count])).astype(np.int64)
        self.runs = [(int(s), int(e), int(kpad[s]), int(npad[s])) for s, e in zip(starts, ends)]
        self.kpad_max = int(kpad.max())
        self.npad_max = int(npad.max())
        tiles = {'ao': ((kpad + 3) // 4) * ((npad + 31) // 32),
                 'ao32': ((kpad + 31) // 32) * ((npad + 31) // 32),
                 'sq': ((npad + 7) // 8) * ((npad + 31) // 32),
                 'pt': (kpad + 3) // 4,
                 'fn': (npad + 127) // 128}
        i32 = np.int32
        self.arrays = {'leaves': cp.asarray(leaves.astype(i32)), 'kpad': cp.asarray(kpad.astype(i32)),
                       'npad': cp.asarray(npad.astype(i32)), 'off': cp.asarray(off[:-1]),
                       'offnn': cp.asarray(offnn[:-1])}
        self.ntiles = {}
        for name, per_leaf in tiles.items():
            ptr = np.zeros(count + 1, dtype=np.int64)
            ptr[1:] = np.cumsum(per_leaf)
            self.ntiles[name] = int(ptr[-1])
            self.arrays[name + '_ptr'] = cp.asarray(ptr[:-1].astype(i32))
            self.arrays[name + '_leaf'] = cp.asarray(np.repeat(np.arange(count, dtype=i32), per_leaf))
        self.nb = {key: _nb(value) for key, value in self.arrays.items()}

    def tiles(self, name):
        """``(tile_leaf, tile_ptr)`` of the tile table ``name``."""
        return self.nb[name + '_leaf'], self.nb[name + '_ptr']

    def leaf_args(self, with_kpad=True):
        nb = self.nb
        if with_kpad:
            return nb['leaves'], nb['kpad'], nb['npad'], nb['off']
        return nb['leaves'], nb['npad'], nb['offnn']


def make_chunks(leaf_k, leaf_nbf, bytes_per_leaf, max_bytes=MAX_BATCH_BYTES, max_leaves=65535):
    """The chunks of :meth:`GPUPlanData.batches` for leaves of ``leaf_k`` points and ``leaf_nbf`` functions, and the
    bytes of the largest one. A chunk takes at most ``max_bytes`` and 30% of the free device memory."""
    free, _total = cp.cuda.runtime.memGetInfo()
    avail = free + cp.get_default_memory_pool().free_bytes()
    budget = max(64 * 1024 ** 2, min(max_bytes, int(0.3 * avail)))
    use = np.flatnonzero((leaf_nbf > 0) & (leaf_k > 0))
    npad = _ceil_to(leaf_nbf[use], ALIGN)
    kpad = _ceil_to(leaf_k[use], ALIGN)
    order = np.lexsort((use, kpad, npad))
    use, npad, kpad = use[order], npad[order], kpad[order]
    per_leaf = np.broadcast_to(np.asarray(bytes_per_leaf(kpad, npad), dtype=np.int64), use.shape)
    out = []
    start = 0
    total = use.shape[0]
    largest = 0
    while start < total:
        cum = np.cumsum(per_leaf[start:])
        stop = start + max(1, int(np.searchsorted(cum, budget, side='right')))
        stop = min(stop, start + max_leaves, total)
        out.append(Chunk(use[start:stop], kpad[start:stop], npad[start:stop]))
        largest = max(largest, int(cum[stop - start - 1]))
        start = stop
    return out, largest


MAX_GEMM_BATCH = 65535


def gemm_runs(chunk, transa, transb, mkn, a, a_comp, a_nd, a_off, b, b_comp, b_nd, b_off, c, c_nd, c_off, dtype):
    """One strided-batched GEMM per run of equal shape in ``chunk``: for every leaf, ``C = op(A) op(B)`` on the
    leaf's blocks of flat buffers. ``mkn(kpad, npad) -> (m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c)``
    gives the column-major shapes; ``x_comp`` is the first component used of a buffer with ``x_nd``
    components; ``x_off`` is ``'kn'`` or ``'nn'`` (which per-leaf offsets the buffer uses)."""
    isz = np.dtype(dtype).itemsize
    offs = {'kn': chunk.off_host, 'nn': chunk.offnn_host}
    for b0, b1, kpad, npad in chunk.runs:
        m, n, k, lda, ldb, ldc, sa, sb, sc = mkn(kpad, npad)
        unit = {'kn': kpad * npad, 'nn': npad * npad}
        for s in range(b0, b1, MAX_GEMM_BATCH):
            e = min(b1, s + MAX_GEMM_BATCH)
            pa = a.data.ptr + (a_nd * offs[a_off][s] + a_comp * unit[a_off]) * isz
            pb = b.data.ptr + (b_nd * offs[b_off][s] + b_comp * unit[b_off]) * isz
            pc = c.data.ptr + (c_nd * offs[c_off][s]) * isz
            gemm_strided_batched(transa, transb, m, n, k, pa, lda, sa, pb, ldb, sb, pc, ldc, sc, e - s, dtype)


def gpu_plan_data(plan, max_batch_bytes=None):
    """The (memoized) :class:`GPUPlanData` of ``plan`` on the current device."""
    data = getattr(plan, '_gpu_data', None)
    if data is None or not data.matches(plan) or (max_batch_bytes and data.max_batch_bytes != int(max_batch_bytes)):
        data = GPUPlanData(plan, max_batch_bytes=max_batch_bytes)
        plan._gpu_data = data
    return data


# ---------------------------------------------------------------------------------------------------
# The functional on the whole grid
# ---------------------------------------------------------------------------------------------------
def functional_on_grid(funcs, xc_family, rho, sigma, tau, need_energy=True):
    """Energy per particle and the derivatives of the summed functionals ``funcs`` (from
    ``eval_xc_2._xc_functionals``) at all points, as CuPy float64 arrays ``(e, vrho, vsigma, vtau)``
    (``None`` where the family does not need them). LibXC functionals are evaluated on the host."""
    ng = rho.shape[0]
    e = cp.zeros(ng) if need_energy else None
    vrho = cp.zeros(ng)
    vsigma = cp.zeros(ng) if xc_family >= 2 else None
    vtau = cp.zeros(ng) if xc_family == 4 else None
    rho_h = sigma_h = tau_h = None
    for kind, fn, fam in funcs:
        if kind == 'libxc':
            if rho_h is None:
                rho_h = cp.asnumpy(rho)
                sigma_h = cp.asnumpy(sigma) if sigma is not None else None
                tau_h = cp.asnumpy(tau) if tau is not None else None
            inp = {'rho': rho_h}
            if fam >= 2:
                inp['sigma'] = sigma_h
            if fam == 4:
                inp['tau'] = tau_h
            ret = fn.compute(inp)
            if need_energy:
                e += cp.asarray(ret['zk'].ravel())
            vrho += cp.asarray(ret['vrho'].ravel())
            if fam >= 2:
                vsigma += cp.asarray(ret['vsigma'].ravel())
            if fam == 4:
                vtau += cp.asarray(ret['vtau'].ravel())
        else:
            if fam == 4:
                ret = XC.func_compute(fn, rho, sigma=sigma, tau=tau, use_gpu=True)
            elif fam == 2:
                ret = XC.func_compute(fn, rho, sigma=sigma, use_gpu=True)
            else:
                ret = XC.func_compute(fn, rho, use_gpu=True)
            if need_energy:
                e += ret[0]
            vrho += ret[1]
            if fam >= 2:
                vsigma += ret[2]
            if fam == 4:
                vtau += ret[3]
    return e, vrho, vsigma, vtau


if cp is not None:
    _finite_or_zero = cp.ElementwiseKernel('float64 x', 'float64 y', 'y = isfinite(x) ? x : 0.0',
                                           'pyfock_xc4_finite_or_zero')
    _factors_lda = cp.ElementwiseKernel(
        'float64 w, float64 vrho', 'T f0',
        'double a = 0.5 * w * vrho; f0 = isfinite(a) ? (T)a : (T)0;', 'pyfock_xc4_factors_lda')
    _factors_gga = cp.ElementwiseKernel(
        'float64 w, float64 vrho, float64 vsigma, float64 gx, float64 gy, float64 gz',
        'T f0, T fx, T fy, T fz',
        '''double a = 0.5 * w * vrho; double s = 2.0 * w * vsigma;
           if (!isfinite(a)) a = 0.0; if (!isfinite(s)) s = 0.0;
           f0 = (T)a; fx = (T)(s * gx); fy = (T)(s * gy); fz = (T)(s * gz);''',
        'pyfock_xc4_factors_gga')
    _factor_tau = cp.ElementwiseKernel(
        'float64 w, float64 vtau', 'T gt', 'double a = 0.25 * w * vtau; gt = isfinite(a) ? (T)a : (T)0;',
        'pyfock_xc4_factor_tau')
else:                                   # pragma: no cover - CPU-only install
    # the names exist (other modules import them) but are never called without CuPy
    _finite_or_zero = _factors_lda = _factors_gga = _factor_tau = None


# ---------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------
def _energy_key(fam, dtype):
    """Memo key of the chunks of the energy evaluation: the family and the precision (a single-precision chunk
    holds twice the leaves of a double-precision one)."""
    return ('energy', fam, np.dtype(dtype).itemsize)


def _work_bytes_energy(fam, itemsize=8):
    """Device bytes per leaf of the energy evaluation in the precision of ``itemsize``: the basis functions of
    the chunk live through both passes, beside ``Ds``, ``F`` (and ``H``) in pass 1 and ``Bm``, ``M`` in
    pass 2."""
    nd1 = 1 if fam == 1 else 4
    nda = 4 if fam == 4 else 1

    def per_leaf(kpad, npad):
        kn = kpad * npad
        pass1 = kn + npad * npad + (3 * kn if fam == 4 else 0)
        pass2 = nda * kn + npad * npad
        return itemsize * (nd1 * kn + np.maximum(pass1, pass2))
    return per_leaf


def resolve_plan(basis, coords, weights, plan, ncores, leaf_size, xc_bf_screen):
    """The plan to use: ``plan``, or the memoized/new plan of the host copy of the grid; checked against the
    basis and the grid size."""
    if plan is None:
        coords_h = coords.get() if hasattr(coords, 'get') else np.asarray(coords)
        weights_h = weights.get() if hasattr(weights, 'get') else np.asarray(weights)
        plan = _get_plan(basis, coords_h, weights_h, max(1, int(ncores)), leaf_size, 16, xc_bf_screen)
    if plan.nbf != basis.bfs_nao:
        raise ValueError('The plan was built for a different basis.')
    if plan.ngrids != int(coords.shape[0]):
        raise ValueError('The plan was built for a different grid.')
    return plan


class _Timer:
    """``mark(name, t0)``: with ``enabled``, synchronize the stream and add the time since ``t0`` to
    ``timings[name]``; returns the current time either way."""

    def __init__(self, stream, enabled):
        self.stream = stream
        self.enabled = enabled
        self.timings = {}

    def __call__(self, name, t0):
        if self.enabled:
            self.stream.synchronize()
            self.timings[name] = self.timings.get(name, 0.0) + timer() - t0
        return timer()


def density_pass(gp, D, dtype, fam, nb_stream, mark, use_cache=False):
    """Pass 1: density (``fam >= 2``: and its gradient, ``fam = 4``: and tau) at every point of the plan, as
    double-precision CuPy arrays in plan order ``(rho, grad[3, N], tau)``; the basis functions and the
    density-matrix blocks in ``dtype``. With ``use_cache`` the basis functions are taken from the AO cache of
    the plan data, which is built here (replacing a cache of another precision) when it does not hold them."""
    dtype = np.dtype(dtype)
    ng = gp.plan.ngrids
    nb = gp.nb
    fused = FUSED_DENSITY and fam == 2 and not use_cache
    nd1 = 1 if (fam == 1 or fused) else 4
    ao_args = gp.ao_args(dtype)
    gather = K.gather_dmat_kernel[dtype]
    density = K.density_kernel[(dtype, fam)]
    density_fused = K.density_fused_kernel[dtype]
    nbD = _nb(D)
    rho = cp.zeros(ng)
    grad = cp.zeros((3, ng)) if fam >= 2 else cp.zeros((3, 1))
    tau = cp.zeros(ng) if fam == 4 else cp.zeros(1)
    nb_rho, nb_grad, nb_tau = _nb(rho), _nb(grad), _nb(tau)
    dummy_h = cp.zeros(1, dtype=dtype)
    key = _energy_key(fam, dtype)
    chunks = gp.batches(_work_bytes_energy(fam, dtype.itemsize), key)
    cached = gp.cached_ao(key, nd1, dtype) if use_cache else None
    building = use_cache and cached is None
    if building:
        gp.release_ao_cache()           # a cache of the other precision gives its memory to this one
        new_cache = []
    gp.reserve(key)
    for ich, ch in enumerate(chunks):
        t0 = timer()
        if cached is not None:
            ao = cached[ich]
        else:
            ao = cp.empty(nd1 * ch.total_kn, dtype=dtype)
            gp.eval_ao(ch, dtype, nd1, ao, nb_stream)
            if building:
                new_cache.append(ao)
        nb_ao = _nb(ao)
        Ds = cp.empty(ch.total_nn, dtype=dtype)
        gather[ch.ntiles['sq'], K.SQ_TILE, nb_stream](nbD, *ch.tiles('sq'), *ch.leaf_args(False), nb['leaf_bf_ptr'],
                                                      nb['leaf_bf'], nb['leaf_nbf'], _nb(Ds))
        t0 = mark('pass1_ao_gather', t0)
        F = cp.empty(ch.total_kn, dtype=dtype)
        # column-major F^T (npad x kpad) = Ds (npad x npad) chi^T (npad x kpad)
        gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, kp * n_),
                  Ds, 0, 1, 'nn', ao, 0, nd1, 'kn', F, 1, 'kn', dtype)
        H = dummy_h
        if fam == 4:
            H = cp.empty(3 * ch.total_kn, dtype=dtype)
            gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, 3 * kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, 3 * kp * n_),
                      Ds, 0, 1, 'nn', ao, 1, nd1, 'kn', H, 3, 'kn', dtype)
        t0 = mark('pass1_gemm', t0)
        if fused:
            density_fused[ch.ntiles['pt'], 32 * K.PT_TILE, nb_stream](_nb(F), *gp.coord_args(), *ch.tiles('pt'),
                                                                      *ch.leaf_args(), *ao_args, nb_rho, nb_grad)
        else:
            density[ch.ntiles['pt'], 32 * K.PT_TILE, nb_stream](_nb(F), nb_ao, _nb(H), *ch.tiles('pt'),
                                                                *ch.leaf_args(), nb['leaf_lo'], nb['leaf_k'],
                                                                nb['leaf_nbf'], nd1, fam, nb_rho, nb_grad, nb_tau)
        t0 = mark('pass1_density', t0)
        del ao, Ds, F, H
    if building:
        gp.ao_cache = {'key': key, 'nd': nd1, 'dtype': dtype, 'buffers': new_cache}
    return rho, grad, tau


def functional_pass(funcs, fam, rho, grad, tau, need_energy=True):
    """The functional on the whole grid from the outputs of :func:`density_pass`: ``(e, vrho, vsigma, vtau)``
    (``rho`` is floored at a tiny positive value; the callers zero non-finite outputs)."""
    rho_f = cp.maximum(rho, _RHO_MIN)
    sigma = None
    if fam >= 2:
        sigma = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]
    return functional_on_grid(funcs, fam, rho_f, sigma, tau if fam == 4 else None, need_energy=need_energy)


def eval_xc_4_cupy(basis, dmat, weights, coords, funcid=[1, 7], use_libxc=False, spin=0, plan=None, ncores=1,
                   precision=None, debug=False, print_nelec=True, leaf_size=256, xc_bf_screen=True, cp_stream=None,
                   max_batch_bytes=None, return_numpy=False, timings=None, ao_cache=False, grid_functional=None,
                   **ignored):
    """
    Exchange-correlation energy and potential matrix on the GPU, algorithm 4 (see the module documentation).

    Parameters
    ----------
    basis : Basis
    dmat : (nbf, nbf) array
        Density matrix in the Cartesian AO basis (host or device).
    weights, coords : arrays
        The grid (host or device). The plan holds its own copy in its order.
    funcid : list of int
        Functional IDs (an exchange-correlation pair or a single ID such as a global hybrid, whose
        semilocal part is evaluated here).
    use_libxc : bool
        Evaluate the functionals with pylibxc (on the host).
    plan : XCPlan, optional
        The plan of this grid (``Integrals.eval_xc_3_module.build_xc_plan``), built on the CPU; built (on
        ``ncores`` threads) and memoized when not given.
    precision : numpy/cupy float dtype, optional
        ``float64`` (default) or ``float32`` (dynamic precision of the SCF; see the module documentation).
    cp_stream : cupy.cuda.Stream, optional
        Stream to work on (default: the current one).
    max_batch_bytes : int, optional
        Cap on the work arrays of one batch (default ``MAX_BATCH_BYTES``).
    return_numpy : bool
        Return the potential matrix as a NumPy array.
    timings : dict, optional
        Filled with the wall time of every phase (the stream is synchronized after each, as with ``debug``).
    ao_cache : bool
        Keep the basis functions (values, and gradients for a GGA or meta-GGA) on the device between calls
        with the same plan and precision (``DFT.save_ao_values``): the first call stores them, later calls skip
        their evaluation (pass 2 reuses those of pass 1 in any case). A cache of the other precision is
        replaced (once, when the dynamic precision of the SCF switches); without room on the device the
        functions are recomputed.
        ``plan._gpu_data.release_ao_cache()`` frees it.
    grid_functional : callable, optional
        In place of ``funcid``: ``(rho, sigma) -> (exc, vrho, vsigma)`` on the whole grid in the order of the plan
        (double-precision CuPy arrays), for a functional that is not pointwise.

    Other keyword arguments of the other XC drivers (``blocksize``, ``list_nonzero_indices``, ...) are
    accepted and ignored.

    Returns
    -------
    efunc : float
    v : (nbf, nbf) cupy.ndarray (float64)
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_4_cupy.')
    if spin != 0:
        raise NotImplementedError('eval_xc_4_cupy: only spin-unpolarized densities are supported.')
    t_start = timer()
    dtype = np.dtype(np.float64 if precision is None else precision)
    if dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError('precision must be float64 or float32.')
    funcs, fam = _xc_functionals(funcid, use_libxc) if grid_functional is None else (None, 2)
    plan = resolve_plan(basis, coords, weights, plan, ncores, leaf_size, xc_bf_screen)
    nbf = plan.nbf
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug or timings is not None)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D = cp.ascontiguousarray(cp.asarray(dmat).astype(dtype, copy=False))
        if D.shape != (nbf, nbf):
            raise ValueError('dmat has the wrong shape.')
        key = _energy_key(fam, dtype)
        nd1 = 1 if fam == 1 else 4          # components of the basis functions: values (and gradients)
        nda = 4 if fam == 4 else 1          # components contracted with the functional's derivatives in pass 2
        chunks = gp.batches(_work_bytes_energy(fam, dtype.itemsize), key)
        use_cache = bool(ao_cache)
        if use_cache and gp.cached_ao(key, nd1, dtype) is None and not gp.ao_cache_fits(key, nd1, dtype):
            if (key, dtype.name) not in gp._ao_cache_refused:
                gp._ao_cache_refused.add((key, dtype.name))
                print('The AO cache (' + str(round(gp.ao_cache_bytes(key, nd1, dtype) / 1e9, 2)) + ' GB in '
                      + dtype.name + ') does not fit on the device: the basis functions are recomputed.',
                      flush=True)
            gp.release_ao_cache()           # a cache of the other precision would only hold memory from now on
            use_cache = False
        cached = gp.cached_ao(key, nd1, dtype) if use_cache else None
        building = use_cache and cached is None
        if building:
            gp.release_ao_cache()           # a cache of the other precision gives its memory to this one
            new_cache = []
        gp.reserve(key)
        nb = gp.nb
        gather = K.gather_dmat_kernel[dtype]
        density = K.density_kernel[(dtype, fam)]
        bm_kernel = K.bm_from_ao_kernel[(dtype, fam)]
        nbD = _nb(D)
        dummy_h = cp.zeros(1, dtype=dtype)
        Vu = cp.zeros((nbf, nbf))
        nb_V = _nb(Vu)
        exc_parts = []
        nelec_parts = []
        t0 = mark('setup', t_start)
        if grid_functional is not None:
            rho_g, grad_g, _ = density_pass(gp, D, dtype, fam, nb_stream, mark, use_cache=use_cache)
            if use_cache:
                cached, building = gp.cached_ao(key, nd1, dtype), False
            t0 = timer()
            sigma_g = grad_g[0] * grad_g[0] + grad_g[1] * grad_g[1] + grad_g[2] * grad_g[2]
            e_g, vrho_g, vsigma_g = grid_functional(rho_g, sigma_g)
            t0 = mark('functional', t0)
        for ich, ch in enumerate(chunks):
            t0 = timer()
            pts = gp.chunk_points(ch)
            lo_local = ch.nb['leaf_lo_local']
            # ---- pass 1: the basis functions of the chunk (kept for pass 2), F = chi D, the density
            if cached is not None:
                ao = cached[ich]
            else:
                ao = cp.empty(nd1 * ch.total_kn, dtype=dtype)
                gp.eval_ao(ch, dtype, nd1, ao, nb_stream)
                if building:
                    new_cache.append(ao)
            nb_ao = _nb(ao)
            if grid_functional is None:
                Ds = cp.empty(ch.total_nn, dtype=dtype)
                gather[ch.ntiles['sq'], K.SQ_TILE, nb_stream](nbD, *ch.tiles('sq'), *ch.leaf_args(False),
                                                              nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], _nb(Ds))
                t0 = mark('pass1_ao_gather', t0)
                F = cp.empty(ch.total_kn, dtype=dtype)
                # column-major F^T (npad x kpad) = Ds (npad x npad) chi^T (npad x kpad)
                gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, kp * n_),
                          Ds, 0, 1, 'nn', ao, 0, nd1, 'kn', F, 1, 'kn', dtype)
                H = dummy_h
                if fam == 4:
                    H = cp.empty(3 * ch.total_kn, dtype=dtype)
                    gemm_runs(ch, 'N', 'N',
                              lambda kp, n_: (n_, 3 * kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, 3 * kp * n_),
                              Ds, 0, 1, 'nn', ao, 1, nd1, 'kn', H, 3, 'kn', dtype)
                t0 = mark('pass1_gemm', t0)
                n_c = pts['n']
                rho = cp.zeros(n_c)
                grad = cp.zeros((3, n_c)) if fam >= 2 else cp.zeros((3, 1))
                tau = cp.zeros(n_c) if fam == 4 else cp.zeros(1)
                density[ch.ntiles['pt'], 32 * K.PT_TILE, nb_stream](_nb(F), nb_ao, _nb(H), *ch.tiles('pt'),
                                                                    *ch.leaf_args(), lo_local, nb['leaf_k'],
                                                                    nb['leaf_nbf'], nd1, fam, _nb(rho), _nb(grad),
                                                                    _nb(tau))
                del Ds, F, H
                t0 = mark('pass1_density', t0)
                # ---- the functional at the points of the chunk (it is pointwise)
                e, vrho, vsigma, vtau = functional_pass(funcs, fam, rho, grad, tau)
            else:
                index = pts['index']
                n_c = pts['n']
                rho, grad, tau = rho_g[index], grad_g[:, index], None
                e, vrho, vsigma, vtau = e_g[index], vrho_g[index], vsigma_g[index], None
            w = pts['weights']
            den = w * rho
            exc_parts.append(cp.dot(den, _finite_or_zero(e)))
            nelec_parts.append(cp.sum(den))
            fac = cp.zeros((5, n_c), dtype=dtype)
            if fam == 1:
                _factors_lda(w, vrho, fac[0])
            else:
                _factors_gga(w, vrho, vsigma, grad[0], grad[1], grad[2], fac[0], fac[1], fac[2], fac[3])
            if fam == 4:
                _factor_tau(w, vtau, fac[4])
            del e, vrho, vsigma, vtau, rho, grad, tau, den
            t0 = mark('functional', t0)
            # ---- pass 2: Bm from the basis functions of pass 1, M = chi^T Bm, its upper triangle into V
            Bm = cp.empty(nda * ch.total_kn, dtype=dtype)
            bm_kernel[ch.ntiles['ao'], K.AO_TILE, nb_stream](nb_ao, *ch.tiles('ao'), *ch.leaf_args(), lo_local,
                                                             nb['leaf_k'], nb['leaf_nbf'], nd1, fam, nda, _nb(fac),
                                                             _nb(Bm))
            t0 = mark('pass2_bm', t0)
            M = cp.empty(ch.total_nn, dtype=dtype)
            # column-major M^T (npad x npad) = Bm^T (npad x nda kpad) (chi^T)^T: the first nda components of chi
            gemm_runs(ch, 'N', 'T',
                      lambda kp, n_: (n_, n_, nda * kp, n_, n_, n_, nda * kp * n_, nd1 * kp * n_, n_ * n_),
                      Bm, 0, nda, 'kn', ao, 0, nd1, 'kn', M, 1, 'nn', dtype)
            t0 = mark('pass2_gemm', t0)
            K.scatter_upper_kernel[ch.ntiles['sq'], K.SQ_TILE, nb_stream](_nb(M), *ch.tiles('sq'),
                                                                         *ch.leaf_args(False), nb['leaf_bf_ptr'],
                                                                         nb['leaf_bf'], nb['leaf_nbf'], nb_V)
            t0 = mark('pass2_scatter', t0)
            del ao, nb_ao, Bm, M, fac
        if building:
            gp.ao_cache = {'key': key, 'nd': nd1, 'dtype': dtype, 'buffers': new_cache}
        t0 = timer()
        V = Vu + Vu.T
        diag = cp.arange(nbf)
        V[diag, diag] -= Vu[diag, diag]
        del Vu
        exc = cp.sum(cp.stack(exc_parts)) if exc_parts else cp.zeros(())
        nelec = cp.sum(cp.stack(nelec_parts)) if nelec_parts else cp.zeros(())
        exc_h, nelec_h = (float(x) for x in cp.asnumpy(cp.stack((exc, nelec))))
        mark('assemble', t0)
    if print_nelec:
        print('Number of electrons: ', nelec_h)
    mark.timings['total'] = timer() - t_start
    mark.timings['batches'] = len(chunks)
    if timings is not None:
        timings.update(mark.timings)
    if debug:
        print('eval_xc_4_cupy timings (s):', {key: round(val, 4) for key, val in mark.timings.items()},
              '| ' + dtype.name)
    if return_numpy:
        return exc_h, cp.asnumpy(V)
    return exc_h, V
