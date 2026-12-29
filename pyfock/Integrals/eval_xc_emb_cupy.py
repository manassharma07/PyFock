"""
Grid terms of subsystem DFT (sDFT) and frozen-density embedding (FDE) on the GPU.

The device counterpart of :mod:`pyfock.Integrals.eval_xc_emb` (which documents the terms), driven by the
same plan (:class:`~pyfock.Integrals.eval_xc_3.XCPlan`: k-d tree leaves of the grid with their shell
lists, built on the host) and the device machinery of the GPU algorithm 4
(:mod:`pyfock.Integrals.eval_xc_4_cupy`: the device copy of the plan, the leaves padded to ``kpad x npad``
and cut into chunks, the shell-warp kernel for the basis functions). Two drivers:

:func:`eval_subsystems_cupy`
    All subsystems of sDFT in the monomolecular expansion at once (block-diagonal density matrix, flat
    block layout of :class:`pyfock.Integrals.eval_xc_emb.SubsystemGrid`). Per chunk of leaves: the basis
    functions of the leaves (values, and gradients for a GGA or meta-GGA, function-major); one thread per
    point forms the density of every subsystem whose functions reach the point's leaf from that
    subsystem's block (``sum_I n_I^2`` operations per point, not ``(sum_I n_I)^2``: a leaf of a water
    cluster carries ~150 functions of ~30 subsystems, most of them one or two) and their sum; the
    functionals of the total density are evaluated once per point, those of a subsystem's own density at
    its *pairs* (subsystem, point) where that density matters; the potential of every subsystem is
    contracted with its own functions only, element by element of its blocks, and added to its block. The
    kernels are in :mod:`pyfock.Integrals.eval_xc_emb_cuda_kernels`; docs/developers/fde_sdft.md, section 8.

:func:`eval_embedded_cupy`
    One active density, given by a density matrix, embedded in a frozen background density stored on the
    grid (FDE, the supermolecular expansion of sDFT): the passes of algorithm 4 (gathered density-matrix
    blocks, batched GEMMs) with the background added to the density before the functionals.

Every quantity is in double precision unless ``precision=cupy.float32`` is asked for (the basis
functions, the density-matrix blocks and the products in single precision, as the dynamic precision of
the GPU SCF does; the functionals, the energies and the accumulated potential stay double). The potential
blocks are accumulated with atomic additions, so their last bits may vary between runs.

The functionals are the native ones: the xc functionals through their CuPy implementations
(:func:`pyfock.XC.func_compute`), the kinetic-energy functionals through CUDA device functions
(:mod:`pyfock.XC.kinetic_cuda`).
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from pyfock import XC
from pyfock.XC.kinetic_cuda import KEDFTables
from .eval_xc_3_helpers import _expand_shells_to_bf_parallel
import importlib
X4 = importlib.import_module('pyfock.Integrals.eval_xc_4_cupy')   # the module (the package binds the function to this name)
from . import eval_xc_4_cuda_kernels as K4
from . import eval_xc_emb_cuda_kernels as KE

__all__ = ['GPUFunctionals', 'compact_plan', 'SubsystemGridGPU', 'subsystem_density_cupy', 'eval_subsystems_cupy',
           'BackgroundGPU', 'density_on_grid_cupy', 'make_background_cupy', 'zero_background_cupy',
           'eval_embedded_cupy']

RHO_CUT = 1.0e-13
"""As on the CPU (:data:`pyfock.Integrals.eval_xc_emb_helpers.RHO_CUT`): the functionals of the total
density are used where it exceeds this value."""

_RHO_FLOOR = 1.0e-30


MIN_BATCH_BYTES = 64 * 1024 ** 2
"""Smallest cap of the work arrays of one chunk of the grid."""
MAX_OOM_RETRIES = 8
"""Number of times :func:`eval_subsystems_cupy` halves the chunks after running out of device memory."""


def _nb(a):
    return cuda.as_cuda_array(a, sync=False)


def _fast_sum(x):
    """Sum of all elements of a CuPy array as a 0-d device array, reduced along an axis first (a reduction of
    a whole array to a scalar runs in a single thread block without CUB)."""
    x = x.ravel()
    n = x.shape[0]
    if n <= 65536:
        return x.sum()
    rows = -(-n // 1024)
    pad = rows * 1024 - n
    if pad:
        x = cp.concatenate((x, cp.zeros(pad, dtype=x.dtype)))
    return x.reshape(rows, 1024).sum(axis=1).sum()


# ---------------------------------------------------------------------------------------------------
# Functionals
# ---------------------------------------------------------------------------------------------------
def _components(fids, coefs):
    """(coefficient, LibXC ID, family) of every component of a native functional table."""
    return [(float(c), int(f), int(XC.get_semilocal_family(int(f)))) for f, c in zip(fids, coefs)]


def xc_on_points(comps, rho, sigma=None, tau=None, need_energy=True):
    """Energy per particle and derivatives ``(e, vrho, vsigma, vtau)`` (CuPy float64; ``None`` where the
    family does not need them) of the coefficient-weighted sum of native functionals ``comps`` (from
    :func:`_components`) at the points ``rho`` (floored at a tiny positive value by the caller)."""
    n = rho.shape[0]
    fam = max(c[2] for c in comps)
    e = cp.zeros(n) if need_energy else None
    vrho = cp.zeros(n)
    vsigma = cp.zeros(n) if fam >= 2 else None
    vtau = cp.zeros(n) if fam == 4 else None
    for coef, fid, ffam in comps:
        if ffam == 4:
            ret = XC.func_compute(fid, rho, sigma=sigma, tau=tau, use_gpu=True)
        elif ffam == 2:
            ret = XC.func_compute(fid, rho, sigma=sigma, use_gpu=True)
        else:
            ret = XC.func_compute(fid, rho, use_gpu=True)
        if need_energy:
            e += coef * ret[0]
        vrho += coef * ret[1]
        if ffam >= 2:
            vsigma += coef * ret[2]
        if ffam == 4:
            vtau += coef * ret[3]
    return e, vrho, vsigma, vtau


class GPUFunctionals:
    """The functionals of an :class:`~pyfock.Integrals.eval_xc_emb.EmbeddingFunctionals` for the GPU: the
    components of the subsystem (``comps_s``) and non-additive (``comps_n``) xc functionals and the device
    tables of the kinetic functional (``kedf``). Memoized on the CPU object (``gpu_functionals``)."""

    def __init__(self, funcs):
        self.funcs = funcs
        self.comps_s = _components(funcs.fids_s, funcs.coefs_s)
        self.comps_n = _components(funcs.fids_n, funcs.coefs_n)
        self.kedf = KEDFTables(funcs.forms_k, funcs.params_k, funcs.coefs_k, funcs.nk)
        self.same_xc = bool(funcs.same_xc)
        self.nd = int(funcs.nd)
        self.fam_s = int(funcs.fam_s)
        self.nk = int(funcs.nk)
        # family of the density pass: 4 also forms tau (meta-GGA subsystem functional), 2 the gradient
        self.fam = 4 if self.fam_s == 4 else (2 if self.nd == 4 else 1)


def gpu_functionals(funcs):
    g = getattr(funcs, '_gpu', None)
    if g is None:
        g = GPUFunctionals(funcs)
        funcs._gpu = g
    return g


def _kedf_on_points(tab, rho, sigma):
    """Kinetic functional of the tables ``tab`` at the points (``(e, vrho, vsigma)``, zero at densities at or
    below :data:`pyfock.XC.kinetic.RHO_MIN`)."""
    from pyfock.XC.kinetic_cuda import _kedf_kernel
    n = rho.shape[0]
    e = cp.empty(n)
    vr = cp.empty(n)
    vs = cp.empty(n)
    if n:
        stream = cuda.external_stream(cp.cuda.get_current_stream().ptr)
        _kedf_kernel[(n + 127) // 128, 128, stream](*tab.nb, _nb(rho), _nb(sigma), _nb(e), _nb(vr), _nb(vs))
    return e, vr, vs


def _total_terms(gf, comps, fam_t, w, rho_t, grad_t):
    """Functionals of the total density at the points of a chunk, as the CPU's ``_fields_total``: ``vr_t``,
    ``vs_t`` (the xc functional ``comps`` plus the kinetic functional; zero where ``rho_t <= RHO_CUT``) and the
    energies ``(E_xc, T)`` as 0-d device arrays."""
    mask = rho_t > RHO_CUT
    rho_f = cp.maximum(rho_t, _RHO_FLOOR)
    sigma = None
    if fam_t >= 2 or gf.nd == 4:
        sigma = grad_t[0] * grad_t[0] + grad_t[1] * grad_t[1] + grad_t[2] * grad_t[2]
    e, vr, vs, _ = xc_on_points(comps, rho_f, sigma=sigma)
    wr = cp.where(mask, w * rho_t, 0.0)
    exc = _fast_sum(cp.where(mask, wr * e, 0.0))
    vr_t = cp.where(mask, vr, 0.0)
    vs_t = cp.where(mask, vs, 0.0) if vs is not None else cp.zeros_like(rho_t)
    ekin = cp.zeros(())
    if gf.nk > 0:
        sig_k = sigma if sigma is not None else cp.zeros_like(rho_t)
        ek, vrk, vsk = _kedf_on_points(gf.kedf, rho_t, sig_k)
        ekin = _fast_sum(cp.where(mask, wr * ek, 0.0))
        vr_t += cp.where(mask, vrk, 0.0)
        vs_t += cp.where(mask, vsk, 0.0)
    return vr_t, vs_t, exc, ekin


# ---------------------------------------------------------------------------------------------------
# Dropping points of a plan
# ---------------------------------------------------------------------------------------------------
def compact_plan(plan, keep_plan):
    """
    Drop the points of ``plan`` (an :class:`~pyfock.Integrals.eval_xc_3.XCPlan`) where ``keep_plan`` (plan order)
    is False, in place: the leaves keep their shell lists (a superset of the shells that reach the remaining
    points; the functions of the others are zero there, so the results are those of a plan built anew on the
    remaining points) and the macro blocks stay as they are. The device copy of the plan (``plan._gpu_data``,
    :class:`pyfock.Integrals.eval_xc_4_cupy.GPUPlanData`) is compacted on the device. This replaces the second
    partition of the grid after it has been pruned by the starting density (a k-d tree on the host and its
    upload). Returns the mask in the order of the original grid (for ``Grids.prune_by_mask``).
    """
    keep_plan = np.ascontiguousarray(keep_plan, dtype=np.bool_)
    ng = int(plan.ngrids)
    if keep_plan.shape[0] != ng:
        raise ValueError('keep_plan must have one entry per point of the plan.')
    keep_grid = np.zeros(ng, dtype=np.bool_)
    keep_grid[plan.perm] = keep_plan
    new_index = np.cumsum(keep_grid) - 1
    before = np.zeros(ng + 1, dtype=np.int64)
    before[1:] = np.cumsum(keep_plan)
    dt = plan.leaf_lo.dtype
    plan.leaf_lo = before[plan.leaf_lo].astype(dt)
    plan.leaf_hi = before[plan.leaf_hi].astype(dt)
    plan.coords = np.ascontiguousarray(plan.coords[keep_plan])
    plan.weights = np.ascontiguousarray(plan.weights[keep_plan])
    plan.perm = np.ascontiguousarray(new_index[plan.perm[keep_plan]].astype(plan.perm.dtype))
    plan.ngrids = int(before[-1])
    k = (plan.leaf_hi - plan.leaf_lo).astype(np.int64)
    plan.max_k = int(k.max()) if plan.nleaf > 0 else 0
    if plan.nleaf > 0:
        n = plan.leaf_nbf.astype(np.float64)
        kf = k.astype(np.float64)
        plan._macro_gemm = np.add.reduceat(4.0 * kf * n * n, plan.macro_leaf_lo)
        plan._macro_lin = np.add.reduceat(kf * n, plan.macro_leaf_lo)
    grid_coords = np.empty_like(plan.coords)
    grid_coords[plan.perm] = plan.coords
    grid_weights = np.empty_like(plan.weights)
    grid_weights[plan.perm] = plan.weights
    plan._sample_coords = grid_coords[::997].copy()
    plan._sample_weights = grid_weights[::991].copy()
    plan._bins = {}
    plan._ws = {}
    plan.cache = None
    for attr in ('_emb_cache', '_ws_emb'):
        if hasattr(plan, attr):
            delattr(plan, attr)
    gp = getattr(plan, '_gpu_data', None)
    if gp is not None:
        keep_d = cp.asarray(keep_plan)
        gp.coords = cp.ascontiguousarray(gp.coords[keep_d])
        gp.weights = cp.ascontiguousarray(gp.weights[keep_d])
        d = gp.arrays
        d['rel_pts'] = cp.ascontiguousarray(d['rel_pts'][keep_d])   # the leaves keep their centres
        d['leaf_lo'] = cp.asarray(plan.leaf_lo.astype(np.int32))
        d['leaf_k'] = cp.asarray(k.astype(np.int32))
        gp.leaf_k_host = k
        gp.leaf_lo_host = np.asarray(plan.leaf_lo, dtype=np.int64)
        gp.nb = {key: _nb(v) for key, v in d.items()}
        gp.nb['coords'] = _nb(gp.coords)
        gp._batches = {}
        gp._chunk_bytes = {}
        gp.ao_cache = None
    return keep_grid


# ---------------------------------------------------------------------------------------------------
# Subsystem DFT
# ---------------------------------------------------------------------------------------------------
class _SubChunk:
    """A chunk of leaves (:class:`pyfock.Integrals.eval_xc_4_cupy.Chunk`) with its entries: the segments of
    its leaves in chunk order (``ent_ptr[b]:ent_ptr[b + 1]`` for chunk leaf ``b``), their subsystem, first
    column, number of functions, chunk leaf, the offset of their pairs and the running count of the elements
    of their potential blocks (``ent_elem``)."""

    def __init__(self, ch, seg_ptr, seg_sub, seg_c0, seg_n, leaf_k):
        self.ch = ch
        leaves = ch.leaves_host
        cnt = seg_ptr[leaves + 1] - seg_ptr[leaves]
        ent_ptr = np.zeros(leaves.shape[0] + 1, dtype=np.int64)
        ent_ptr[1:] = np.cumsum(cnt)
        nent = int(ent_ptr[-1])
        seg = np.repeat(seg_ptr[leaves], cnt) + (np.arange(nent) - np.repeat(ent_ptr[:-1], cnt))
        ent_b = np.repeat(np.arange(leaves.shape[0], dtype=np.int64), cnt)
        k = leaf_k[leaves][ent_b] if nent else np.zeros(0, dtype=np.int64)
        poff = np.zeros(nent + 1, dtype=np.int64)
        poff[1:] = np.cumsum(k)
        self.nent = nent
        self.npairs = int(poff[-1])
        n = seg_n[seg]
        elem = np.zeros(nent + 1, dtype=np.int64)
        elem[1:] = np.cumsum(n * n)
        self.nelem = int(elem[-1])
        self.ent_sub_host = seg_sub[seg]
        i32 = np.int32
        self.arrays = {'ent_ptr': cp.asarray(ent_ptr.astype(i32)), 'ent_sub': cp.asarray(seg_sub[seg].astype(i32)),
                       'ent_c0': cp.asarray(seg_c0[seg].astype(i32)), 'ent_n': cp.asarray(n.astype(i32)),
                       'ent_poff': cp.asarray(poff[:-1]), 'ent_b': cp.asarray(ent_b.astype(i32)),
                       'ent_elem': cp.asarray(elem)}
        self.nb = {key: _nb(v) for key, v in self.arrays.items()}


class SubsystemGridGPU:
    """
    What :func:`eval_subsystems_cupy` needs besides the plan: the subsystem of every shell, the layout of
    the density-matrix blocks (as :class:`pyfock.Integrals.eval_xc_emb.SubsystemGrid`: block ``I`` at
    ``sub_ptr[I]``, ``sub_n[I]**2`` elements, row-major), the segments of every leaf (runs of functions of
    one subsystem in the leaf's function list) and the local index of every function of a leaf within its
    subsystem, on the device; the chunks are made on demand per precision and number of components.

    Parameters
    ----------
    plan : XCPlan
        Partition of the grid for the basis of the whole system.
    shell_subsystem : (nshells,) int array
        Subsystem of every shell; the shells of a subsystem consecutive, the subsystems ascending.
    max_batch_bytes : int, optional
        Cap of the work arrays of one chunk (default: that of algorithm 4; the budget is also limited to 30 %
        of the free device memory).
    """

    def __init__(self, plan, shell_subsystem, max_batch_bytes=None):
        if cp is None:
            raise RuntimeError('CuPy is required for SubsystemGridGPU.')
        t0 = timer()
        sd = plan.shell
        sh_sub = np.ascontiguousarray(shell_subsystem, dtype=np.int64)
        if sh_sub.shape[0] != plan.nsh:
            raise ValueError('shell_subsystem must give one subsystem per shell of the basis.')
        if plan.nsh > 1 and np.any(np.diff(sh_sub) < 0):
            raise ValueError('The shells of every subsystem must be consecutive and the subsystems in ascending order.')
        self.plan = plan
        self.sh_sub = sh_sub
        self.nsub = int(sh_sub.max()) + 1 if plan.nsh > 0 else 0
        sh_nbf = sd['sh_nbf']
        self.sub_n = np.bincount(sh_sub, weights=sh_nbf, minlength=self.nsub).astype(np.int64)
        self.sub_bf0 = np.zeros(self.nsub, dtype=np.int64)
        self.sub_bf0[1:] = np.cumsum(self.sub_n)[:-1]
        self.sub_ptr = np.zeros(self.nsub + 1, dtype=np.int64)
        self.sub_ptr[1:] = np.cumsum(self.sub_n ** 2)
        self.size = int(self.sub_ptr[-1])
        """Length of the flat block arrays."""
        # function lists of the leaves (sorted, hence by subsystem) and their segments
        leaf_bf_ptr, leaf_bf = _expand_shells_to_bf_parallel(plan.leaf_sh_ptr, plan.leaf_sh, sd['sh_bf0'], sh_nbf)
        bf_sub = np.repeat(sh_sub, sh_nbf)
        q_sub = bf_sub[leaf_bf]
        col_loc = leaf_bf - self.sub_bf0[q_sub]
        nq = leaf_bf.shape[0]
        start = np.zeros(nq, dtype=bool)
        if nq:
            start[1:] = q_sub[1:] != q_sub[:-1]
            nonempty = np.flatnonzero(np.diff(leaf_bf_ptr) > 0)
            start[leaf_bf_ptr[nonempty]] = True
        seg_start = np.flatnonzero(start)
        seg_leaf = np.searchsorted(leaf_bf_ptr, seg_start, side='right') - 1
        self.seg_n = np.diff(np.append(seg_start, nq)).astype(np.int64)
        self.seg_c0 = (seg_start - leaf_bf_ptr[seg_leaf]).astype(np.int64)
        self.seg_sub = q_sub[seg_start].astype(np.int64)
        self.seg_ptr = np.searchsorted(seg_leaf, np.arange(plan.nleaf + 1)).astype(np.int64)
        self.nseg = int(seg_start.shape[0])
        self.leaf_k = (plan.leaf_hi - plan.leaf_lo).astype(np.int64)
        self.max_seg_n = int(self.seg_n.max()) if self.nseg else 0
        self.gp = X4.gpu_plan_data(plan)
        self.max_batch_bytes = int(max_batch_bytes or X4.MAX_BATCH_BYTES)
        self.device = {'col_loc': cp.asarray(col_loc.astype(np.int32)), 'sub_ptr': cp.asarray(self.sub_ptr),
                       'sub_n': cp.asarray(self.sub_n), 'leaf_lo': cp.asarray(plan.leaf_lo.astype(np.int32))}
        self.nb = {key: _nb(v) for key, v in self.device.items()}
        self._chunks = {}
        self._chunk_bytes = {}
        self.build_time = timer() - t0

    # ---- layout helpers (host) ----
    def pack(self, blocks):
        """Density-matrix blocks (one ``(n_I, n_I)`` array per subsystem) as a flat host array."""
        flat = np.empty(self.size)
        for I, D in enumerate(blocks):
            flat[self.sub_ptr[I]:self.sub_ptr[I + 1]] = np.asarray(D, dtype=np.float64).ravel()
        return flat

    def unpack(self, flat):
        return [flat[self.sub_ptr[I]:self.sub_ptr[I + 1]].reshape(self.sub_n[I], self.sub_n[I])
                for I in range(self.nsub)]

    def describe(self):
        plan = self.plan
        seg_per_leaf = self.nseg / max(1, int(np.count_nonzero(plan.leaf_nbf)))
        return ('Subsystem grid (GPU): ' + str(self.nsub) + ' subsystems on ' + str(plan.ngrids) + ' points in '
                + str(plan.nleaf) + ' leaves; basis functions per leaf: ' + str(int(np.round(plan.leaf_nbf.mean())))
                + ' on average from ' + format(seg_per_leaf, '.1f') + ' subsystems (at most '
                + str(self.max_seg_n) + ' functions of one subsystem on a leaf)')

    # ---- chunks ----
    def chunks(self, nd, itemsize, pairs=True, fam=2, whole=False, first=0):
        """The chunks of leaves for ``nd`` components of the basis functions in a precision of ``itemsize``
        bytes (memoized): the leaves with points and functions, in plan order (neighbours in space together),
        cut where the work arrays of a chunk reach the memory budget. ``whole``: for the matrix of the whole system
        (:mod:`pyfock.Integrals.eval_xc_whole_cupy`), with its two factors and leaf matrices; the leaves are sorted
        by their padded size and the ``first`` ones left out."""
        key = ('whole', int(nd), int(fam), int(first)) if whole else (int(nd), int(itemsize), bool(pairs), int(fam))
        if key in self._chunks:
            return self._chunks[key]
        plan = self.plan
        free, _total = cp.cuda.runtime.memGetInfo()
        avail = free + cp.get_default_memory_pool().free_bytes()
        budget = max(MIN_BATCH_BYTES, min(self.max_batch_bytes, int(0.3 * avail)))
        n = np.asarray(plan.leaf_nbf, dtype=np.int64)
        k = self.leaf_k
        use = np.flatnonzero((n > 0) & (k > 0))
        npad = X4._ceil_to(n[use], X4.ALIGN)
        kpad = X4._ceil_to(k[use], X4.ALIGN)
        if whole:                          # leaves of the same padded size together: one batched product for each size
            order = np.lexsort((use, kpad, npad))
            use, npad, kpad = use[order][first:], npad[order][first:], kpad[order][first:]
        nseg = (self.seg_ptr[use + 1] - self.seg_ptr[use]).astype(np.int64)
        # the basis functions and the factors applied to them (Bm), the pair arrays (densities 4-5, xc terms 5)
        # and the point arrays
        nda = 4 if fam == 4 else 1
        if whole:
            per_leaf = (itemsize * ((nd + 2 * nda) * kpad * npad + npad * npad) + (8 * 5 * nseg * k[use] if pairs else 0)
                        + 8 * 24 * k[use])
        else:
            per_leaf = (itemsize * (nd + (nda if pairs else 0)) * kpad * npad
                        + (8 * 11 * nseg * k[use] if pairs else 0) + 8 * 16 * k[use])
        out = []
        start = 0
        total = use.shape[0]
        largest = 0
        while start < total:
            cum = np.cumsum(per_leaf[start:])
            stop = start + max(1, int(np.searchsorted(cum, budget, side='right')))
            stop = min(stop, start + self.gp.max_leaves_per_batch, total)
            ch = X4.Chunk(use[start:stop], kpad[start:stop], npad[start:stop])
            out.append(_SubChunk(ch, self.seg_ptr, self.seg_sub, self.seg_c0, self.seg_n, self.leaf_k))
            largest = max(largest, int(cum[stop - start - 1]))
            start = stop
        self._chunks[key] = out
        self._chunk_bytes[key] = largest
        return out

    def reserve(self, key):
        """Release the cached free blocks of CuPy's pool when the largest chunk of ``key`` does not fit into the
        free device memory (see :meth:`pyfock.Integrals.eval_xc_4_cupy.GPUPlanData.reserve`)."""
        need = int(1.1 * self._chunk_bytes.get(key, 0)) + 64 * 1024 ** 2
        free, _total = cp.cuda.runtime.memGetInfo()
        if free < need:
            cp.get_default_memory_pool().free_all_blocks()

    def release(self):
        """Drop the memoized chunks (their device tables)."""
        self._chunks = {}
        self._chunk_bytes = {}

    def free(self):
        """Give up all arrays on the device, also those of the plan (points, function lists): no grid pass is possible
        afterwards, the layout of the blocks stays (:meth:`pack`, :meth:`unpack`)."""
        self.release()
        self.gp = None
        self.device = {}
        self.nb = {}
        self.plan._gpu_data = None

    def compact(self, keep_plan):
        """Drop the points of the plan where ``keep_plan`` (plan order) is False (:func:`compact_plan`; the
        segments of the leaves do not change). Returns the mask in the order of the original grid."""
        keep_grid = compact_plan(self.plan, keep_plan)
        self.leaf_k = (self.plan.leaf_hi - self.plan.leaf_lo).astype(np.int64)
        self.device['leaf_lo'] = cp.asarray(self.plan.leaf_lo.astype(np.int32))
        self.nb['leaf_lo'] = _nb(self.device['leaf_lo'])
        self.release()
        return keep_grid


def _eval_ao_fm(gp, ch, dtype, nd, out, nb_stream):
    """The basis functions of chunk ``ch`` (``nd`` components) in the function-major layout of
    :func:`pyfock.Integrals.eval_xc_emb_cuda_kernels._make_ao_fm_kernel`."""
    if not gp.shell_ao:
        raise NotImplementedError('The GPU embedding kernels need a basis whose contraction coefficients factorize '
                                  'over the functions of a shell (all standard basis sets do).')
    dtype = np.dtype(dtype)
    KE.ao_fm_kernel[(dtype, nd)][ch.ntiles['ao32'], 32 * K4.AO2_WARPS[dtype], nb_stream](
        *gp.coord_args(), *ch.tiles('ao32'), *ch.leaf_args(), *gp.ao_shell_args(dtype), _nb(out))


def _density_args(sg, sc, ao, nd, D, pt_lo, has_bg, rho_bg, grad_bg, rho_t, grad_t, rs, gs, ts):
    ch = sc.ch
    gnb = sg.gp.nb
    return (_nb(ao), nd, ch.nb['leaves'], ch.nb['kpad'], ch.nb['npad'], ch.nb['off'],
            gnb['leaf_k'], sg.nb['leaf_lo'], gnb['leaf_bf_ptr'], sg.nb['col_loc'], sc.nb['ent_ptr'],
            sc.nb['ent_sub'], sc.nb['ent_c0'], sc.nb['ent_n'], sc.nb['ent_poff'], sg.nb['sub_ptr'], sg.nb['sub_n'],
            _nb(D), pt_lo, has_bg, rho_bg, grad_bg, _nb(rho_t), _nb(grad_t), _nb(rs), _nb(gs), _nb(ts))


def subsystem_density_cupy(sg, D_flat, precision=None, cp_stream=None):
    """
    Total density ``sum_I rho_I`` of the subsystem density-matrix blocks ``D_flat`` (host or device flat
    array) on the grid of ``sg`` in the order of the plan's points (a CuPy array); used to prune the grid.
    """
    dtype = np.dtype(np.float64 if precision is None else precision)
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = sg.gp
        D = cp.ascontiguousarray(cp.asarray(D_flat).astype(dtype, copy=False))
        rho = cp.zeros(sg.plan.ngrids)
        dummy = cp.zeros((3, 1))
        dummy1 = cp.zeros(1)
        dummy_t = cp.zeros(1, dtype=dtype)
        key = (1, dtype.itemsize, False, 1)
        chunks = sg.chunks(1, dtype.itemsize, pairs=False, fam=1)
        sg.reserve(key)
        kern = KE.sub_density_kernel[(dtype, 1, 0)]
        for sc in chunks:
            ch = sc.ch
            ao = cp.empty(ch.total_kn, dtype=dtype)
            _eval_ao_fm(gp, ch, dtype, 1, ao, nb_stream)
            kern[ch.count, KE.DENS_THREADS, nb_stream](
                *_density_args(sg, sc, ao, 1, D, sg.nb['leaf_lo'], False, _nb(dummy1), _nb(dummy), rho, dummy,
                               dummy1, dummy, dummy1))
            del ao
        stream.synchronize()
    return rho


def eval_subsystems_cupy(sg, D_flat, funcs, rho_sub=1e-13, rho_xc=None, precision=None, cp_stream=None,
                         timings=None, background=None):
    """
    :func:`_eval_subsystems_pass` (see there for the arguments and the results), repeated with smaller chunks
    of the grid when the work arrays of a chunk do not fit into the device memory. The chunks are sized from
    the free memory when they are first needed; in a large calculation the stored three-center integrals and
    the fragments of CuPy's pool can leave less than that for a single array. Every repetition halves the cap
    of the work arrays (``sg.max_batch_bytes``, kept for the following calls) down to 64 MB; the results do
    not depend on the chunks beyond the order of the sums.
    """
    attempt = 0
    while True:
        try:
            return _eval_subsystems_pass(sg, D_flat, funcs, rho_sub=rho_sub, rho_xc=rho_xc, precision=precision,
                                         cp_stream=cp_stream, timings=timings, background=background)
        except cp.cuda.memory.OutOfMemoryError:
            largest = max(sg._chunk_bytes.values()) if sg._chunk_bytes else sg.max_batch_bytes
            smaller = max(MIN_BATCH_BYTES, min(sg.max_batch_bytes, largest) // 2)
            attempt += 1
            if attempt > MAX_OOM_RETRIES or smaller >= min(sg.max_batch_bytes, largest):
                raise
            sg.release()
            sg.max_batch_bytes = smaller
            sg.oom_retries = getattr(sg, 'oom_retries', 0) + 1
            cp.get_default_memory_pool().free_all_blocks()


def _eval_subsystems_pass(sg, D_flat, funcs, rho_sub=1e-13, rho_xc=None, precision=None, cp_stream=None,
                          timings=None, background=None):
    """
    Exchange-correlation and non-additive kinetic terms of subsystem DFT in the monomolecular basis expansion
    on the GPU: all subsystems in one pass over the grid (see the module documentation), the counterpart of
    :func:`pyfock.Integrals.eval_xc_emb.eval_subsystems` with the same arguments and results.

    Parameters
    ----------
    sg : SubsystemGridGPU
    D_flat : array
        Density-matrix blocks of the subsystems (flat layout of ``sg``; host or device).
    funcs : EmbeddingFunctionals
    rho_sub, rho_xc : float
        As in :func:`pyfock.Integrals.eval_xc_emb.eval_subsystems`.
    precision : dtype, optional
        ``float64`` (default) or ``float32`` for the basis functions, the density-matrix blocks and the
        products.
    timings : dict, optional
        Filled with the wall time of every phase (the stream is synchronized after each).
    background : BackgroundGPU, optional
        An additional frozen density on the grid (plan order).

    Returns
    -------
    en : dict
        As on the CPU (``nelec``, ``Exc``, ``T_nadd``, ``Exc_tot``, ``T_tot``, ``T_act``, ``subsystems``, and
        ``E_sub``, ``Exc_act``, ``Exc_nadd`` when the two xc functionals differ); host floats and arrays.
    V_flat : cupy.ndarray
        Potential-matrix blocks in the layout of ``D_flat`` (float64, on the device).
    """
    t_start = timer()
    dtype = np.dtype(np.float64 if precision is None else precision)
    gf = gpu_functionals(funcs)
    nd = gf.nd
    fam = gf.fam
    rho_xc = rho_sub if rho_xc is None else rho_xc
    rcut_xc = max(float(rho_xc), float(rho_sub))
    has_xc = not gf.same_xc
    comps_t = gf.comps_s if gf.same_xc else gf.comps_n
    fam_t = max(c[2] for c in comps_t)
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = X4._Timer(stream, timings is not None)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = sg.gp
        D = cp.ascontiguousarray(cp.asarray(D_flat).astype(dtype, copy=False))
        if D.shape[0] != sg.size:
            raise ValueError('D_flat has the wrong length.')
        Vu = cp.zeros(sg.size)
        acc = cp.zeros(8)              # nelec, E_sub, Exc_tot, Exc_act, -, T_tot, T_act, -
        en_sub = cp.zeros((sg.nsub, 4))
        has_bg = background is not None
        if has_bg:
            if background.rho.shape[0] != sg.plan.ngrids:
                raise ValueError('The background density was made for a different grid.')
            rho_bg = _nb(background.rho)
            grad_bg = _nb(background.grad)
        else:
            rho_bg = _nb(cp.zeros(1))
            grad_bg = _nb(cp.zeros((3, 1)))
        nda = 4 if fam == 4 else 1
        key = (nd, dtype.itemsize, True, fam)
        chunks = sg.chunks(nd, dtype.itemsize, fam=fam)
        sg.reserve(key)
        dens = KE.sub_density_kernel[(dtype, fam, 1)]
        pair = KE.pair_kernel[(dtype, fam, has_xc)]
        pot = KE.sub_potential_kernel[(dtype, fam)]
        kn = gf.kedf.nb
        dummy1 = cp.zeros(1)
        dummy3 = cp.zeros((3, 1))
        t0 = mark('setup', t_start)
        for sc in chunks:
            ch = sc.ch
            t0 = timer()
            pts = gp.chunk_points(ch)
            lo_local = ch.nb['leaf_lo_local']
            n_c = pts['n']
            ao = cp.empty(nd * ch.total_kn, dtype=dtype)
            _eval_ao_fm(gp, ch, dtype, nd, ao, nb_stream)
            t0 = mark('ao', t0)
            npairs = sc.npairs
            rho_t = cp.empty(n_c)
            grad_t = cp.empty((3, n_c)) if fam >= 2 else dummy3
            rs = cp.empty(npairs)
            gs = cp.empty((3, npairs)) if fam >= 2 else dummy3
            ts = cp.empty(npairs) if fam == 4 else dummy1
            dens[ch.count, KE.DENS_THREADS, nb_stream](
                *_density_args(sg, sc, ao, nd, D, lo_local, has_bg, rho_bg, grad_bg, rho_t, grad_t, rs, gs, ts))
            t0 = mark('density', t0)
            # ---- functionals of the total density
            w = pts['weights']
            vr_t, vs_t, exc_t, ek_t = _total_terms(gf, comps_t, fam_t, w, rho_t, grad_t)
            acc[2] += exc_t
            acc[5] += ek_t
            # ---- subsystem minus non-additive xc functional at the pairs where rho_I > rcut_xc
            if has_xc:
                vrx = cp.zeros(npairs)
                vsx = cp.zeros(npairs) if fam >= 2 else dummy1
                vtx = cp.zeros(npairs) if fam == 4 else dummy1
                exs = cp.zeros(npairs)
                exn = cp.zeros(npairs)
                idx = cp.flatnonzero(rs > rcut_xc)
                if idx.size:
                    r = rs[idx]
                    sig = None
                    if fam >= 2:
                        g = gs[:, idx]
                        sig = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
                    tau = ts[idx] if fam == 4 else None
                    e1, v1, s1, t1 = xc_on_points(gf.comps_s, r, sigma=sig, tau=tau)
                    e2, v2, s2, _ = xc_on_points(gf.comps_n, r, sigma=sig)
                    exs[idx] = e1
                    exn[idx] = e2
                    vrx[idx] = v1 - v2
                    if fam >= 2:
                        sx = s1 if s1 is not None else 0.0
                        sn = s2 if s2 is not None else 0.0
                        vsx[idx] = sx - sn
                    if fam == 4 and t1 is not None:
                        vtx[idx] = t1
            else:
                vrx = vsx = vtx = exs = exn = dummy1
            t0 = mark('functional', t0)
            # ---- own terms, energies of the pairs and the factors applied to the basis functions (Bm)
            bm = cp.empty(nda * ch.total_kn, dtype=dtype)
            ent_acc = cp.zeros((max(sc.nent, 1), 4))
            if sc.nent:
                pair[ch.count, KE.PAIR_THREADS, nb_stream](
                    sc.nb['ent_ptr'], sc.nb['ent_poff'], sc.nb['ent_c0'], sc.nb['ent_n'], ch.nb['leaves'], ch.nb['kpad'],
                    ch.nb['npad'], ch.nb['off'], gp.nb['leaf_k'], lo_local, _nb(w), _nb(rs), _nb(gs), _nb(vr_t),
                    _nb(vs_t), _nb(grad_t), _nb(vrx), _nb(vsx), _nb(vtx), _nb(exs), _nb(exn), *kn, gf.nk,
                    float(rho_sub), _nb(ao), nd, nda, _nb(bm), _nb(ent_acc))
                t0 = mark('pairs', t0)
                ea = ent_acc[:sc.nent]
                acc[0] += ea[:, 0].sum()
                acc[1] += ea[:, 1].sum()
                acc[3] += ea[:, 2].sum()
                acc[6] += ea[:, 3].sum()
                cp.add.at(en_sub, (sc.arrays['ent_sub'], slice(None)), ea)
            t0 = mark('pair_sums', t0)
            del rho_t, grad_t, gs, ts, vr_t, vs_t
            # ---- potential blocks
            if sc.nelem:
                pot[ch.count, KE.POT_THREADS, nb_stream](
                    _nb(ao), nd, _nb(bm), nda, ch.nb['leaves'], ch.nb['kpad'], ch.nb['npad'], ch.nb['off'],
                    gp.nb['leaf_k'], gp.nb['leaf_bf_ptr'], sg.nb['col_loc'], sc.nb['ent_ptr'], sc.nb['ent_elem'],
                    sc.nb['ent_sub'], sc.nb['ent_c0'], sc.nb['ent_n'], sg.nb['sub_ptr'], sg.nb['sub_n'], _nb(Vu))
            t0 = mark('potential', t0)
            del ao, rs, bm, ent_acc, vrx, vsx, vtx, exs, exn
        t0 = timer()
        V = cp.empty(sg.size)
        if sg.nsub:
            KE.symmetrize_blocks_kernel[sg.nsub, 128, nb_stream](_nb(Vu), sg.nb['sub_ptr'], sg.nb['sub_n'], _nb(V))
        del Vu
        a = cp.asnumpy(acc)
        en_sub_h = cp.asnumpy(en_sub)
        mark('assemble', t0)
    en = {'nelec': float(a[0]), 'Exc_tot': float(a[2]), 'T_tot': float(a[5]), 'T_act': float(a[6]),
          'subsystems': np.ascontiguousarray(en_sub_h[:, [0, 1, 3]])}
    en['T_nadd'] = en['T_tot'] - en['T_act']
    if gf.same_xc:
        en['Exc'] = en['Exc_tot']
    else:
        en['E_sub'] = float(a[1])
        en['Exc_act'] = float(a[3])
        en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act']
        en['Exc'] = en['E_sub'] + en['Exc_nadd']
    if has_bg:
        w_plan = gp.weights
        bg_exc = float(_fast_sum(w_plan * background.exn))
        bg_t = float(_fast_sum(w_plan * background.ek))
        en['Exc_bg'] = bg_exc
        en['T_bg'] = bg_t
        en['T_nadd'] -= bg_t
        en['Exc'] -= bg_exc
        if 'Exc_nadd' in en:
            en['Exc_nadd'] -= bg_exc
    if timings is not None:
        mark.timings['total'] = timer() - t_start
        mark.timings['chunks'] = len(chunks)
        for key2, val in mark.timings.items():
            timings[key2] = timings.get(key2, 0.0) + val
    return en, V


# ---------------------------------------------------------------------------------------------------
# One active density on a frozen background (FDE, supermolecular sDFT)
# ---------------------------------------------------------------------------------------------------
class BackgroundGPU:
    """A frozen density on the grid (plan order, CuPy): ``rho``, ``grad (3, N)`` and the energy densities
    ``exn``, ``ek`` of the non-additive xc and the kinetic functional (see :func:`make_background_cupy`)."""

    def __init__(self, rho, grad, exn, ek):
        self.rho = rho
        self.grad = grad
        self.exn = exn
        self.ek = ek


def density_on_grid_cupy(plan, dmat, nd=4, precision=None, cp_stream=None):
    """Density (and, with ``nd = 4``, its gradient) of ``dmat`` on the grid of ``plan`` in plan order:
    ``(rho (N,), grad (3, N))`` as CuPy arrays (``grad`` of shape ``(3, 1)`` for ``nd = 1``)."""
    dtype = np.dtype(np.float64 if precision is None else precision)
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = X4.gpu_plan_data(plan)
        D = cp.ascontiguousarray(cp.asarray(dmat).astype(dtype, copy=False))
        if D.shape != (plan.nbf, plan.nbf):
            raise ValueError('dmat has the wrong shape for this plan.')
        fam = 2 if nd == 4 else 1
        rho, grad, _tau = X4.density_pass(gp, D, dtype, fam, nb_stream, X4._Timer(stream, False))
        stream.synchronize()
    return rho, grad


def make_background_cupy(funcs, rho, grad, weights=None):
    """
    The frozen background of :func:`eval_embedded_cupy` from a density on the grid (plan order, CuPy):
    the energy densities ``exn = rho e_xcn`` and ``ek = rho e_k`` (zero where ``rho <= RHO_CUT``). With
    ``weights`` the energies on the whole grid are stored as ``Exc``, ``T`` and the electrons as ``nelec``.
    """
    gf = gpu_functionals(funcs)
    rho = cp.ascontiguousarray(cp.asarray(rho, dtype=cp.float64))
    ng = rho.shape[0]
    if gf.nd == 4:
        grad = cp.ascontiguousarray(cp.asarray(grad, dtype=cp.float64))
        if grad.shape != (3, ng):
            raise ValueError('grad must have the shape (3, N).')
        sigma = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]
    else:
        grad = cp.zeros((3, ng))
        sigma = cp.zeros(ng)
    mask = rho > RHO_CUT
    e, _vr, _vs, _ = xc_on_points(gf.comps_n, cp.maximum(rho, _RHO_FLOOR), sigma=sigma)
    exn = cp.where(mask, rho * e, 0.0)
    if gf.nk > 0:
        ek, _a, _b = _kedf_on_points(gf.kedf, rho, sigma)
        ekd = cp.where(mask, rho * ek, 0.0)
    else:
        ekd = cp.zeros(ng)
    bg = BackgroundGPU(rho, grad, exn, ekd)
    if weights is not None:
        wd = cp.asarray(weights, dtype=cp.float64)
        bg.Exc = float(_fast_sum(wd * exn))
        bg.T = float(_fast_sum(wd * ekd))
        bg.nelec = float(_fast_sum(wd * rho))
    return bg


def zero_background_cupy(ngrids):
    """The background of an isolated system."""
    z = cp.zeros(ngrids)
    return BackgroundGPU(z, cp.zeros((3, ngrids)), z, z)


def _chunk_index(gp, ch):
    """Plan-order index of every point of chunk ``ch`` in its own point order (memoized on the chunk)."""
    pts = gp.chunk_points(ch)
    if 'idx' not in pts:
        leaves = ch.leaves_host
        k = gp.leaf_k_host[leaves].astype(np.int64)
        off = np.zeros(leaves.shape[0] + 1, dtype=np.int64)
        off[1:] = np.cumsum(k)
        idx = np.repeat(gp.leaf_lo_host[leaves] - off[:-1], k) + np.arange(int(off[-1]), dtype=np.int64)
        pts['idx'] = cp.asarray(idx)
    return pts['idx']


def eval_embedded_cupy(plan, dmat, funcs, background, pot_sub=True, decompose=False, precision=None,
                       cp_stream=None, timings=None):
    """
    Energy terms and potential matrix of an active density embedded in a frozen background on the GPU, the
    counterpart of :func:`pyfock.Integrals.eval_xc_emb.eval_embedded` (same arguments and results; the
    background is a :class:`BackgroundGPU`). Returns ``(en, V)`` with ``V`` a CuPy array.
    """
    t_start = timer()
    dtype = np.dtype(np.float64 if precision is None else precision)
    gf = gpu_functionals(funcs)
    nd = gf.nd
    fam = gf.fam
    nbf = plan.nbf
    decompose = bool(decompose) or not pot_sub
    same = gf.same_xc
    comps_t = gf.comps_s if same else gf.comps_n
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = X4._Timer(stream, timings is not None)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = X4.gpu_plan_data(plan)
        D = cp.ascontiguousarray(cp.asarray(dmat).astype(dtype, copy=False))
        if D.shape != (nbf, nbf):
            raise ValueError('dmat has the wrong shape for this plan.')
        if background.rho.shape[0] != plan.ngrids:
            raise ValueError('The background density was made for a different grid.')
        nd1 = nd
        nda = 4 if fam == 4 else 1
        key = ('emb', fam, nd1, dtype.itemsize)

        def per_leaf(kpad, npad):
            kn = kpad * npad
            pass1 = kn + npad * npad + (3 * kn if fam == 4 else 0)
            pass2 = nda * kn + npad * npad
            return dtype.itemsize * (nd1 * kn + np.maximum(pass1, pass2))
        chunks = gp.batches(per_leaf, key)
        gp.reserve(key)
        nb = gp.nb
        gather = K4.gather_dmat_kernel[dtype]
        density = K4.density_kernel[(dtype, fam)]
        bm_kernel = K4.bm_from_ao_kernel[(dtype, fam)]
        dummy_h = cp.zeros(1, dtype=dtype)
        Vu = cp.zeros((nbf, nbf))
        acc = cp.zeros(10)
        t0 = mark('setup', t_start)
        for ch in chunks:
            t0 = timer()
            pts = gp.chunk_points(ch)
            lo_local = ch.nb['leaf_lo_local']
            idx = _chunk_index(gp, ch)
            n_c = pts['n']
            ao = cp.empty(nd1 * ch.total_kn, dtype=dtype)
            gp.eval_ao(ch, dtype, nd1, ao, nb_stream)
            nb_ao = _nb(ao)
            Ds = cp.empty(ch.total_nn, dtype=dtype)
            gather[ch.ntiles['sq'], K4.SQ_TILE, nb_stream](_nb(D), *ch.tiles('sq'), *ch.leaf_args(False),
                                                           nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], _nb(Ds))
            F = cp.empty(ch.total_kn, dtype=dtype)
            X4.gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, kp * n_),
                         Ds, 0, 1, 'nn', ao, 0, nd1, 'kn', F, 1, 'kn', dtype)
            H = dummy_h
            if fam == 4:
                H = cp.empty(3 * ch.total_kn, dtype=dtype)
                X4.gemm_runs(ch, 'N', 'N',
                             lambda kp, n_: (n_, 3 * kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, 3 * kp * n_),
                             Ds, 0, 1, 'nn', ao, 1, nd1, 'kn', H, 3, 'kn', dtype)
            rho = cp.zeros(n_c)
            grad = cp.zeros((3, n_c)) if fam >= 2 else cp.zeros((3, 1))
            tau = cp.zeros(n_c) if fam == 4 else cp.zeros(1)
            density[ch.ntiles['pt'], 32 * K4.PT_TILE, nb_stream](_nb(F), nb_ao, _nb(H), *ch.tiles('pt'),
                                                                 *ch.leaf_args(), lo_local, nb['leaf_k'],
                                                                 nb['leaf_nbf'], nd1, fam, _nb(rho), _nb(grad),
                                                                 _nb(tau))
            del Ds, F, H
            t0 = mark('pass1', t0)
            # ---- the background on the chunk's points
            w = pts['weights']
            rb = background.rho[idx]
            rt = rho + rb
            if nd == 4:
                gt = grad + background.grad[:, idx]
                sa = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]
            else:
                gt = cp.zeros((3, n_c))
                sa = cp.zeros(n_c)
            vr_t, vs_t, exc_t, ek_t = _total_terms(gf, comps_t, 2 if nd == 4 else 1, w, rt, gt)
            # ---- terms of the active density (the CPU's _fields_active)
            ra = cp.where(rho > RHO_CUT, rho, 0.0)
            live = ra > 0.0
            ra_f = cp.maximum(ra, _RHO_FLOOR)
            vr_a = cp.zeros(n_c)
            vs_a = cp.zeros(n_c)
            vt_a = cp.zeros(n_c)
            es = cp.zeros(())
            en_ = cp.zeros(())
            wr = cp.where(live, w * ra, 0.0)
            if same:
                if decompose:
                    e1, v1, s1, _ = xc_on_points(gf.comps_s, ra_f, sigma=sa, tau=tau if fam == 4 else None)
                    es = _fast_sum(cp.where(live, wr * e1, 0.0))
                    en_ = es
                    if not pot_sub:
                        vr_a -= cp.where(live, v1, 0.0)
                        if s1 is not None:
                            vs_a -= cp.where(live, s1, 0.0)
            else:
                if pot_sub or decompose:
                    e1, v1, s1, t1 = xc_on_points(gf.comps_s, ra_f, sigma=sa, tau=tau if fam == 4 else None)
                    es = _fast_sum(cp.where(live, wr * e1, 0.0))
                    if pot_sub:
                        vr_a += cp.where(live, v1, 0.0)
                        if s1 is not None:
                            vs_a += cp.where(live, s1, 0.0)
                        if fam == 4 and t1 is not None:
                            vt_a += cp.where(live, t1, 0.0)
                e2, v2, s2, _ = xc_on_points(gf.comps_n, ra_f, sigma=sa)
                en_ = _fast_sum(cp.where(live, wr * e2, 0.0))
                vr_a -= cp.where(live, v2, 0.0)
                if s2 is not None:
                    vs_a -= cp.where(live, s2, 0.0)
            ek_a = cp.zeros(())
            if gf.nk > 0:
                ek, vrk, vsk = _kedf_on_points(gf.kedf, ra, sa)
                ek_a = _fast_sum(cp.where(live, wr * ek, 0.0))
                vr_a -= cp.where(live, vrk, 0.0)
                vs_a -= cp.where(live, vsk, 0.0)
            acc[0] += _fast_sum(w * rho)
            acc[1] += es
            acc[2] += exc_t
            acc[3] += en_
            acc[4] += _fast_sum(w * background.exn[idx])
            acc[5] += ek_t
            acc[6] += ek_a
            acc[7] += _fast_sum(w * background.ek[idx])
            acc[8] += _fast_sum(w * rb)
            # ---- factors and pass 2
            fac = cp.zeros((5, n_c))
            if n_c:
                KE.emb_factors_kernel[(n_c + 127) // 128, 128, nb_stream](
                    n_c, fam, _nb(w), _nb(vr_t), _nb(vs_t), _nb(vt_a), _nb(gt), _nb(vr_a), _nb(vs_a),
                    _nb(grad if fam >= 2 else cp.zeros((3, n_c))), True, _nb(fac))
            fac = fac.astype(dtype, copy=False)
            del rho, grad, tau, rt, gt, sa, ra, live, ra_f, vr_a, vs_a, vt_a, vr_t, vs_t, wr, rb
            t0 = mark('functional', t0)
            Bm = cp.empty(nda * ch.total_kn, dtype=dtype)
            bm_kernel[ch.ntiles['ao'], K4.AO_TILE, nb_stream](nb_ao, *ch.tiles('ao'), *ch.leaf_args(), lo_local,
                                                             nb['leaf_k'], nb['leaf_nbf'], nd1, fam, nda, _nb(fac),
                                                             _nb(Bm))
            M = cp.empty(ch.total_nn, dtype=dtype)
            X4.gemm_runs(ch, 'N', 'T',
                         lambda kp, n_: (n_, n_, nda * kp, n_, n_, n_, nda * kp * n_, nd1 * kp * n_, n_ * n_),
                         Bm, 0, nda, 'kn', ao, 0, nd1, 'kn', M, 1, 'nn', dtype)
            K4.scatter_upper_kernel[ch.ntiles['sq'], K4.SQ_TILE, nb_stream](_nb(M), *ch.tiles('sq'),
                                                                           *ch.leaf_args(False), nb['leaf_bf_ptr'],
                                                                           nb['leaf_bf'], nb['leaf_nbf'], _nb(Vu))
            t0 = mark('pass2', t0)
            del ao, nb_ao, Bm, M, fac
        V = Vu + Vu.T
        diag = cp.arange(nbf)
        V[diag, diag] -= Vu[diag, diag]
        del Vu
        a = cp.asnumpy(acc)
    en = {'nelec': float(a[0]), 'Exc_tot': float(a[2]), 'Exc_bg': float(a[4]),
          'T_tot': float(a[5]), 'T_act': float(a[6]), 'T_bg': float(a[7]), 'nelec_bg': float(a[8])}
    en['T_nadd'] = en['T_tot'] - en['T_act'] - en['T_bg']
    if same:
        en['Exc'] = en['Exc_tot'] - en['Exc_bg']
        if decompose:
            en['Exc_act'] = float(a[3])
            en['E_sub'] = float(a[1])
            en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act'] - en['Exc_bg']
    else:
        en['Exc_act'] = float(a[3])
        en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act'] - en['Exc_bg']
        if pot_sub or decompose:
            en['E_sub'] = float(a[1])
            en['Exc'] = en['E_sub'] + en['Exc_nadd']
    if timings is not None:
        mark.timings['total'] = timer() - t_start
        for key2, val in mark.timings.items():
            timings[key2] = timings.get(key2, 0.0) + val
    return en, V
