"""Multipole-accelerated fp64 density fitting on CUDA (algorithm 12).

This is the GPU counterpart of :mod:`~pyfock.Integrals.df_algo12_helpers`, built the same way
the algorithm-11 CUDA driver (:mod:`~pyfock.Integrals.df_algo11_helpers_cupy`) is built: the CPU
metadata builder is the single source of screening, branch geometry, near/far classification,
the profitability rule, the far-field moments and their branch-centred translations, and of the
cache selection; the near-field column decision follows the same rule on the device (see *Work
lists* below).  Nothing about *what* is computed changes on the GPU; only *where*.

Near field
    the generated Rys kernels of algorithm 11 with their far-field mask switched on: a primitive
    pair is skipped for an auxiliary shell when its branch is far field for that shell.  Device
    items are the same ``(pair, auxiliary shell, column)`` int32 triples grouped by angular
    momentum, and the stored row blocks have the same layout - only the significant columns are
    fewer.  ``gamma`` reuses algorithm 11's ``gamma_items`` unchanged; ``J`` uses ``j_pairs_ff``,
    which adds the far-field row value so every matrix element is written exactly once.

Far field
    the pre-translated branch-centred row moments ``Mtil`` live on the device; the branch <->
    atom coupling runs in :mod:`~pyfock.Integrals.df_algo12_cuda_core` without materializing the
    dense ``Y``/``W`` intermediates of the CPU passes.

``max_memory_gb`` limits the cached near-field *device* values only (None = all, 0 = direct);
uncached pairs are re-evaluated in bounded batches in both contraction passes, exactly as in
algorithm 11.  ``low_memory=True`` (re-translating the group moments every iteration) is a CPU-only
option and is rejected here.  No global stream/device selection is performed, and the only
memory-pool operation is that the plan build returns the free blocks of its own stream's arena (its
temporary sort buffers) to the device; public operations synchronize their stream before returning.

Work lists
    The near-field column decision, counts, cost estimates and column map are made on the device
    (:mod:`~pyfock.Integrals.df_algo12_plan_cuda`, through the ``columns_fn`` hook of the CPU
    metadata builder), and so are the item triples, their grouping by kernel class and the row
    lists: the column map never exists on the host.  The results are the CPU builder's exactly
    (integer counts, integer-valued fp64 cost sums, the item order of a stable sort), and
    ``debug=True`` compares every one of them with the host functions.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda, njit

try:
    import cupy as cp
except ImportError:
    cp = None

from .df_algo10_helpers import EXP_ARG_CUTOFF
from .df_algo11_cuda_core import project_items
from .df_algo11_helpers_cupy import _Batch, _group_items, _host
from .df_algo12_helpers import DFAlgo12Plan, _plan_metadata, _pair_columns, _near_field_column_map
from .df_algo12_cuda_core import (row_coefficients, gamma_items_rows, branch_moments, row_far_field,
                                  branches_to_atoms, atoms_to_branches, shell_moments,
                                  gamma_far_field, j_pairs_ff, count_columns_ff)
from .df_algo12_plan_cuda import (pair_columns, column_map, batch_items, item_keys, batch_rows,
                                  translate_entries)
from .rys_helpers_cuda import DATA_X, DATA_W

__all__ = ['DFAlgo12GPUPlan', 'build_plan_cupy', 'gamma_from_plan_cupy', 'J_from_plan_cupy']

# Shared-memory budget per block for the coupling kernels; 48 KB is available without the
# opt-in attribute on every architecture this driver supports.
_SHARED_LIMIT = 40000


class DFAlgo12GPUPlan(DFAlgo12Plan):
    """CPU-compatible plan metadata, device values, moments and reusable device work lists."""

    @property
    def moments_gb(self):
        """Far-field storage on the device (the host copies are released after the upload)."""
        return (self.device['Mtil'].nbytes + self.moment_bytes) / 1e9

    @property
    def temporary_memory_gb(self):
        return self.temporary_elements * 8e-9

    def summary(self):
        return (super().summary() + f'; GPU batch workspace {self.temporary_memory_gb:.3f} GB '
                '(additional to cached values)')

    def memory_stats(self):
        """Synchronized pool/runtime samples; peaks are sampled, not NVML process peaks."""
        self.stream.synchronize()
        with cp.cuda.Device(self.device_id):
            pool = cp.get_default_memory_pool()
            free, total = cp.cuda.runtime.memGetInfo()
            used, reserved = pool.used_bytes(), pool.total_bytes()
        self.peak_pool_used_bytes = max(self.peak_pool_used_bytes, used)
        self.peak_pool_reserved_bytes = max(self.peak_pool_reserved_bytes, reserved)
        return dict(cached_bytes=self.values.nbytes, moment_bytes=self.device['Mtil'].nbytes,
                    temporary_bytes=self.temporary_elements * 8,
                    pool_used_bytes=used, pool_reserved_bytes=reserved,
                    peak_pool_used_bytes=self.peak_pool_used_bytes,
                    peak_pool_reserved_bytes=self.peak_pool_reserved_bytes,
                    device_free_bytes=free, device_total_bytes=total)


# ----------------------------------------------------------------------------
# Host-side work lists
# ----------------------------------------------------------------------------
@njit(cache=True, nogil=True, fastmath=True, error_model='numpy')
def _pp_branch_dense(work, pair_I, pair_J, shell_off, bfs_nprim, bfs_expnts, bfs_coords,
                     pp_group, grp_branch, offsets, dropped):
    """
    Branch of primitive pair ``(ip, jp)`` of shell pair ``p`` at ``offsets[p] + ip*nprimB + jp``.

    The index is dense rather than a running count of the pairs that survive the
    Gaussian-product pre-screen, so the device never has to reproduce the host's screening
    decision bit for bit: a one-ulp disagreement there would otherwise shift every later branch
    of that shell pair.  Pairs the host drops are given ``dropped``, the row of the far-field
    mask that is true everywhere, so the kernel skips them whatever its own pre-screen decides.
    """
    out = np.full(offsets[offsets.shape[0] - 1], dropped, dtype=np.int32)
    for w in range(work.shape[0]):
        p = work[w]
        a0 = shell_off[pair_I[p]]
        b0 = shell_off[pair_J[p]]
        nprimB = bfs_nprim[b0]
        ijsq = ((bfs_coords[a0, 0] - bfs_coords[b0, 0]) ** 2
                + (bfs_coords[a0, 1] - bfs_coords[b0, 1]) ** 2
                + (bfs_coords[a0, 2] - bfs_coords[b0, 2]) ** 2)
        base = offsets[p]
        q = 0
        for ip in range(bfs_nprim[a0]):
            alpha = bfs_expnts[a0, ip]
            for jp in range(nprimB):
                beta = bfs_expnts[b0, jp]
                if alpha * beta / (alpha + beta) * ijsq > EXP_ARG_CUTOFF:
                    continue
                out[base + ip * nprimB + jp] = grp_branch[p, pp_group[p, q]]
                q += 1
    return out


@njit(cache=True, nogil=True)
def _item_table_ff(work, qpair, qaux, aux_off, aux_nbf, ncols, threshold, pp_off, pp_branch,
                   ff, col_off, cols):
    """
    The ``(pair, auxiliary shell, column)`` triples of the near field: a shell is a column of the
    pair when it survives Schwarz screening *and* at least one primitive pair of the shell pair is
    not far field for it.  Two linear passes.  The emitted layout is checked against the CPU plan
    twice over - the per-pair column total against ``pair_ncols`` and every column's auxiliary
    function against ``cols`` - because the ``J`` pass indexes the *CPU* column map with the
    offsets emitted here, and a difference in the order of the kept shells would otherwise pass
    a size check unnoticed and silently mis-contract J.
    """
    count = 0
    for w in range(work.shape[0]):
        p = work[w]
        npp = pp_off[p + 1] - pp_off[p]
        for k in range(qaux.size):
            if qpair[p] * qaux[k] <= threshold:
                continue
            for q in range(npp):
                if not ff[pp_branch[pp_off[p] + q], k]:
                    count += 1
                    break
    items = np.empty((count, 3), dtype=np.int32)
    index = 0
    for w in range(work.shape[0]):
        p = work[w]
        npp = pp_off[p + 1] - pp_off[p]
        col = 0
        for k in range(qaux.size):
            if qpair[p] * qaux[k] <= threshold:
                continue
            near = False
            for q in range(npp):
                if not ff[pp_branch[pp_off[p] + q], k]:
                    near = True
                    break
            if not near:
                continue
            items[index, 0], items[index, 1], items[index, 2] = p, k, col
            for c in range(aux_nbf[k]):
                if cols[col_off[p] + col + c] != aux_off[k] + c:
                    raise AssertionError('DF12 item columns disagree with the CPU column map')
            col += aux_nbf[k]
            index += 1
        if col != ncols[p]:
            raise AssertionError('DF12 item columns disagree with CPU plan sizing')
    return items


def _fixed_width_table(pair_off, ent_LM, ent_coef):
    """
    ``(n_pairs, LM, coef)`` of the translation table in slot-major fixed-width form:
    ``LM[w * n_pairs + p]`` and ``coef[w * n_pairs + p]`` are entry ``w`` of table pair ``p``,
    with a zero coefficient (and harmless index 0) where a pair has fewer entries.  Two slots
    are always enough: a product of two real solid harmonics has at most the two components
    ``M = m + k`` and ``M = m - k``.
    """
    n_pairs = pair_off.size - 1
    counts = np.diff(pair_off)
    if counts.max() > 2:
        raise ValueError('the real addition table has more than two entries per (lm, jk)')
    LM = np.zeros(2 * n_pairs, dtype=np.int32)
    coef = np.zeros(2 * n_pairs, dtype=np.float64)
    for slot in range(2):
        present = counts > slot
        index = pair_off[:-1][present] + slot
        LM[slot * n_pairs:(slot + 1) * n_pairs][present] = ent_LM[index]
        coef[slot * n_pairs:(slot + 1) * n_pairs][present] = ent_coef[index]
    return n_pairs, LM, coef


def _add_time(timings, key, t0):
    """Accumulate ``timer() - t0`` under ``key``; returns the new start time."""
    t1 = timer()
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + (t1 - t0)
    return t1


def _host_batch_lists(plan, work):
    """The item triples, class ranges and row list of ``work`` from the host loops (the reference
    the device lists are checked against with ``debug=True``)."""
    cols = _host(plan.device['cols'])
    items = _item_table_ff(work, plan.Q_pair, plan.Q_aux, plan.aux_off, plan.aux_nbf,
                           plan.pair_ncols, plan.threshold, plan.pp_off, plan.pp_branch,
                           plan.ff_gpu, plan.col_off, cols)
    groups = []
    low_count = 0
    if items.size:
        items, class_ranges, low_count = _group_items(
            items, plan.pair_I, plan.pair_J, plan.shell_l, plan.aux_l,
            plan.bfs_nprim, plan.shell_off, plan.aux_nprim, plan.aux_off)
        for code, start, end in class_ranges:
            code = int(code)
            groups.append(((code // 49, code // 7 % 7, code % 7), int(start), int(end)))
    row_counts = plan.pair_nrows[work]
    row_pairs = np.repeat(work, row_counts)
    row_numbers = (np.arange(row_counts.sum())
                   - np.repeat(np.cumsum(row_counts) - row_counts, row_counts))
    rows = np.column_stack((row_pairs, row_numbers)).astype(np.int32)
    return items, groups, int(low_count), rows


def _device_rows(plan, work_d):
    """``(pair, row)`` of every row of the pairs of ``work_d`` (device int64), in that order."""
    nwork = work_d.shape[0]
    row_start = cp.zeros(nwork + 1, dtype=cp.int64)
    if nwork:
        row_start[1:] = cp.cumsum(plan.device['pair_nrows'][work_d])
    n_rows = int(row_start[-1])
    rows = cp.empty((n_rows, 2), dtype=cp.int32)
    if n_rows:
        batch_rows[(nwork + 127) // 128, 128, plan.nb_stream](
            cuda.as_cuda_array(work_d, sync=False), plan.nb['pair_nrows'],
            cuda.as_cuda_array(row_start, sync=False), cuda.as_cuda_array(rows, sync=False))
    return rows


def _make_batch(plan, work, timings=None):
    """
    The work lists of one near-field batch (the pairs ``work``), built on the device.

    The item triples come from the device column map (a column that is the first function of its
    shell starts an item, in shell order), and are sorted by the class of the generated Rys kernels
    and, within a class, by decreasing primitive count - with the item index appended to the sort
    key, so the order is exactly that of the stable host sort (``_group_items``).  All columns are
    whole shells.  Runs on the plan stream; returns the same :class:`_Batch` as the host loops did.
    """
    t0 = timer()
    work = np.ascontiguousarray(work, dtype=np.int64)
    nwork = work.shape[0]
    work_d = cp.asarray(work)
    item_off = cp.zeros(nwork + 1, dtype=cp.int64)
    if nwork:
        item_off[1:] = cp.cumsum(plan.device['pair_nshells'][work_d])
    n_items = int(item_off[-1])
    items = cp.empty((n_items, 3), dtype=cp.int32)
    if n_items:
        batch_items[(nwork * 32 + 127) // 128, 128, plan.nb_stream](
            cuda.as_cuda_array(work_d, sync=False), plan.nb['col_off'], plan.nb['cols'],
            plan.nb['aux_bf_shell'], plan.nb['aux_off'], cuda.as_cuda_array(item_off, sync=False),
            cuda.as_cuda_array(items, sync=False))
    if timings is not None:
        plan.stream.synchronize()
    t0 = _add_time(timings, 'item_table', t0)
    groups = []
    low_count = 0
    if n_items:
        max_cost = int(plan.bfs_nprim.max()) ** 2 * int(plan.aux_nprim.max())
        cost_stride = max_cost + 1
        keys = cp.empty(n_items, dtype=cp.int64)
        item_keys[(n_items + 127) // 128, 128, plan.nb_stream](
            cuda.as_cuda_array(items, sync=False), plan.nb['pair_I'], plan.nb['pair_J'],
            plan.nb['shell_l'], plan.nb['aux_l'], plan.nb['pair_nprim'], plan.nb['aux_nprim_shell'],
            max_cost, cost_stride, cuda.as_cuda_array(keys, sync=False))
        keys = cp.sort(keys)
        items = items[keys % n_items]
        bucket = keys // n_items // cost_stride
        keys = None
        low_count = int(cp.count_nonzero(bucket < 343))
        starts = cp.concatenate((cp.zeros(1, dtype=cp.int64),
                                 cp.flatnonzero(bucket[1:] != bucket[:-1]) + 1))
        codes = _host(bucket[starts] % 343)
        starts = _host(starts)
        ends = np.append(starts[1:], n_items)
        groups = [((int(code) // 49, int(code) // 7 % 7, int(code) % 7), int(start), int(end))
                  for code, start, end in zip(codes, starts, ends)]
        bucket = None
    t0 = _add_time(timings, 'group_items', t0)
    batch = _Batch(work_d, items, groups, _device_rows(plan, work_d), low_count)
    if timings is not None:
        plan.stream.synchronize()
    _add_time(timings, 'batch_rows', t0)
    if plan.debug:
        ref_items, ref_groups, ref_low, ref_rows = _host_batch_lists(plan, work)
        if (not np.array_equal(_host(batch.items), ref_items) or batch.groups != ref_groups
                or batch.low_count != ref_low or not np.array_equal(_host(batch.rows), ref_rows)):
            raise AssertionError('DF12 device work lists differ from the host loops')
    return batch


_INVERSE_TABLES = {}


def _inverse_table(table, lmax, n_big):
    """
    The real addition table ``(pair_off, ent_LM, ent_coef)`` (pairs ``lm * n_big + jk``) inverted:
    per output ``LM < n_big`` the ``(lm, jk, A)`` that feed it, sorted by ``lm``, restricted as the
    host translation is (``j <= lmax - l``).  Returns ``(inv_off, inv_lm, inv_jk, inv_coef)``.
    """
    pair_off, ent_LM, ent_coef = table
    key = (int(lmax), int(n_big), int(pair_off.size), int(ent_LM.size))
    if key not in _INVERSE_TABLES:
        pair = np.repeat(np.arange(pair_off.size - 1, dtype=np.int64), np.diff(pair_off))
        lm = pair // n_big
        jk = pair % n_big
        l = np.floor(np.sqrt(lm + 0.5)).astype(np.int64)
        j = np.floor(np.sqrt(jk + 0.5)).astype(np.int64)
        keep = (ent_LM < n_big) & (j <= lmax - l)
        LM, lm, jk, coef = ent_LM[keep], lm[keep], jk[keep], ent_coef[keep]
        order = np.lexsort((jk, lm, LM))
        inv_off = np.zeros(n_big + 1, dtype=np.int64)
        inv_off[1:] = np.cumsum(np.bincount(LM, minlength=n_big))
        _INVERSE_TABLES[key] = (inv_off, lm[order].astype(np.int32), jk[order].astype(np.int32),
                                np.ascontiguousarray(coef[order], dtype=np.float64))
    return _INVERSE_TABLES[key]


def _device_translated_moments(plan, gp, gg, g_branch, size, stream, debug):
    """
    ``translate_fn`` of :func:`~pyfock.Integrals.df_algo12_helpers._plan_metadata` for the CUDA
    driver: the branch-centred row moments ``Mtil`` built on the device
    (``df_algo12_plan_cuda.translate_entries``) from the group moments, which are twenty times
    smaller to upload.  Returns ``Mtil`` as a device array; ``debug`` compares it with the host
    translation (equal up to the summation order).
    """
    n_entries = plan.entry_pair.shape[0]
    view = lambda a: cuda.as_cuda_array(a, sync=False)  # noqa: E731
    with stream:
        Mtil = cp.zeros(size, dtype=cp.float64)
        if n_entries:
            # the groups of every entry (pair, branch), CSR over the entries in entry order
            keep = plan.grp_ff[gp, gg]
            gpk, ggk = gp[keep], gg[keep]
            nb1 = plan.n_branches + 1
            entry = np.searchsorted(plan.entry_pair * nb1 + plan.entry_branch, gpk * nb1 + g_branch[keep])
            order = np.argsort(entry, kind='stable')
            grp_off = np.zeros(n_entries + 1, dtype=np.int64)
            grp_off[1:] = np.cumsum(np.bincount(entry, minlength=n_entries))
            inv_off, inv_lm, inv_jk, inv_coef = _inverse_table(plan.table, plan.lmax, plan.n_big)
            dev = plan.device_early
            for name in ('entry_pair', 'entry_branch', 'entry_moff', 'branch_center', 'pair_nrows'):
                if name not in dev:
                    dev[name] = cp.asarray(np.ascontiguousarray(getattr(plan, name)))
            args = [cp.asarray(np.ascontiguousarray(a)) for a in (
                grp_off, ggk[order].astype(np.int32), plan.grp_center[gpk[order], ggk[order]], plan.mom_off,
                plan.moments, inv_off, inv_lm, inv_jk, inv_coef)]
            nb_stream = cuda.external_stream(stream.ptr)
            translate_entries[n_entries, 128, nb_stream, plan.n_big * 8](
                view(dev['entry_pair']), view(dev['entry_branch']), view(dev['entry_moff']),
                view(args[0]), view(args[1]), view(args[2]), view(dev['branch_center']),
                view(dev['pair_I']), view(dev['pair_J']), view(dev['shell_l']), view(dev['pair_nrows']),
                view(args[3]), view(args[4]), plan.lmax, plan.n_big,
                view(args[5]), view(args[6]), view(args[7]), view(args[8]), view(Mtil))
        stream.synchronize()
    if debug and n_entries:
        from .df_algo12_helpers import _build_translated_moments, _lpt_bins
        entry_sizes = plan.pair_nrows[plan.entry_pair] * plan.n_big
        ref = np.zeros(size, dtype=np.float64)
        bin_off, bin_items = _lpt_bins(np.arange(n_entries, dtype=np.int64), entry_sizes.astype(np.float64),
                                       plan.nthreads)
        _build_translated_moments(bin_off, bin_items, plan.entry_pair, plan.entry_branch, plan.entry_moff,
                                  plan.pair_I, plan.pair_J, plan.pair_nrows, plan.mom_off, plan.ngroups,
                                  plan.grp_branch, plan.grp_ff, plan.grp_center, plan.branch_center, plan.shell_l,
                                  plan.moments, ref, plan.lmax, plan.n_big, plan.table[0], plan.table[1], plan.table[2])
        got = _host(Mtil)
        if not np.allclose(got, ref, rtol=1e-12, atol=1e-13 * max(1.0, float(np.abs(ref).max()))):
            raise AssertionError('DF12 device-translated moments differ from the host translation '
                                 '(max abs diff %.3e)' % float(np.abs(got - ref).max()))
    return Mtil


def _device_columns(plan, sig, npp_arr, pp_group, stream, debug):
    """
    ``columns_fn`` of :func:`~pyfock.Integrals.df_algo12_helpers._plan_metadata` for the CUDA
    driver: the near-field column decision, counts, cost estimates and column map of the CPU
    builder, made on the device (``df_algo12_plan_cuda.pair_columns`` / ``column_map``) from the
    dense primitive-pair branch list and the far-field mask that the Rys kernels read.  Those two
    are built here, and the arrays uploaded for the decision are kept for the rest of the build.
    Returns host counts and costs (bit-identical to the CPU's: integer sums) and the device map.
    """
    npairs = plan.pair_I.shape[0]
    # Primitive-pair branches, flattened over the significant pairs: the mask the Rys kernels
    # read.  ``ff_gpu`` is ``ff_eff`` (whose last row is near field everywhere, for the groups the
    # profitability rule leaves in the near field) plus one row that is far field everywhere, for
    # the primitive pairs the host pre-screen dropped.
    nprim_pairs = np.zeros(npairs, dtype=np.int64)
    a0 = plan.shell_off[plan.pair_I[sig]]
    b0 = plan.shell_off[plan.pair_J[sig]]
    nprim_pairs[sig] = plan.bfs_nprim[a0] * plan.bfs_nprim[b0]
    plan.pp_off = np.zeros(npairs + 1, dtype=np.int64)
    plan.pp_off[1:] = np.cumsum(nprim_pairs)
    plan.ff_gpu = plan.ff_all          # the mask with its all-near and all-far rows (no copy)
    plan.pp_branch = _pp_branch_dense(sig, plan.pair_I, plan.pair_J, plan.shell_off,
                                      plan.bfs_nprim, plan.bfs_expnts, plan.bfs_coords,
                                      pp_group, plan.grp_branch_eff, plan.pp_off,
                                      plan.ff_eff.shape[0])
    plan.aux_nprim_shell = np.ascontiguousarray(plan.aux_nprim[plan.aux_off], dtype=np.int64)
    plan.pair_nprim = np.ascontiguousarray(plan.bfs_nprim[plan.shell_off[plan.pair_I]]
                                           * plan.bfs_nprim[plan.shell_off[plan.pair_J]], dtype=np.int64)
    nb_stream = cuda.external_stream(stream.ptr)
    view = lambda a: cuda.as_cuda_array(a, sync=False)  # noqa: E731
    names = ('pair_I', 'pair_J', 'shell_nbf', 'shell_l', 'Q_pair', 'Q_aux', 'aux_off', 'aux_nbf',
             'aux_l', 'pp_off', 'pp_branch', 'ff_gpu', 'aux_nprim_shell', 'pair_nprim')
    with stream:
        dev = {name: cp.asarray(getattr(plan, name)) for name in names}
        nb = {name: view(array) for name, array in dev.items()}
        sig_d = cp.asarray(np.ascontiguousarray(sig, dtype=np.int64))
        npp_d = cp.asarray(np.ascontiguousarray(npp_arr, dtype=np.int64))
        ncols = cp.zeros(npairs, dtype=cp.int64)
        ncols_all = cp.zeros(npairs, dtype=cp.int64)
        cost = cp.zeros(npairs, dtype=cp.float64)
        cost_all = cp.zeros(npairs, dtype=cp.float64)
        max_roots = cp.zeros(npairs, dtype=cp.int64)
        nshells = cp.zeros(npairs, dtype=cp.int64)
        blocks = (sig.shape[0] * 32 + 127) // 128
        if sig.shape[0]:
            pair_columns[blocks, 128, nb_stream](
                view(sig_d), nb['pair_I'], nb['pair_J'], nb['shell_nbf'], nb['shell_l'], nb['Q_pair'],
                nb['Q_aux'], nb['aux_nbf'], nb['aux_l'], nb['aux_nprim_shell'], plan.threshold,
                view(npp_d), nb['pp_off'], nb['pp_branch'], nb['ff_gpu'], view(ncols), view(ncols_all),
                view(cost), view(cost_all), view(max_roots), view(nshells))
        result = [_host(a) for a in (ncols, ncols_all, cost, cost_all, max_roots)]
        col_off = np.zeros(npairs + 1, dtype=np.int64)
        col_off[1:] = np.cumsum(result[0])
        col_off_d = cp.asarray(col_off)
        cols = cp.zeros(int(col_off[-1]), dtype=cp.int32)
        if sig.shape[0] and cols.size:
            column_map[blocks, 128, nb_stream](
                view(sig_d), nb['Q_pair'], nb['Q_aux'], nb['aux_off'], nb['aux_nbf'], plan.threshold,
                nb['pp_off'], nb['pp_branch'], nb['ff_gpu'], view(col_off_d), view(cols))
        stream.synchronize()
    plan.device_early = dict(dev, col_off=col_off_d, cols=cols, pair_nshells=nshells)
    if debug:
        ref = _pair_columns(sig, plan.pair_I, plan.pair_J, plan.shell_off, plan.shell_nbf, plan.shell_l,
                            plan.bfs_nprim, plan.bfs_expnts, plan.bfs_coords, plan.Q_pair, plan.Q_aux,
                            plan.aux_off, plan.aux_nbf, plan.aux_l, plan.aux_nprim, plan.threshold, npp_arr,
                            pp_group, plan.grp_branch_eff, plan.ff_eff)
        ref_cols = np.zeros(int(col_off[-1]), dtype=np.int32)
        if sig.shape[0]:
            _near_field_column_map(sig, plan.Q_pair, plan.Q_aux, plan.threshold, plan.aux_off, plan.aux_nbf,
                                   plan.ngroups, plan.grp_branch_eff, plan.ff_eff, col_off, ref_cols)
        if (not all(np.array_equal(got, want) for got, want in zip(result, ref))
                or not np.array_equal(_host(cols), ref_cols)):
            raise AssertionError('DF12 device column counts, costs or column map differ from the CPU builder')
    return (*result, col_off, cols)


def _check_batch(plan, batch):
    counts = cp.zeros(plan.n_pairs_total, dtype=cp.int64)
    errors = cp.zeros(max(batch.items.shape[0], 1), dtype=cp.int32)
    if batch.items.shape[0]:
        count_columns_ff[(batch.items.shape[0] + 127) // 128, 128, plan.nb_stream](
            batch.items, plan.pairs, plan.aux_shells, plan.device['Q_pair'], plan.device['Q_aux'],
            plan.threshold, plan.device['pp_off'], plan.device['pp_branch'],
            plan.device['ff_gpu'], plan.device['col_off'], plan.device['cols'], counts, errors)
    plan.stream.synchronize()
    work = cp.asnumpy(batch.work)
    if np.any(cp.asnumpy(errors)) or not np.array_equal(cp.asnumpy(counts)[work], plan.pair_ncols[work]):
        raise AssertionError('DF12 GPU screening/column count differs from CPU metadata')


def _build_batch(plan, batch, offsets, values):
    from .df_algo11_cuda_kernels import KERNELS
    # As in algorithm 11: all producers and consumers run in the explicitly owned plan stream,
    # so Numba's default per-argument synchronization is bypassed with zero-copy views.
    nb_offsets = cuda.as_cuda_array(offsets, sync=False)
    nb_values = cuda.as_cuda_array(values, sync=False)
    nb_x = cuda.as_cuda_array(plan.data_x, sync=False)
    nb_w = cuda.as_cuda_array(plan.data_w, sync=False)
    if batch.low_count:
        kernel, threads, _ = KERNELS[2, 2, 4]
        kernel[(batch.low_count + threads - 1) // threads, threads, plan.nb_stream](
            plan.orbital, plan.auxiliary, plan.shells, plan.aux_shells, plan.pairs,
            cuda.as_cuda_array(batch.items[:batch.low_count], sync=False),
            nb_offsets, nb_values, nb_x, nb_w, True, plan.mask, 0.0)
    for cls, start, end in batch.groups:
        if end <= batch.low_count:
            continue
        kernel, threads, cooperative = KERNELS[cls]
        items = batch.items[start:end]
        blocks = end - start if cooperative else (end - start + threads - 1) // threads
        kernel[blocks, threads, plan.nb_stream](
            plan.orbital, plan.auxiliary, plan.shells, plan.aux_shells, plan.pairs,
            cuda.as_cuda_array(items, sync=False), nb_offsets, nb_values, nb_x, nb_w,
            True, plan.mask, 0.0)
    if plan.sao and batch.items.shape[0]:
        project_items[batch.items.shape[0], 64, plan.nb_stream](
            batch.items, plan.pairs, plan.aux_shells, offsets, values, plan.device['projectors'])
    if plan.debug:
        _check_batch(plan, batch)
        plan.stream.synchronize()
        if not bool(cp.isfinite(values).all()):
            raise AssertionError('Non-finite DF12 GPU block values')


# ----------------------------------------------------------------------------
# Plan construction
# ----------------------------------------------------------------------------
def build_plan_cupy(basis, auxbasis, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold,
                    strict_schwarz, sao=False, max_memory_gb=None, options=None,
                    cp_stream=None, *, batch_memory_gb=None, debug=False, shell_groups=None, blocks=False):
    """Build CPU-identical metadata and evaluate the cached near-field blocks on the GPU.

    ``batch_memory_gb`` optionally limits extra direct workspace (default: at most 1 GB and one
    quarter of currently free memory); a whole shell-pair row block must fit in it.  Inputs may
    be NumPy or CuPy arrays.  ``debug`` verifies the device near-field screening, the column
    offsets and counts, and finiteness after every build, including direct batches.
    ``shell_groups`` restricts the plan to the shell pairs within groups, as in the CPU builder
    (:func:`~pyfock.Integrals.df_algo12_helpers._plan_metadata`; subsystem DFT in the
    monomolecular basis expansion): ``gamma`` and ``J`` are then those of a density matrix that
    is block-diagonal in the groups. With ``blocks`` the matrices are the flat arrays of the blocks of the
    groups (``sqrt_ints4c2e_diag`` given, the density matrix taken and the Coulomb matrix returned in that
    form; :func:`~pyfock.Integrals.df_algo12_helpers._flat_layout`), and no array of the size of the basis
    squared exists on the host or on the device.
    """
    if cp is None:
        raise ImportError('DF_algo=12 on the GPU requires CuPy')
    if not cuda.is_available():
        raise RuntimeError('DF_algo=12 on the GPU requires a CUDA device')
    for name, value in [('max_memory_gb', max_memory_gb), ('batch_memory_gb', batch_memory_gb)]:
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be finite and nonnegative, or None')
    if options and options.get('low_memory'):
        raise NotImplementedError('DF_algo=12 on the GPU stores the branch-centred moments; '
                                  'low_memory=True is a CPU-only option')
    # Honor producers on the caller's current stream before using another stream.
    cp.cuda.get_current_stream().synchronize()
    stream = cp.cuda.get_current_stream() if cp_stream is None else cp_stream

    def columns_fn(host_plan, sig, npp_arr, pp_group):
        return _device_columns(host_plan, sig, npp_arr, pp_group, stream, debug)

    def translate_fn(host_plan, gp, gg, g_branch, size):
        return _device_translated_moments(host_plan, gp, gg, g_branch, size, stream, debug)

    host = _plan_metadata(basis, auxbasis, _host(sqrt_ints4c2e_diag), _host(sqrt_diag_ints2c2e),
                          threshold, strict_schwarz, sao, max_memory_gb, options=options,
                          shell_groups=shell_groups, columns_fn=columns_fn, translate_fn=translate_fn,
                          blocks=blocks)
    if max(host.shell_l.max(), host.aux_l.max()) > 6:
        raise ValueError('DF_algo=12 CUDA supports orbital and auxiliary shells through l=6')
    if max(host.n_pairs_total, host.naux, host.aux_off.size) > np.iinfo(np.int32).max:
        raise ValueError('DF_algo=12 CUDA item indices exceed int32 capacity')
    plan = DFAlgo12GPUPlan()
    plan.__dict__.update(host.__dict__)
    early = plan.__dict__.pop('device_early')    # uploaded (or built) by _device_columns
    plan.device_id = cp.cuda.Device().id
    plan.stream = stream
    plan.nb_stream = cuda.external_stream(plan.stream.ptr)
    plan.debug = debug
    plan.peak_pool_used_bytes = plan.peak_pool_reserved_bytes = 0
    timings = dict(plan.timings)
    t_prep = timer()

    # Global row index of every function pair of every significant shell pair.
    npairs = plan.pair_I.shape[0]
    plan.row_off = np.zeros(npairs, dtype=np.int64)
    row_counts = np.zeros(npairs, dtype=np.int64)
    row_counts[plan.sig] = plan.pair_nrows[plan.sig]
    plan.row_off[:] = np.cumsum(row_counts) - row_counts
    plan.n_rows_total = int(row_counts.sum())
    plan.aux_bf_shell = np.repeat(np.arange(plan.aux_off.size, dtype=np.int32), plan.aux_nbf)
    # Entries grouped by branch, so the gamma pass accumulates one moment vector per branch
    # instead of one fp64 atomic per (entry, LM).
    plan.branch_entries = np.argsort(plan.entry_branch, kind='stable').astype(np.int32)
    plan.branch_entry_off = np.zeros(max(plan.n_branches, 1) + 1, dtype=np.int64)
    plan.branch_entry_off[1:] = np.cumsum(np.bincount(plan.entry_branch.astype(np.int64),
                                                      minlength=max(plan.n_branches, 1)))
    t_prep = _add_time(timings, 'gpu_prep', t_prep)

    with plan.stream:
        names = ('bfs_coords', 'bfs_lmn', 'bfs_nprim', 'bfs_expnts', 'bf_coef',
                 'aux_coords', 'aux_lmn', 'aux_nprim', 'aux_expnts', 'aux_coef',
                 'shell_off', 'shell_nbf', 'shell_l', 'aux_off', 'aux_nbf', 'aux_l',
                 'pair_I', 'pair_J', 'pair_nrows', 'pair_ncols', 'pair_offset',
                 'Q_pair', 'Q_aux', 'sqrt_flat', 'projectors',
                 # algorithm 12: the far-field mask of the near-field kernels ...
                 'pp_off', 'pp_branch', 'ff_gpu',
                 # ... the near-field column map ...
                 'col_off', 'cols', 'row_off',
                 # ... and the far field itself
                 'Mtil', 'entry_pair', 'entry_branch', 'entry_moff', 'branch_center',
                 'atom_coords', 'atom_shell_off', 'atom_shells', 'atom_lmax', 'aux_mom',
                 'aux_bf_shell', 'any_ff', 'sign_big',
                 'branch_entries', 'branch_entry_off', 'fbase', 'fn')
        plan.device = {name: early[name] if name in early else cp.asarray(getattr(plan, name))
                       for name in names}
        # the mask of the coupling kernels: the rows of the branches of the mask already on the device
        plan.device['ff'] = plan.device['ff_gpu'][:plan.n_branches]
        for name in ('pair_nshells', 'aux_nprim_shell', 'pair_nprim'):
            plan.device[name] = early[name]
        plan.device['entry_pair'] = plan.device['entry_pair'].astype(cp.int64)
        plan.device['entry_branch'] = plan.device['entry_branch'].astype(cp.int64)
        # The real addition table has at most two non-zero LM per (lm, jk); store it slot-major
        # and zero-padded so the coupling kernels read it with two unconditional coalesced loads
        # instead of a dependent offset load and a data-dependent trip count.
        plan.npidx, tab_LM, tab_coef = _fixed_width_table(*plan.table)
        plan.device['tab_LM'] = cp.asarray(tab_LM)
        plan.device['tab_coef'] = cp.asarray(tab_coef)
        views = {n: cuda.as_cuda_array(plan.device[n], sync=False) for n in plan.device}
        plan.nb = views
        plan.orbital = tuple(views[n] for n in names[:5])
        plan.auxiliary = tuple(views[n] for n in names[5:10])
        plan.shells = tuple(views[n] for n in names[10:13])
        plan.aux_shells = tuple(views[n] for n in names[13:16])
        plan.pairs = tuple(views[n] for n in names[16:20])
        plan.mask = (views['pp_off'], views['pp_branch'], views['ff_gpu'])
        high_roots = (2 * plan.shell_l.max() + plan.aux_l.max()) // 2 + 1 > 5
        plan.data_x = cp.asarray(DATA_X) if high_roots else cp.empty(0, dtype=cp.float64)
        plan.data_w = cp.asarray(DATA_W) if high_roots else cp.empty(0, dtype=cp.float64)
        # The branch-centred moments are on the device from here on, and the group moments they
        # were translated from are only needed by the (CPU-only) low_memory passes.
        plan.moment_bytes = plan.moments.nbytes
        plan.Mtil = np.zeros(0)
        plan.moments = np.zeros(0)
        # the row list of the gamma pass's density weights, every significant pair
        plan.device['rows_all'] = _device_rows(plan, cp.asarray(np.ascontiguousarray(plan.sig, dtype=np.int64)))
        plan.nb['rows_all'] = cuda.as_cuda_array(plan.device['rows_all'], sync=False)
        plan.stream.synchronize()
        t_prep = _add_time(timings, 'upload', t_prep)

        plan.n_small = (plan.l_aux_max + 1) ** 2
        plan.n_irr = (plan.lmax + plan.l_aux_max + 1) ** 2
        # One thread per LM where that fits, so the reads of Mtil are coalesced and the shared
        # accumulator is written once per thread.  The second grid dimension splits one branch's
        # entries (or one atom's branches) over several blocks: there are far fewer branches and
        # atoms than the device has resident blocks, and their work is very unevenly distributed.
        plan.bm_threads = int(min(1024, ((plan.n_big + 31) // 32) * 32))
        # One warp per branch in branches_to_atoms; its scratch is (n_irr + n_small) doubles.
        b2a_scratch = plan.n_irr + plan.n_small + plan.n_big
        plan.b2a_warps = max(1, min(8, _SHARED_LIMIT // (8 * b2a_scratch)))
        plan.b2a_shared = plan.b2a_warps * b2a_scratch * 8
        plan.a2b_shared = (plan.n_irr + plan.n_small + plan.n_big) * 8
        blocks = max(plan.n_branches, 1)
        plan.bm_split = int(max(1, min(64, -(-4096 // blocks))))
        plan.b2a_split = int(max(1, min(64, -(-4096 // (plan.atom_coords.shape[0] * plan.b2a_warps)))))
        plan.a2b_split = int(max(1, min(64, -(-4096 // blocks))))
        if plan.a2b_shared > _SHARED_LIMIT:
            raise ValueError('DF_algo=12 CUDA needs %.1f KB of shared memory for the branch '
                             'coupling; reduce lmax' % (plan.a2b_shared / 1024))

        t0 = timer()
        plan.values = cp.zeros(plan.n_elements_cached, dtype=cp.float64)
        plan.cached = _make_batch(plan, plan.work_build, timings)
        direct = plan.work_iter[plan.pair_offset[plan.work_iter] < 0]
        plan.batches = []
        plan.temporary_elements = 0
        temporary_offsets = np.full(plan.n_pairs_total, -1, dtype=np.int64)
        if direct.size:
            free, _ = cp.cuda.runtime.memGetInfo()
            free += cp.get_default_memory_pool().free_bytes()   # the unused blocks of the pool serve the batches too
            capacity = int(min(1e9, free // 4) if batch_memory_gb is None else batch_memory_gb * 1e9) // 8
            sizes = plan.pair_nrows[direct] * plan.pair_ncols[direct]
            if sizes.max() > capacity:
                raise MemoryError(f'A direct shell-pair block needs {sizes.max() * 8e-9:.6f} GB; '
                                  'increase batch_memory_gb or cache that block')
            begin, used = 0, 0
            for index, (p, size) in enumerate(zip(direct, sizes)):
                if used + size > capacity:
                    plan.batches.append(_make_batch(plan, direct[begin:index], timings))
                    plan.temporary_elements = max(plan.temporary_elements, int(used))
                    begin, used = index, 0
                temporary_offsets[p] = used
                used += int(size)
            plan.batches.append(_make_batch(plan, direct[begin:], timings))
            plan.temporary_elements = max(plan.temporary_elements, used)
        plan.temporary_offsets = cp.asarray(temporary_offsets)
        plan.nb_temporary_offsets = cuda.as_cuda_array(plan.temporary_offsets, sync=False)
        plan.stream.synchronize()
        t1 = timer()
        _build_batch(plan, plan.cached, plan.device['pair_offset'], plan.values)
        plan.stream.synchronize()
        _add_time(timings, 'kernels', t1)
        timings['near_field'] = timer() - t0
        timings['total'] = timings.get('metadata_total', 0.0) + timings['near_field']
        plan.timings = timings
        plan.memory_stats()
        # The device work lists were sorted with temporary buffers (keys, unsorted items: ~40 bytes
        # per item, 1.6 GB at 76 waters).  CuPy keeps freed blocks in the arena of the stream that
        # allocated them, where allocations on other streams cannot reuse them; on a WDDM device a
        # full card then pages instead of failing, and the GPU work that follows the build ran
        # several times slower.  Return the free blocks of the plan stream's arena to the device.
        cp.get_default_memory_pool().free_all_blocks(stream=plan.stream)
    return plan


# ----------------------------------------------------------------------------
# Per-iteration passes
# ----------------------------------------------------------------------------
def _near_field(plan, source, gamma, out, rowff=None):
    """Near-field contraction over the cached blocks and the rebuilt direct batches."""
    def contract(batch, offsets, values):
        nb_offsets = cuda.as_cuda_array(offsets, sync=False)
        nb_values = cuda.as_cuda_array(values, sync=False)
        if gamma and batch.items.shape[0]:
            # source: the density weights of the rows (row_coefficients)
            gamma_items_rows[(batch.items.shape[0] * 8 + 127) // 128, 128, plan.nb_stream](
                batch.nb_items, plan.pairs, plan.aux_shells, nb_offsets, nb_values, source,
                plan.nb['row_off'], out)
        elif not gamma and batch.work.size:
            j_pairs_ff[(batch.rows.shape[0] * 32 + 127) // 128, 128, plan.nb_stream](
                batch.nb_rows, plan.pairs, plan.shells, plan.aux_shells, nb_offsets, nb_values,
                plan.nb['sqrt_flat'], plan.nb['fbase'], plan.nb['fn'], plan.strict_schwarz,
                plan.nb['col_off'], plan.nb['cols'], source, plan.nb['row_off'], rowff, out)

    contract(plan.cached, plan.device['pair_offset'], plan.values)
    if plan.batches:
        scratch = cp.empty(plan.temporary_elements, dtype=cp.float64)
        for batch in plan.batches:
            if plan.debug:
                scratch.fill(0)
            _build_batch(plan, batch, plan.temporary_offsets, scratch)
            contract(batch, plan.temporary_offsets, scratch)


def _sample_pool(plan):
    pool = cp.get_default_memory_pool()
    plan.peak_pool_used_bytes = max(plan.peak_pool_used_bytes, pool.used_bytes())
    plan.peak_pool_reserved_bytes = max(plan.peak_pool_reserved_bytes, pool.total_bytes())


def _matrix_shape(plan):
    """Shape of the density and Coulomb matrices of the plan: the flat array of the blocks of the groups for
    a blocked plan, else ``(nao, nao)``."""
    return (plan.flat_size,) if plan.blocks else (plan.nao, plan.nao)


def gamma_from_plan_cupy(plan, dmat_cp):
    """Return CuPy ``gamma_P = sum_ij D_ij (ij|P)``: near-field blocks plus the far-field multipoles.
    ``dmat_cp``: the ``(nao, nao)`` density matrix, or its blocks for a plan built with ``blocks=True``."""
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(plan.device_id), plan.stream:
        dmat = cp.ascontiguousarray(cp.asarray(dmat_cp, dtype=cp.float64))
        if dmat.shape != _matrix_shape(plan):
            raise ValueError(f'Expected input shape {_matrix_shape(plan)}, got {dmat.shape}')
        dmat = dmat.reshape(-1)
        gamma = cp.zeros(plan.naux, dtype=cp.float64)
        rowcoef = cp.zeros(max(plan.n_rows_total, 1), dtype=cp.float64)
        nb_dmat = cuda.as_cuda_array(dmat, sync=False)
        nb_gamma = cuda.as_cuda_array(gamma, sync=False)
        nb_rowcoef = cuda.as_cuda_array(rowcoef, sync=False)
        if plan.n_rows_total:
            row_coefficients[(plan.n_rows_total + 127) // 128, 128, plan.nb_stream](
                plan.nb['rows_all'], plan.pairs, plan.shells, plan.nb['sqrt_flat'], plan.nb['fbase'],
                plan.nb['fn'], plan.strict_schwarz, nb_dmat, plan.nb['row_off'], nb_rowcoef)
        _near_field(plan, nb_rowcoef, True, nb_gamma)
        if plan.n_entries and plan.n_branches:
            branch_mom = cp.zeros((plan.n_branches, plan.n_big), dtype=cp.float64)
            nb_branch_mom = cuda.as_cuda_array(branch_mom, sync=False)
            branch_moments[(plan.n_branches, plan.bm_split), plan.bm_threads, plan.nb_stream,
                           plan.n_big * 8](
                plan.nb['branch_entry_off'], plan.nb['branch_entries'], plan.nb['entry_pair'],
                plan.nb['entry_moff'], plan.nb['pair_nrows'], plan.nb['row_off'],
                plan.nb['Mtil'], nb_rowcoef, plan.n_big, nb_branch_mom)
            L_K = cp.zeros((plan.aux_off.size, plan.n_small), dtype=cp.float64)
            branches_to_atoms[(plan.atom_coords.shape[0], plan.b2a_split), 32 * plan.b2a_warps,
                              plan.nb_stream, plan.b2a_shared](
                nb_branch_mom, plan.nb['branch_center'], plan.nb['atom_coords'],
                plan.nb['atom_shell_off'], plan.nb['atom_shells'], plan.nb['atom_lmax'],
                plan.nb['aux_l'], plan.nb['ff'], plan.nb['any_ff'], plan.lmax, plan.n_big,
                plan.n_small, plan.n_irr, plan.npidx, plan.nb['tab_LM'], plan.nb['tab_coef'],
                plan.nb['sign_big'], cuda.as_cuda_array(L_K, sync=False))
            gamma_far_field[(plan.naux + 127) // 128, 128, plan.nb_stream](
                cuda.as_cuda_array(L_K, sync=False), plan.nb['aux_mom'], plan.nb['aux_bf_shell'],
                plan.nb['aux_l'], nb_gamma)
        plan.stream.synchronize()
        _sample_pool(plan)
    return gamma


def J_from_plan_cupy(plan, coeff_cp):
    """Return the full symmetric CuPy Coulomb matrix: near-field blocks plus the far-field multipoles
    (for a plan built with ``blocks=True``: the flat array of the blocks of the groups)."""
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(plan.device_id), plan.stream:
        coeff = cp.ascontiguousarray(cp.asarray(coeff_cp, dtype=cp.float64))
        if coeff.shape != (plan.naux,):
            raise ValueError(f'Expected input shape {(plan.naux,)}, got {coeff.shape}')
        rowff = cp.zeros(max(plan.n_rows_total, 1), dtype=cp.float64)
        nb_coeff = cuda.as_cuda_array(coeff, sync=False)
        nb_rowff = cuda.as_cuda_array(rowff, sync=False)
        if plan.n_entries and plan.n_branches:
            shell_mom = cp.zeros((plan.aux_off.size, plan.n_small), dtype=cp.float64)
            shell_moments[plan.aux_off.size, max(32, plan.n_small), plan.nb_stream](
                nb_coeff, plan.nb['aux_mom'], plan.nb['aux_off'], plan.nb['aux_nbf'],
                plan.nb['aux_l'], cuda.as_cuda_array(shell_mom, sync=False))
            branch_local = cp.zeros((plan.n_branches, plan.n_big), dtype=cp.float64)
            atoms_to_branches[(plan.n_branches, plan.a2b_split), 128, plan.nb_stream,
                              plan.a2b_shared](
                cuda.as_cuda_array(shell_mom, sync=False), plan.nb['branch_center'],
                plan.nb['atom_coords'], plan.nb['atom_shell_off'], plan.nb['atom_shells'],
                plan.nb['atom_lmax'], plan.nb['aux_l'], plan.nb['ff'], plan.nb['any_ff'],
                plan.lmax, plan.n_big, plan.n_small, plan.n_irr, plan.npidx,
                plan.nb['tab_LM'], plan.nb['tab_coef'], plan.nb['sign_big'],
                cuda.as_cuda_array(branch_local, sync=False))
            row_far_field[plan.n_entries, 128, plan.nb_stream, plan.n_big * 8](
                plan.nb['entry_pair'], plan.nb['entry_branch'], plan.nb['entry_moff'],
                plan.nb['pair_nrows'], plan.nb['row_off'], plan.nb['Mtil'],
                cuda.as_cuda_array(branch_local, sync=False), plan.n_big, nb_rowff)
        J = cp.zeros(_matrix_shape(plan), dtype=cp.float64)
        _near_field(plan, nb_coeff, False, cuda.as_cuda_array(J.reshape(-1), sync=False), nb_rowff)
        plan.stream.synchronize()
        _sample_pool(plan)
    return J
