"""CUDA kernels that build the near-field work lists of the algorithm-12 GPU plan on the device.

The CPU metadata builder (:func:`pyfock.Integrals.df_algo12_helpers._plan_metadata`) decides, for
every significant shell pair, which auxiliary shells are near-field columns (Schwarz screening and
"at least one primitive pair of the shell pair is not far field for the shell"), counts the columns
and the Rys work, and writes the column map; the CUDA driver then expanded that map into
``(pair, auxiliary shell, column)`` item triples and sorted them by angular-momentum class, in
serial host loops that cost more than the Rys kernels evaluating the blocks.  The kernels here make
the same decisions on the device, one warp per shell pair, from the same inputs (the dense
primitive-pair branch list ``pp_branch`` and the effective far-field mask ``ff`` the Rys kernels read):

``pair_columns``
    per pair the near-field column count, the column count of all Schwarz-surviving shells, the
    near-field and total Rys cost estimates, the largest root count and the number of near-field
    shells.  The cost estimates are sums of integers (exact in fp64 below 2**53), so the order of
    the warp reduction cannot change them: the results equal the CPU's bit for bit.
``column_map``
    the auxiliary-function index of every near-field column, in shell order (CSR over pairs).
``batch_items``
    the item triples of a list of pairs, read back from the column map (a column that is the first
    function of its shell starts an item), in the order the host loop emitted them.
``item_keys``
    the sort key of every item: the class code of the generated Rys kernels and, within a class,
    the primitive count (most expensive first); the item index is appended so that any sort gives
    the order of a stable sort.
``batch_rows``
    the ``(pair, row)`` list of the ``J`` pass.
``translate_entries``
    the branch-centred row moments ``Mtil`` of every far-field entry from the group moments, i.e.
    the multipole-to-multipole translation of ``_build_translated_moments``; it reads the real
    addition table inverted (per output ``LM`` the ``(lm, jk, A)`` that feed it) so every output
    element is owned by one thread.  Only the summation order differs from the host (rounding),
    and the translated moments, twenty times larger than the group moments, need no upload.

``debug=True`` in :func:`~pyfock.Integrals.df_algo12_helpers_cupy.build_plan_cupy` compares every
one of these with the host functions.
"""
from numba import cuda, float64

from .multipole_helpers_cuda import regular_harmonics

__all__ = ['pair_columns', 'column_map', 'batch_items', 'item_keys', 'batch_rows', 'translate_entries']

_FULL = 0xFFFFFFFF


@cuda.jit(cache=True)
def pair_columns(sig, pair_I, pair_J, shell_nbf, shell_l, Q_pair, Q_aux, aux_nbf, aux_l, aux_nprim,
                 threshold, npp_arr, pp_off, pp_branch, ff,
                 ncols, ncols_all, cost, cost_all, max_roots, nshells):
    """``_pair_columns`` of the CPU builder plus the near-field shell count; one warp per pair of ``sig``."""
    w = cuda.grid(1) // 32
    lane = cuda.threadIdx.x % 32
    if w >= sig.shape[0]:
        return
    p = sig[w]
    I = pair_I[p]
    J = pair_J[p]
    nA = shell_nbf[I]
    nB = shell_nbf[J]
    lA = shell_l[I]
    lB = shell_l[J]
    npp = npp_arr[p]
    Q = Q_pair[p]
    q0 = pp_off[p]
    q1 = pp_off[p + 1]
    nc = 0
    nc_all = 0
    nsh = 0
    mr = 0
    cst = 0.0
    cst_all = 0.0
    for K in range(lane, Q_aux.shape[0], 32):
        if Q * Q_aux[K] <= threshold:
            continue
        nC = aux_nbf[K]
        lC = aux_l[K]
        nroots = (lA + lB + lC) // 2 + 1
        unit = aux_nprim[K] * (6.0 * nroots * (lA + lB + 1) * (lC + 1)
                               + 3.0 * nroots * (lA + 1) * (lB + 1) * (lC + 1) * (lB + 1)
                               + 3.0 * nroots * nA * nB * nC
                               + 2.0 * nA * nB * nC)
        nc_all += nC
        cst_all += npp * unit
        n_nf = 0
        for q in range(q0, q1):
            if not ff[pp_branch[q], K]:
                n_nf += 1
        if n_nf == 0:
            continue
        if nroots > mr:
            mr = nroots
        nc += nC
        nsh += 1
        cst += n_nf * unit
    for shift in (16, 8, 4, 2, 1):
        nc += cuda.shfl_down_sync(_FULL, nc, shift)
        nc_all += cuda.shfl_down_sync(_FULL, nc_all, shift)
        nsh += cuda.shfl_down_sync(_FULL, nsh, shift)
        cst += cuda.shfl_down_sync(_FULL, cst, shift)
        cst_all += cuda.shfl_down_sync(_FULL, cst_all, shift)
        other = cuda.shfl_down_sync(_FULL, mr, shift)
        if other > mr:
            mr = other
    if lane == 0:
        ncols[p] = nc
        ncols_all[p] = nc_all
        cost[p] = cst
        cost_all[p] = cst_all
        max_roots[p] = mr
        nshells[p] = nsh


@cuda.jit(cache=True)
def column_map(sig, Q_pair, Q_aux, aux_off, aux_nbf, threshold, pp_off, pp_branch, ff, col_off, cols):
    """``_near_field_column_map`` of the CPU builder; one warp per pair, the shells in order."""
    w = cuda.grid(1) // 32
    lane = cuda.threadIdx.x % 32
    if w >= sig.shape[0]:
        return
    p = sig[w]
    Q = Q_pair[p]
    q0 = pp_off[p]
    q1 = pp_off[p + 1]
    nsh_aux = Q_aux.shape[0]
    out = col_off[p]
    for K0 in range(0, nsh_aux, 32):
        K = K0 + lane
        n = 0
        if K < nsh_aux and Q * Q_aux[K] > threshold:
            for q in range(q0, q1):
                if not ff[pp_branch[q], K]:
                    n = aux_nbf[K]
                    break
        # inclusive prefix sum of the column counts over the lanes (shell order)
        s = n
        for d in (1, 2, 4, 8, 16):
            t = cuda.shfl_up_sync(_FULL, s, d)
            if lane >= d:
                s += t
        if n > 0:
            start = out + s - n
            k0 = aux_off[K]
            for c in range(n):
                cols[start + c] = k0 + c
        out += cuda.shfl_sync(_FULL, s, 31)


@cuda.jit(cache=True)
def batch_items(work, col_off, cols, aux_bf_shell, aux_off, item_off, items):
    """``(pair, shell, column)`` of every near-field shell of the pairs of ``work``; one warp per pair."""
    w = cuda.grid(1) // 32
    lane = cuda.threadIdx.x % 32
    if w >= work.shape[0]:
        return
    p = work[w]
    c0 = col_off[p]
    c1 = col_off[p + 1]
    out = item_off[w]
    below = (1 << lane) - 1
    for g0 in range(c0, c1, 32):
        g = g0 + lane
        first = False
        K = 0
        if g < c1:
            P = cols[g]
            K = aux_bf_shell[P]
            first = aux_off[K] == P
        mask = cuda.ballot_sync(_FULL, first) & _FULL
        if first:
            idx = out + cuda.popc(mask & below)
            items[idx, 0] = p
            items[idx, 1] = K
            items[idx, 2] = g - c0
        out += cuda.popc(mask)


@cuda.jit(cache=True)
def item_keys(items, pair_I, pair_J, shell_l, aux_l, pair_nprim, aux_nprim, max_cost, cost_stride, keys):
    """
    ``keys[i] = (bucket * cost_stride + max_cost - cost) * n + i`` with the bucket of
    ``_group_items`` (the class code ``49 a + 7 b + c``, plus 343 outside the low-angular-momentum
    kernel) and ``cost`` the primitive count of the item.
    """
    i = cuda.grid(1)
    n = items.shape[0]
    if i >= n:
        return
    p = items[i, 0]
    k = items[i, 1]
    a = shell_l[pair_I[p]]
    b = shell_l[pair_J[p]]
    c = aux_l[k]
    bucket = 49 * a + 7 * b + c
    if not (a <= 2 and b <= 2 and c <= 4):
        bucket += 343
    item_cost = pair_nprim[p] * aux_nprim[k]
    keys[i] = (bucket * cost_stride + max_cost - item_cost) * n + i


@cuda.jit(cache=True)
def batch_rows(work, pair_nrows, row_start, rows):
    """``rows[row_start[w] + r] = (work[w], r)`` for every row of every pair of ``work``."""
    w = cuda.grid(1)
    if w >= work.shape[0]:
        return
    p = work[w]
    o = row_start[w]
    for r in range(pair_nrows[p]):
        rows[o + r, 0] = p
        rows[o + r, 1] = r


@cuda.jit(cache=True)
def translate_entries(entry_pair, entry_branch, entry_moff, grp_off, grp_index, grp_center, branch_center,
                      pair_I, pair_J, shell_l, pair_nrows, mom_off, moments, lmax, n_big,
                      inv_off, inv_lm, inv_jk, inv_coef, Mtil):
    """
    ``Mtil[entry][r, LM] = sum_g sum_(lm, jk) A^{LM}_{lm, jk} M_g[r, lm] R_jk(c_g - c_b)`` over the
    groups ``g`` of the entry (``grp_off``/``grp_index``/``grp_center``: CSR over the entries), one
    block per entry.  ``R`` (the regular harmonics of one group-to-branch vector) is built by one
    thread in shared memory; each thread then owns output elements ``(r, LM)`` and walks the
    inverted table of its ``LM``, sorted by ``lm`` so the components beyond the pair's own
    ``(lA + lB + 1)^2`` end the walk.  ``Mtil`` must be zero on entry.
    """
    e = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    nthreads = cuda.blockDim.x
    R = cuda.shared.array(0, float64)
    p = entry_pair[e]
    b = entry_branch[e]
    nr = pair_nrows[p]
    lp = shell_l[pair_I[p]] + shell_l[pair_J[p]]
    nlm = (lp + 1) * (lp + 1)
    o = entry_moff[e]
    nout = nr * n_big
    for k in range(grp_off[e], grp_off[e + 1]):
        cuda.syncthreads()
        if tid == 0:
            regular_harmonics(grp_center[k, 0] - branch_center[b, 0], grp_center[k, 1] - branch_center[b, 1],
                              grp_center[k, 2] - branch_center[b, 2], lmax, R, 0)
        cuda.syncthreads()
        mbase = mom_off[p] + grp_index[k] * nr * nlm
        for idx in range(tid, nout, nthreads):
            r = idx // n_big
            LM = idx - r * n_big
            row = mbase + r * nlm
            acc = 0.0
            for t in range(inv_off[LM], inv_off[LM + 1]):
                lm = inv_lm[t]
                if lm >= nlm:
                    break
                acc += inv_coef[t] * moments[row + lm] * R[inv_jk[t]]
            Mtil[o + idx] += acc
