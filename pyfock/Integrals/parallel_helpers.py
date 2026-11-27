"""
Small building blocks of the Numba kernels that distribute work dynamically over threads.

Numba's ``prange`` assigns the iterations to the threads in advance. When the cost of the work
items is not known well enough for such a static schedule, a kernel can instead run one
iteration per thread and let every thread take its next work item from a shared counter with
:func:`fetch_increment`. Each work item must then write its results to its own place (not to a
per-thread accumulator), so that the results do not depend on which thread took which item.
"""
import numpy as np
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

__all__ = ['fetch_increment', 'lpt_assign']


@intrinsic
def fetch_increment(typingctx, counter):
    """``counter[0] += 1`` as one atomic operation on a one-element int64 array; returns the
    value before the increment."""
    if not (isinstance(counter, types.Array) and counter.ndim == 1 and counter.dtype == types.int64):
        return None
    sig = types.int64(counter)

    def codegen(context, builder, signature, args):
        ary_t = signature.args[0]
        ary = context.make_array(ary_t)(context, builder, args[0])
        zero = context.get_constant(types.intp, 0)
        ptr = cgutils.get_item_pointer(context, builder, ary_t, ary, [zero], wraparound=False)
        one = context.get_constant(types.int64, 1)
        return builder.atomic_rmw('add', ptr, one, 'monotonic')

    return sig, codegen


@njit(cache=True)
def lpt_assign(items, costs, order, nbins):
    """
    Longest-processing-time-first assignment of ``items`` to ``nbins`` bins: the items in the
    order ``order`` (decreasing cost), each to the bin with the smallest load (the lowest index
    among equal loads). Returns ``(bin_off, bin_items)`` in CSR form, the items of every bin in
    the order in which they were assigned. The bins are kept in a binary heap keyed by
    ``(load, bin)``; since these keys are all different, the result is that of any exact
    priority queue on them.
    """
    n = order.shape[0]
    load = np.zeros(nbins)
    heap = np.arange(nbins)
    owner = np.empty(n, np.int64)
    for x in range(n):
        idx = order[x]
        b = heap[0]
        owner[x] = b
        load[b] = load[b] + costs[idx]
        pos = 0
        while True:
            c = 2 * pos + 1
            if c >= nbins:
                break
            r = c + 1
            if r < nbins:
                lr = load[heap[r]]
                lc = load[heap[c]]
                if lr < lc or (lr == lc and heap[r] < heap[c]):
                    c = r
            cb = heap[c]
            if load[cb] < load[b] or (load[cb] == load[b] and cb < b):
                heap[pos] = cb
                heap[c] = b
                pos = c
            else:
                break
    bin_off = np.zeros(nbins + 1, np.int64)
    for x in range(n):
        bin_off[owner[x] + 1] += 1
    for b in range(nbins):
        bin_off[b + 1] += bin_off[b]
    fill = bin_off[:nbins].copy()
    bin_items = np.empty(n, np.int64)
    for x in range(n):
        b = owner[x]
        bin_items[fill[b]] = items[order[x]]
        fill[b] += 1
    return bin_off, bin_items
