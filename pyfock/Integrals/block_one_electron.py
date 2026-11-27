"""
One-electron integrals of the diagonal blocks of a basis whose functions are grouped into
consecutive blocks (the subsystems of the monomolecular basis expansion of :class:`pyfock.sDFT`):
overlap, kinetic energy, attraction by all nuclei, and the Schwarz factors ``sqrt|(ij|ij)|``, for
all blocks in one parallel pass.

Every element ``(i, j)``, ``j <= i``, of every block is one work item. It is computed with the
element functions of the full-matrix kernels (:func:`pyfock.Integrals.overlap_mat_symm.overlap_element`,
:func:`pyfock.Integrals.kin_mat_symm.kinetic_element`, :func:`pyfock.Integrals.nuc_mat_symm.nuclear_element`,
:func:`pyfock.Integrals.schwarz_helpers.eri_diag_element`), so the values are those of the
per-block kernels. The threads take chunks of work items from a shared counter: one call covers
all blocks however small each of them is. Two passes: overlap, kinetic energy and Schwarz factors
first, then the nuclear attraction (screened with those factors), each pass with one kind of
element only.
"""
import numpy as np
import numba
from numba import njit, prange

from .overlap_mat_symm import overlap_element
from .kin_mat_symm import kinetic_element
from .nuc_mat_symm import nuclear_element
from .schwarz_helpers import eri_diag_element
from .parallel_helpers import fetch_increment
from .df_algo10_helpers import pack_basis_arrays

__all__ = ['block_one_electron']


@njit(parallel=True, cache=True, fastmath=True, error_model="numpy")
def _block_kernel_stq(bfs_coords, bfs_contr_prim_norms, bfs_lmn, bfs_nprim, bfs_coeffs, bfs_prim_norms, bfs_expnts,
                      item_blk, item_i, item_j, blk_bf0, blk_n, blk_off, chunk, counter, nthreads, S, T, Q):
    """Overlap, kinetic energy and ``sqrt|(ij|ij)|`` of the work items (see :func:`_block_kernel_v`)."""
    nitems = item_i.shape[0]
    nchunks = (nitems + chunk - 1) // chunk
    for t in prange(nthreads):
        while True:
            c = fetch_increment(counter)
            if c >= nchunks:
                break
            for w in range(c * chunk, min(nitems, (c + 1) * chunk)):
                I = item_blk[w]
                li = item_i[w]
                lj = item_j[w]
                i = blk_bf0[I] + li
                j = blk_bf0[I] + lj
                s = overlap_element(i, j, bfs_coords, bfs_contr_prim_norms, bfs_lmn, bfs_nprim, bfs_coeffs,
                                    bfs_prim_norms, bfs_expnts)
                k = kinetic_element(i, j, bfs_coords, bfs_contr_prim_norms, bfs_lmn, bfs_nprim, bfs_coeffs,
                                    bfs_prim_norms, bfs_expnts)
                d = eri_diag_element(i, j, bfs_coords, bfs_contr_prim_norms, bfs_lmn, bfs_nprim, bfs_coeffs,
                                     bfs_prim_norms, bfs_expnts)
                q = np.sqrt(np.abs(d))
                n = blk_n[I]
                a = blk_off[I] + li * n + lj
                b = blk_off[I] + lj * n + li
                S[a] = s
                S[b] = s
                T[a] = k
                T[b] = k
                Q[a] = q
                Q[b] = q


@njit(parallel=True, cache=True, fastmath=True, error_model="numpy")
def _block_kernel_v(bfs_coords, bfs_contr_prim_norms, bfs_lmn, bfs_nprim, bfs_coeffs, bfs_prim_norms, bfs_expnts,
                    item_blk, item_i, item_j, blk_bf0, blk_n, blk_off, Z, coordsMol, natoms, screen, Q, chunk, counter,
                    nthreads, V):
    """Work item ``w``: element ``(item_i[w], item_j[w])`` (``item_j <= item_i``) of block
    ``item_blk[w]``, which starts at function ``blk_bf0`` and is stored row-major at ``blk_off``:
    the attraction by all nuclei, left out with ``screen`` where ``(ij|ij) < 1e-13`` (``Q`` holds
    ``sqrt|(ij|ij)|``). The nuclear attraction is the expensive element; it runs in a pass of its own."""
    nitems = item_i.shape[0]
    nchunks = (nitems + chunk - 1) // chunk
    for t in prange(nthreads):
        while True:
            c = fetch_increment(counter)
            if c >= nchunks:
                break
            for w in range(c * chunk, min(nitems, (c + 1) * chunk)):
                I = item_blk[w]
                li = item_i[w]
                lj = item_j[w]
                n = blk_n[I]
                a = blk_off[I] + li * n + lj
                b = blk_off[I] + lj * n + li
                q = Q[a]
                v = 0.0
                if not (screen and q * q < 1e-13):
                    v = nuclear_element(blk_bf0[I] + li, blk_bf0[I] + lj, bfs_coords, bfs_contr_prim_norms, bfs_lmn,
                                        bfs_nprim, bfs_coeffs, bfs_prim_norms, bfs_expnts, Z, coordsMol, natoms)
                V[a] = v
                V[b] = v


def block_one_electron(basis, mol, block_ptr, schwarz_screening=True, ncores=1, chunk=8):
    """
    Overlap, kinetic-energy and nuclear-attraction matrices and Schwarz factors of the diagonal
    blocks of ``basis``.

    Parameters
    ----------
    basis : Basis
        Basis of the whole system.
    mol : Mol
        The molecule whose nuclei attract the electrons (all of them, for every block).
    block_ptr : (nblocks + 1,) int array
        Block ``I`` consists of the functions ``block_ptr[I]:block_ptr[I + 1]``.
    schwarz_screening : bool
        Leave out the nuclear attraction of pairs with ``(ij|ij) < 1e-13`` (as
        :func:`pyfock.Integrals.nuc_mat_symm` does with Schwarz factors).
    ncores : int
        Number of threads.

    Returns
    -------
    S, T, V, Q : ndarray
        The blocks one after the other, each ``(n_I, n_I)`` row-major (``n_I`` functions in block
        ``I``): overlap, kinetic energy, nuclear attraction and ``sqrt|(ij|ij)|``.
    """
    block_ptr = np.asarray(block_ptr, dtype=np.int64)
    blk_n = np.ascontiguousarray(np.diff(block_ptr))
    blk_bf0 = np.ascontiguousarray(block_ptr[:-1])
    blk_off = np.zeros(blk_n.shape[0], dtype=np.int64)
    blk_off[1:] = np.cumsum(blk_n ** 2)[:-1]
    size = int(np.sum(blk_n ** 2))
    # work items: the lower triangle of every block, block by block
    tri = {}
    items_i, items_j, items_b = [], [], []
    for I, n in enumerate(blk_n.tolist()):
        if n not in tri:
            tri[n] = np.tril_indices(n)
        r, c = tri[n]
        items_i.append(r)
        items_j.append(c)
        items_b.append(np.full(r.shape[0], I, dtype=np.int64))
    if items_i:
        item_i = np.ascontiguousarray(np.concatenate(items_i), dtype=np.int64)
        item_j = np.ascontiguousarray(np.concatenate(items_j), dtype=np.int64)
        item_b = np.ascontiguousarray(np.concatenate(items_b), dtype=np.int64)
    else:
        item_i = item_j = item_b = np.zeros(0, dtype=np.int64)
    packed = pack_basis_arrays(basis)
    Z = np.array(mol.Zcharges)
    Rn = np.ascontiguousarray(np.asarray(mol.coordsBohrs, dtype=np.float64).reshape(-1, 3))
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    S = np.empty(size)
    T = np.empty(size)
    V = np.empty(size)
    Q = np.empty(size)
    _block_kernel_stq(*packed, item_b, item_i, item_j, blk_bf0, blk_n, blk_off, int(chunk),
                      np.zeros(1, dtype=np.int64), nthreads, S, T, Q)
    _block_kernel_v(*packed, item_b, item_i, item_j, blk_bf0, blk_n, blk_off, Z, Rn, int(mol.natoms),
                    bool(schwarz_screening), Q, int(chunk), np.zeros(1, dtype=np.int64), nthreads, V)
    return S, T, V, Q
