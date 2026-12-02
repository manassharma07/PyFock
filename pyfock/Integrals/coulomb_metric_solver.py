"""
Iterative solution of the density-fitting equations ``V c = gamma`` with the Coulomb metric as an operator
(:class:`pyfock.Integrals.coulomb_metric_sparse.SparseCoulombMetric`): no dense metric, no factorization of
it.

The solver (:class:`MetricSolver`)
----------------------------------
Generalized conjugate residuals with a right preconditioner ``W``: every iteration adds one search direction
``u`` with its image ``c = V u`` (one application of the metric), the images kept orthonormal, and the iterate
``x = sum_k u_k (c_k . b)`` minimizes the residual ``|b - V x|`` over the directions built so far (the
iterates of GMRES). The directions are **kept between the solves**: the metric is the same in every SCF
cycle, only ``gamma`` changes. A solve starts from the previous solution, projects the new residual onto all
stored directions (without a single application of the metric) and iterates only on what is left of it; later
cycles, whose ``gamma`` differs little from the previous one, then cost a few iterations (139 water molecules,
ten cycles: 69, 27, 24, 20, 18, 14, 12, 11, 8, 7 iterations instead of 69 every time). The directions of the
first solve are the most valuable ones: they span the slowly converging modes of the preconditioned operator,
which every later right-hand side excites again. When the store is full, the directions of the oldest solve
*after the first* are dropped.

The preconditioner (:class:`RestrictedSchwarz`)
-----------------------------------------------
The auxiliary functions are divided into blocks (the subsystems of subsystem DFT). A block-diagonal
preconditioner, the inverses of the blocks of the metric, is not enough: the diffuse functions of two
neighbouring molecules span nearly the same space in the Coulomb metric (for two hydrogen-bonded water
molecules the largest canonical correlation between their auxiliary spaces is 0.99), which leaves one
eigenvalue of about 1 - 0.99 per pair of neighbours in the preconditioned operator, and hundreds of iterations.
Every block therefore gets a *domain*: its own functions plus the functions of low angular momentum on the
atoms within ``overlap_radius`` of it. The metric of the domain is inverted, and the rows of that inverse that
belong to the block's own functions are kept:

    (W r)_I = [ V_[I]^-1 r_[I] ]_I        ([I]: domain of block I; the result only on the functions of I)

i.e. the coefficients on a block are those of a fit, in the domain, to the residual restricted to the domain
(restricted additive Schwarz). ``W`` is not symmetric, which is why the solver is a residual-minimizing one.
Storage: (functions of the block) x (functions of its domain) per block. With one block (and no overlap) ``W``
is the inverse of the metric and the solver is the direct one.

The coarse space (:class:`ChargeDeflation`)
-------------------------------------------
``W`` is local, the Coulomb interaction of the charges of the blocks is not: the collective charge modes are
left to the iterations, and their number grows with the system (67 iterations for the first solve of 139 water
molecules, 360 for 1000). One vector per block, the coefficients whose potential on the block is that of its
charge, spans them; the solver deflates this space and solves in it directly, which makes the number of
iterations independent of the size of the system (27 for 139 molecules, 31 for 2000).

What the method is for
----------------------
Compact fitting sets (def2-universal-jfit, -jkfit, cc-pVXZ-RIFIT), in spherical or Cartesian functions. With
diffuse auxiliary functions (augmented sets) the near field is no longer sparse and the preconditioner no
longer close to the inverse: the solver then needs hundreds of iterations or ends with
:class:`FitNotConverged`.
"""
from timeit import default_timer as timer

import numpy as np
import numba
from numba import njit, prange

from .parallel_helpers import fetch_increment

__all__ = ['RestrictedSchwarz', 'ChargeDeflation', 'MetricSolver', 'FitNotConverged', 'DEFAULT_OVERLAP_RADIUS',
           'DEFAULT_OVERLAP_LMAX', 'DEFAULT_TOLERANCE', 'DEFAULT_DIRECT_BELOW', 'DEFAULT_COARSE_MEMORY',
           'DEFAULT_COARSE_CUTOFF', 'DEFAULT_MAX_ITERATIONS', 'ILL_CONDITIONED']

DEFAULT_COARSE_MEMORY = 16.0
"""Largest memory (GB) of the far field of the coarse vectors (:class:`ChargeDeflation`: blocks x atoms x
moments, 5.4 GB for 3000 water molecules); beyond it the solver runs without the coarse space."""
DEFAULT_MAX_ITERATIONS = 600
"""Iterations allowed for one solve."""
DEFAULT_COARSE_CUTOFF = 1e-4
"""The coarse vector of a block is built from the eigenvectors of its metric with eigenvalues above this
fraction of the largest one (see :class:`ChargeDeflation`)."""
ILL_CONDITIONED = 1e10
"""Condition number of the metric of a block from which the iterative fit is unreliable: the stored pairs of
directions and images agree with the operator to about this number times the machine precision only, and
the local inverses of the preconditioner are no better. def2-universal-jfit: 1e5 (spherical) and 3e7
(Cartesian functions) per water molecule; def2-universal-jkfit: 3e7 and 5e11; cc-pVTZ-RIFIT: 6e5 and 9e10;
aug-cc-pVTZ-RIFIT: 8e6 and 2e12. (A diffuse set such as the last one is a problem for the iterative fit even
in spherical functions, for another reason: its metric is long-ranged.)"""


class FitNotConverged(RuntimeError):
    """The iterative solution of the fitting equations broke down or did not reach its tolerance. The usual
    cause is an auxiliary basis with diffuse functions (augmented sets): its Coulomb metric is long-ranged and
    ill-conditioned, the stored near field is no longer sparse and the local preconditioner no longer a good
    approximation of the inverse. The dense fit (:class:`pyfock.Embedding_Helper.DensityFit`) is the method for
    such sets."""


DEFAULT_DIRECT_BELOW = 0
"""Up to this number of auxiliary functions the preconditioner is one block, the inverse of the whole metric
(a direct solution, one iteration per solve). Off by default: :class:`pyfock.sDFT` uses the dense metric
and its Cholesky factorization for small systems instead (``fit_solver='auto'``)."""

DEFAULT_OVERLAP_RADIUS = 8.0
"""Atoms within this distance (bohr) of an atom of a block contribute functions to the block's domain."""

DEFAULT_OVERLAP_LMAX = 1
"""Highest angular momentum of the functions that the neighbouring atoms contribute to a domain."""

DEFAULT_TOLERANCE = 1e-6
"""Norm of the residual ``gamma - V c`` at which a solve stops. The fitted Coulomb energy is evaluated as the
robust functional ``c.gamma - c.V.c / 2``, whose error is ``r.V^-1.r / 2 <= |r|^2 / (2 lambda_min)``: at
most 5e-10 Hartree for the smallest eigenvalue of 1e-3 of spherical def2-universal-jfit functions, and in
practice four orders of magnitude less (4e-14 Hartree for 139 water molecules)."""


@njit(parallel=True, cache=True, error_model='numpy', nogil=True, boundscheck=False)
def _own_rows(order, counter, nthreads, mat_off, dom_n, own_n, mats, w_off, W, info):
    """
    For every domain ``d`` (its metric at ``mats[mat_off[d]:...]``, ``dom_n[d]`` functions of which the first
    ``own_n[d]`` are the block's own): the first ``own_n[d]`` rows of the inverse, to
    ``W[w_off[d]:w_off[d] + own_n[d] * dom_n[d]]``. ``info[d] = 1`` when the inverse is not finite.
    """
    ndom = order.shape[0]
    for tid in prange(nthreads):
        while True:
            w = fetch_increment(counter)
            if w >= ndom:
                break
            d = order[w]
            n = dom_n[d]
            k = own_n[d]
            A = mats[mat_off[d]:mat_off[d] + n * n].reshape((n, n))
            Ai = np.linalg.inv(A)
            out = W[w_off[d]:w_off[d] + k * n].reshape((k, n))
            ok = True
            for i in range(k):
                # the inverse of a symmetric matrix: average the two triangles
                for j in range(n):
                    v = 0.5 * (Ai[i, j] + Ai[j, i])
                    out[i, j] = v
                    if not np.isfinite(v):
                        ok = False
                if not Ai[i, i] > 0.0:
                    ok = False
            if not ok:
                info[d] = 1


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _ras_apply(dom_fn_ptr, dom_fn, own_n, w_off, W, r, z):
    """``z[own functions of block I] = W_I r[domain functions of I]`` for all blocks (every function belongs
    to exactly one block, so the blocks write disjoint parts of ``z``)."""
    nblk = dom_fn_ptr.shape[0] - 1
    for I in prange(nblk):
        p0 = dom_fn_ptr[I]
        n = dom_fn_ptr[I + 1] - p0
        k = own_n[I]
        o = w_off[I]
        rd = np.empty(n)                 # the residual on the domain, contiguous
        for j in range(n):
            rd[j] = r[dom_fn[p0 + j]]
        for i in range(k):
            acc = 0.0
            row = W[o + i * n:o + (i + 1) * n]
            for j in range(n):
                acc += row[j] * rd[j]
            z[dom_fn[p0 + i]] = acc


class RestrictedSchwarz:
    """
    The preconditioner of the module docstring for a :class:`SparseCoulombMetric`.

    Parameters
    ----------
    metric : SparseCoulombMetric
    atom_block : (natoms,) int array
        Block of every atom of the auxiliary basis (``metric.atom_coords``); the blocks may carry any labels.
    overlap_radius : float
        Atoms within this distance of an atom of a block contribute to its domain (0: no overlap).
    overlap_lmax : int
        Highest angular momentum of the contributed functions.
    """

    def __init__(self, metric, atom_block, overlap_radius=DEFAULT_OVERLAP_RADIUS, overlap_lmax=DEFAULT_OVERLAP_LMAX):
        t0 = timer()
        self.metric = metric
        self.overlap_radius = float(overlap_radius)
        self.overlap_lmax = int(overlap_lmax)
        natoms = metric.natoms
        _, blk = np.unique(np.asarray(atom_block, dtype=np.int64), return_inverse=True)
        blk = np.asarray(blk).reshape(-1)
        if blk.shape[0] != natoms:
            raise ValueError('atom_block must give one block per atom of the auxiliary basis.')
        nblk = int(blk.max()) + 1 if natoms else 0
        self.nblocks = nblk
        sh_blk = blk[metric.sh_atom]
        nsh = sh_blk.shape[0]
        # own shells of every block, in the order of the basis
        own_order = np.argsort(sh_blk, kind='stable')
        own_ptr = np.zeros(nblk + 1, dtype=np.int64)
        own_ptr[1:] = np.cumsum(np.bincount(sh_blk, minlength=nblk))
        # neighbouring atoms of every block
        nb_blocks = np.zeros(0, dtype=np.int64)
        nb_atoms = np.zeros(0, dtype=np.int64)
        if self.overlap_radius > 0.0 and nblk > 1:
            from scipy.spatial import cKDTree
            pairs = cKDTree(metric.atom_coords).query_pairs(self.overlap_radius, output_type='ndarray')
            a = np.concatenate([pairs[:, 0], pairs[:, 1]])
            b = np.concatenate([pairs[:, 1], pairs[:, 0]])
            other = blk[a] != blk[b]
            key = np.unique(blk[a[other]] * natoms + b[other])          # (block, neighbouring atom), sorted
            nb_blocks = key // natoms
            nb_atoms = key % natoms
        # shells of the neighbouring atoms with l <= overlap_lmax
        low = metric.lsh <= self.overlap_lmax
        atom_low_ptr = np.zeros(natoms + 1, dtype=np.int64)
        low_shells = np.flatnonzero(low)
        low_shells = low_shells[np.argsort(metric.sh_atom[low_shells], kind='stable')]
        atom_low_ptr[1:] = np.cumsum(np.bincount(metric.sh_atom[low_shells], minlength=natoms))
        cnt = atom_low_ptr[nb_atoms + 1] - atom_low_ptr[nb_atoms]
        nb_ptr = np.zeros(nblk + 1, dtype=np.int64)
        np.add.at(nb_ptr, nb_blocks + 1, cnt)
        nb_ptr = np.cumsum(nb_ptr)
        if cnt.size:
            first = np.repeat(atom_low_ptr[nb_atoms], cnt)
            within = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            nb_shells = low_shells[first + within]
        else:
            nb_shells = np.zeros(0, dtype=np.int64)
        # domain = own shells, then the neighbours' shells
        n_own_sh = np.diff(own_ptr)
        n_nb_sh = np.diff(nb_ptr)
        dom_ptr = np.zeros(nblk + 1, dtype=np.int64)
        dom_ptr[1:] = np.cumsum(n_own_sh + n_nb_sh)
        dom_shells = np.empty(int(dom_ptr[-1]), dtype=np.int64)
        pos_own = np.repeat(dom_ptr[:-1], n_own_sh) + (np.arange(nsh) - np.repeat(own_ptr[:-1], n_own_sh))
        dom_shells[pos_own] = own_order
        pos_nb = np.repeat(dom_ptr[:-1] + n_own_sh, n_nb_sh) + (np.arange(nb_shells.shape[0])
                                                              - np.repeat(nb_ptr[:-1], n_nb_sh))
        dom_shells[pos_nb] = nb_shells
        self.dom_ptr = dom_ptr
        self.dom_shells = dom_shells
        self.own_ptr = own_ptr                      # the shells of every block itself
        self.own_shells = np.ascontiguousarray(own_order, dtype=np.int64)
        self.atom_block = np.ascontiguousarray(blk, dtype=np.int64)
        nw = metric.nw_sh
        woff = metric.woff
        # functions of every domain (own first) and sizes
        nfn = nw[dom_shells]
        fn_first = np.repeat(woff[dom_shells], nfn)
        fn_within = np.arange(int(nfn.sum())) - np.repeat(np.cumsum(nfn) - nfn, nfn)
        self.dom_fn = np.ascontiguousarray(fn_first + fn_within, dtype=np.int64)
        csum = np.concatenate(([0], np.cumsum(nfn)))
        self.dom_fn_ptr = np.ascontiguousarray(csum[dom_ptr], dtype=np.int64)
        self.dom_n = np.ascontiguousarray(np.diff(self.dom_fn_ptr), dtype=np.int64)
        own_fn_count = np.zeros(nblk, dtype=np.int64)
        np.add.at(own_fn_count, sh_blk, nw)
        self.own_n = np.ascontiguousarray(own_fn_count, dtype=np.int64)
        self.w_off = np.zeros(nblk + 1, dtype=np.int64)
        self.w_off[1:] = np.cumsum(self.own_n * self.dom_n)
        t1 = timer()
        # local metrics, their inverses, the rows of the own functions
        mats, mat_off, dom_n = metric.domain_matrices(dom_ptr, dom_shells, invert=False)
        t2 = timer()
        self.W = np.empty(int(self.w_off[-1]))
        info = np.zeros(nblk, dtype=np.int64)
        order = np.ascontiguousarray(np.argsort(-self.dom_n, kind='stable'), dtype=np.int64)
        nthreads = int(numba.get_num_threads())
        if nblk <= max(1, nthreads // 4):
            # a few large blocks: one after the other, LAPACK on all threads
            import scipy.linalg
            for d in range(nblk):
                n = int(self.dom_n[d])
                k = int(self.own_n[d])
                A = mats[mat_off[d]:mat_off[d] + n * n].reshape(n, n)
                try:
                    cf = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
                    rows = scipy.linalg.cho_solve(cf, np.eye(n, k), check_finite=False).T
                except scipy.linalg.LinAlgError:
                    info[d] = 1
                    continue
                if not np.all(np.isfinite(rows)):
                    info[d] = 1
                    continue
                self.W[self.w_off[d]:self.w_off[d] + k * n] = rows.ravel()
        else:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1, user_api='blas'):
                _own_rows(order, np.zeros(1, dtype=np.int64), nthreads, mat_off, self.dom_n, self.own_n, mats,
                          self.w_off, self.W, info)
        del mats
        if info.any():
            raise np.linalg.LinAlgError('The Coulomb metric of ' + str(int(info.sum())) + ' of the ' + str(nblk)
                                        + ' local domains could not be inverted (linearly dependent auxiliary '
                                        'functions, e.g. two atoms at the same position).')
        t3 = timer()
        self.timings = {'domains': t1 - t0, 'integrals': t2 - t1, 'inverses': t3 - t2, 'total': t3 - t0, 'apply': 0.0}
        self._few = nblk <= max(1, nthreads // 4)

    @property
    def memory_gb(self):
        return (self.W.nbytes + self.dom_fn.nbytes) / 1e9

    def describe(self):
        d = self.dom_n
        if self.nblocks == 1:
            return ('preconditioner: the inverse of the metric of all ' + str(int(d[0])) + ' functions (direct '
                    'solution), ' + format(self.memory_gb, '.2f') + ' GB')
        return ('preconditioner: ' + str(self.nblocks) + ' blocks of ' + str(int(self.own_n.min())) + ' to '
                + str(int(self.own_n.max())) + ' functions, domains of ' + str(int(d.min())) + ' to ' + str(int(d.max()))
                + ' (mean ' + format(float(d.mean()), '.0f') + '; functions with l <= ' + str(self.overlap_lmax)
                + ' of the atoms within ' + format(self.overlap_radius, '.1f') + ' bohr), '
                + format(self.memory_gb, '.2f') + ' GB')

    def apply(self, r, out=None):
        z = np.empty(r.shape[0]) if out is None else out
        t0 = timer()
        if self._few:
            # a few large blocks: matrix-vector products with BLAS on all threads
            for I in range(self.nblocks):
                p0, p1 = int(self.dom_fn_ptr[I]), int(self.dom_fn_ptr[I + 1])
                k, n = int(self.own_n[I]), p1 - p0
                fn = self.dom_fn[p0:p1]
                z[fn[:k]] = self.W[self.w_off[I]:self.w_off[I] + k * n].reshape(k, n) @ r[fn]
        else:
            _ras_apply(self.dom_fn_ptr, self.dom_fn, self.own_n, self.w_off, self.W, np.ascontiguousarray(r), z)
        self.timings['apply'] += timer() - t0
        return z


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _contract_blocks(Lz, S, out):
    """``out[J, A] = sum_lm Lz[J, A, lm] S[A, lm]``."""
    nblk = Lz.shape[0]
    natoms = Lz.shape[1]
    nlm = Lz.shape[2]
    for J in prange(nblk):
        for a in range(natoms):
            s = 0.0
            for lm in range(nlm):
                s += Lz[J, a, lm] * S[a, lm]
            out[J, a] = s


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _combine_blocks(Lz, y, out):
    """``out[A, lm] = sum_J y[J] Lz[J, A, lm]``, in parallel over pieces of 64 atoms (each thread reads its piece
    of every block in turn)."""
    nblk = Lz.shape[0]
    natoms = Lz.shape[1]
    nlm = Lz.shape[2]
    CH = 64
    nch = (natoms + CH - 1) // CH
    for ch in prange(nch):
        a0 = ch * CH
        a1 = min(natoms, a0 + CH)
        for a in range(a0, a1):
            for lm in range(nlm):
                out[a, lm] = 0.0
        for J in range(nblk):
            yJ = y[J]
            if yJ == 0.0:
                continue
            for a in range(a0, a1):
                for lm in range(nlm):
                    out[a, lm] += yJ * Lz[J, a, lm]


@njit(parallel=True, cache=True, error_model='numpy', nogil=True, boundscheck=False)
def _near_blocks_count(indptr, indices, fn_block, nblk, nthreads, counts):
    """Number of blocks every row of the stored near field couples to."""
    n = indptr.shape[0] - 1
    for tid in prange(nthreads):
        mark = np.full(nblk, -1, np.int64)
        for p in range(tid, n, nthreads):
            c = 0
            for k in range(indptr[p], indptr[p + 1]):
                J = fn_block[indices[k]]
                if mark[J] != p:
                    mark[J] = p
                    c += 1
            counts[p] = c


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _near_blocks_fill(indptr, indices, data, z, fn_block, nblk, nthreads, ptr, cols, vals):
    """The stored near field times the coarse vectors, ``NZ[P, J] = sum_{Q in block J} N_PQ z_Q``, as a sparse
    matrix with one column per block (CSR ``ptr``/``cols``/``vals``; the rows are those of ``N``)."""
    n = indptr.shape[0] - 1
    for tid in prange(nthreads):
        mark = np.full(nblk, -1, np.int64)
        pos = np.zeros(nblk, np.int64)
        for p in range(tid, n, nthreads):
            o = ptr[p]
            c = 0
            for k in range(indptr[p], indptr[p + 1]):
                q = indices[k]
                J = fn_block[q]
                if mark[J] != p:
                    mark[J] = p
                    pos[J] = o + c
                    cols[o + c] = J
                    vals[o + c] = 0.0
                    c += 1
                vals[pos[J]] += data[k] * z[q]


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _coarse_near(ptr, cols, vals, z, blk_fn_ptr, blk_fn, E):
    """``E[I, J] = sum_{P in block I} z_P NZ[P, J]`` (the near-field part of ``Z^T V Z``); block ``I`` has the
    functions ``blk_fn[blk_fn_ptr[I]:blk_fn_ptr[I + 1]]`` and writes its own row of ``E``."""
    nblk = E.shape[0]
    for I in prange(nblk):
        row = E[I]
        for J in range(nblk):
            row[J] = 0.0
        for q in range(blk_fn_ptr[I], blk_fn_ptr[I + 1]):
            p = blk_fn[q]
            zp = z[p]
            if zp == 0.0:
                continue
            for k in range(ptr[p], ptr[p + 1]):
                row[cols[k]] += zp * vals[k]


@njit(parallel=True, cache=True, error_model='numpy', nogil=True)
def _charge_vectors(mats, mat_off, blk_fn_ptr, blk_fn, q, cutoff, Z, condition):
    """``z_I = V_II^+ q_I`` for every block: the inverse of the metric of the block on its eigenvectors with
    eigenvalues above ``cutoff`` times the largest one (block ``I``: the ``k x k`` matrix at
    ``mats[mat_off[I]:mat_off[I] + k^2]``, functions ``blk_fn[blk_fn_ptr[I]:blk_fn_ptr[I + 1]]``).
    ``condition[I]``: the ratio of the largest to the smallest eigenvalue of the block."""
    nblk = blk_fn_ptr.shape[0] - 1
    for I in prange(nblk):
        f0 = blk_fn_ptr[I]
        k = blk_fn_ptr[I + 1] - f0
        A = np.empty((k, k))
        o = mat_off[I]
        for i in range(k):
            for j in range(k):
                A[i, j] = 0.5 * (mats[o + i * k + j] + mats[o + j * k + i])
        w, v = np.linalg.eigh(A)
        condition[I] = w[k - 1] / w[0] if w[0] > 0.0 else np.inf
        limit = cutoff * w[k - 1]
        for i in range(k):
            Z[blk_fn[f0 + i]] = 0.0
        for e in range(k):
            if w[e] > limit:
                t = 0.0
                for i in range(k):
                    t += v[i, e] * q[blk_fn[f0 + i]]
                t /= w[e]
                for i in range(k):
                    Z[blk_fn[f0 + i]] += t * v[i, e]


def _describe_coarse(coarse):
    if not coarse.ok:
        return 'no coarse space (' + coarse.reason + ')'
    return ('coarse space: the charges of the ' + str(coarse.nblocks) + ' blocks, '
            + format(coarse.memory_gb, '.2f') + ' GB')


class ChargeDeflation:
    """
    The coarse space of the solver: one vector per block of the preconditioner, the charge of the block.

    The preconditioner acts locally, but the metric couples the charges of all blocks at any distance
    (``1/R``): the collective charge modes of a large system are eigenvectors of the preconditioned operator
    with eigenvalues that grow with its size, and their number grows too (the first solve of a sphere of 139
    water molecules takes 67 iterations, that of 500 molecules 186). They are removed exactly: with ``Z`` the
    vectors ``z_I = V_II^+ q_I`` (the coefficients on block ``I`` whose potential on the block is that of its
    charge functional ``q_I``, the integrals of its functions) and ``E = Z^T V Z``, the solver works on the
    deflated operator ``(1 - V Z E^-1 Z^T) V`` and solves the coarse part directly. With the coarse space the
    139 molecules take 27 iterations, 500 take 29 and 2000 take 31.

    ``V_II^+`` is the inverse of the metric of the block on its eigenvectors with eigenvalues above
    ``cutoff`` (1e-4) times the largest. For spherical auxiliary functions this is the inverse (the smallest
    eigenvalues of a water molecule are 1e-5 of the largest; cutting them changes no iteration count). For
    Cartesian ones it leaves out the nearly dependent combinations of the s-type parts of the d, f and g
    shells with the s shells: they carry charge, so the exact inverse puts large coefficients on them
    (65 instead of 0.8), and the coarse space then slows the first solve of 139 molecules down to 323
    iterations (106 without it); with the cutoff it takes 49.

    What makes this affordable is that every ``z_I`` lives on one block: its far field is that of the
    multipoles of the atoms of that block. One pass over all pairs of atoms (the cost of one application of
    the metric) gives the far-field local expansions of all coarse vectors at once, kept by block
    (``Lz``: blocks x atoms x moments). The stored near field is applied to the coarse vectors once as well
    (``NZ``, a sparse matrix with a column per block: a function couples to the blocks within the range of
    the near field only). ``E`` and the images ``V Z y`` are then contractions with ``NZ`` and ``Lz``, and an
    iteration of the solver costs one application of the metric, not two.

    ``far=False`` stops after the vectors and the near-field parts (``Z``, ``fn_block``, ``nz_ptr``/
    ``nz_cols``/``nz_vals``, ``E_near``, ``atom_block``): what the GPU class
    (:class:`pyfock.Integrals.coulomb_metric_sparse_cupy.ChargeDeflationGPU`) takes from the host.
    """

    def __init__(self, metric, precond, max_memory_gb=DEFAULT_COARSE_MEMORY, far=True,
                 cutoff=DEFAULT_COARSE_CUTOFF):
        from . import coulomb_metric_sparse as cms
        import scipy.linalg
        t0 = timer()
        self.metric = metric
        nblk = int(precond.nblocks)
        natoms = int(metric.natoms)
        self.nblocks = nblk
        self.ok = False
        self.reason = ''
        self.Z = None
        self.Lz = None
        self.block_condition = None   # largest condition number of the metric of a block
        self.timings = {'total': 0.0, 'apply': 0.0}
        self.memory_gb = nblk * natoms * metric.n_small * 8 / 1e9
        if nblk < 2:
            self.reason = 'one block'
            return
        n = int(metric.n)
        # z_I = V_II^+ q_I, q the charges (monopole moments) of the functions
        mats, mat_off, own_n = metric.domain_matrices(precond.own_ptr, precond.own_shells, invert=False)
        nw = metric.nw_sh
        fn_n = nw[precond.own_shells]
        fn_first = np.repeat(metric.woff[precond.own_shells], fn_n)
        fn_within = np.arange(int(fn_n.sum())) - np.repeat(np.cumsum(fn_n) - fn_n, fn_n)
        blk_fn = np.ascontiguousarray(fn_first + fn_within, dtype=np.int64)       # functions block by block
        csum = np.concatenate(([0], np.cumsum(fn_n)))
        blk_fn_ptr = np.ascontiguousarray(csum[precond.own_ptr], dtype=np.int64)
        q = np.ascontiguousarray(metric.mom[:, 0])
        Z = np.zeros(n)
        condition = np.empty(nblk)
        _charge_vectors(mats, mat_off, blk_fn_ptr, blk_fn, q, float(cutoff), Z, condition)
        self.block_condition = float(condition.max())
        del mats
        if self.memory_gb > float(max_memory_gb):
            self.reason = ('the far field of the coarse vectors would need ' + format(self.memory_gb, '.1f')
                           + ' GB (limit ' + format(float(max_memory_gb), '.1f') + ' GB)')
            return
        fn_block = np.empty(n, dtype=np.int64)
        fn_block[blk_fn] = np.repeat(np.arange(nblk, dtype=np.int64), np.diff(blk_fn_ptr))
        self.Z = Z
        self.fn_block = fn_block
        self.atom_block = precond.atom_block
        nthreads = int(numba.get_num_threads())
        # the stored near field applied to the coarse vectors: a sparse matrix with one column per block
        counts = np.empty(n, dtype=np.int64)
        _near_blocks_count(metric.indptr, metric.indices, fn_block, nblk, nthreads, counts)
        self.nz_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=self.nz_ptr[1:])
        self.nz_cols = np.empty(int(self.nz_ptr[-1]), dtype=np.int32)
        self.nz_vals = np.empty(int(self.nz_ptr[-1]))
        _near_blocks_fill(metric.indptr, metric.indices, metric.data, Z, fn_block, nblk, nthreads, self.nz_ptr,
                          self.nz_cols, self.nz_vals)
        # E = Z^T V Z: the stored near field, plus the far field of z_J contracted with the moments of z_I
        E = np.empty((nblk, nblk))
        _coarse_near(self.nz_ptr, self.nz_cols, self.nz_vals, Z, blk_fn_ptr, blk_fn, E)
        self.E_near = E
        if not far:
            self.timings['total'] = timer() - t0
            return
        # far field of every coarse vector (atoms in the order of the batched far-field kernel)
        S = np.empty((natoms, metric.n_small))
        cms._atom_moments(Z, metric.mom, metric.fn_atom_ptr, metric.fn_of_atom, metric.atom_nlm, S)
        if metric.far_rm is None:
            metric.far_rm = np.ascontiguousarray(metric.rm_atom[metric.far_order])
        S_sorted = np.ascontiguousarray(S[metric.far_order])
        ab_sorted = precond.atom_block[metric.far_order]
        blk_atoms = np.ascontiguousarray(np.argsort(ab_sorted, kind='stable'), dtype=np.int64)
        blk_atom_ptr = np.zeros(nblk + 1, dtype=np.int64)
        blk_atom_ptr[1:] = np.cumsum(np.bincount(ab_sorted, minlength=nblk))
        pair_off, ent_LM, ent_coef = metric.table
        self.Lz = np.empty((nblk, natoms, metric.n_small))
        cms._far_local_blocks(S_sorted, metric.far_coords, metric.far_lmax, metric.far_rm, metric.far_grp_ptr,
                              metric.far_grp_l, blk_atom_ptr, blk_atoms, metric.n_small, pair_off, ent_LM, ent_coef,
                              metric.sign, metric.lmax, nthreads, self.Lz)
        D = np.empty((nblk, natoms))
        _contract_blocks(self.Lz, S_sorted, D)
        import scipy.sparse as sp
        member = sp.csr_matrix((np.ones(natoms), (np.arange(natoms), ab_sorted)), shape=(natoms, nblk))
        E = E + (D @ member).T
        E = 0.5 * (E + E.T)
        try:
            self.E_factor = scipy.linalg.cho_factor(E, lower=True, check_finite=True)
        except (scipy.linalg.LinAlgError, ValueError):
            self.reason = 'the coarse matrix is not positive definite'
            self.Lz = None
            return
        self.E = E
        self.ok = True
        self.timings['total'] = timer() - t0

    def describe(self):
        return _describe_coarse(self)

    def restrict(self, v):
        """``Z^T v``."""
        t0 = timer()
        t = np.bincount(self.fn_block, weights=self.Z * v, minlength=self.nblocks)
        self.timings['apply'] += timer() - t0
        return t

    def solve(self, t):
        """``E^-1 t``."""
        import scipy.linalg
        return scipy.linalg.cho_solve(self.E_factor, t, check_finite=False)

    def prolong(self, y):
        """``Z y``."""
        return self.Z * y[self.fn_block]

    def image(self, y):
        """``V Z y`` from the stored near and far fields of the coarse vectors."""
        from . import coulomb_metric_sparse as cms
        t0 = timer()
        m = self.metric
        y = np.ascontiguousarray(y, dtype=np.float64)
        out = np.empty(m.n)
        cms._csr_matvec(self.nz_ptr, self.nz_cols, self.nz_vals, y, out)
        Ls = np.empty((m.natoms, m.n_small))
        _combine_blocks(self.Lz, y, Ls)
        Lloc = np.empty_like(Ls)
        Lloc[m.far_order] = Ls
        cms._add_far(Lloc, m.mom, m.fn_atom, m.atom_nlm, out)
        self.timings['apply'] += timer() - t0
        return out


class MetricSolver:
    """
    ``V x = b`` for a sequence of right-hand sides (see the module docstring).

    Parameters
    ----------
    matvec : callable
        ``matvec(x) -> V x`` (new array).
    precond : callable
        ``precond(r) -> W r`` (new array).
    n : int
        Dimension.
    tol : float
        A solve stops when the norm of the residual is below this.
    max_directions : int
        Number of search directions kept (two vectors each); beyond that the directions of the oldest solve
        after the first are dropped (see the module docstring).
    max_iterations : int
        Iterations allowed per solve.
    xp : module
        ``numpy`` (default) or ``cupy``: the arrays of ``matvec``, ``precond`` and of the solver itself.
    coarse : object, optional
        A coarse space (:class:`ChargeDeflation` or its GPU counterpart) with ``restrict`` (``Z^T v``),
        ``solve`` (``E^-1 t``), ``prolong`` (``Z y``) and ``image`` (``V Z y``): the solver then iterates on
        the deflated operator ``(1 - V Z E^-1 Z^T) V`` and solves the coarse part directly.
    """

    def __init__(self, matvec, precond, n, tol=DEFAULT_TOLERANCE, max_directions=600,
                 max_iterations=DEFAULT_MAX_ITERATIONS, xp=np, coarse=None):
        self.matvec = matvec
        self.precond = precond
        self.coarse = coarse
        self.xp = xp
        self.n = int(n)
        self.tol = float(tol)
        self.max_directions = int(max_directions)
        self.max_iterations = int(max_iterations)
        self.m = 0
        self.U = xp.empty((0, self.n))
        self.C = xp.empty((0, self.n))
        self.stagnation_factor = 10.0
        self.breakdown_tol = 1e-6
        self.x_last = None            # solution, right-hand side and residual of the previous solve
        self.b_last = None
        self.r_last = None
        self._counts = []             # directions stored by every solve, in order
        self.iterations = []          # new directions per solve
        self.residuals = []           # final residual norm per solve
        self.restarts = 0             # solves that dropped the stored directions (see solve)
        self.events = []              # (solve, iteration, residual of the recurrence, true residual, what
        #                               happened) for every evaluation of the true residual
        self.timings = {'matvec': 0.0, 'precond': 0.0, 'orthogonalization': 0.0, 'projection': 0.0}
        self.n_matvec = 0

    def _reserve(self):
        if self.m < self.U.shape[0]:
            return
        if self.m >= self.max_directions:
            # Drop directions (the rest stays orthonormal and V u = c still holds): those of the oldest solve
            # after the first, as long as there is one besides the current solve; else a part of the
            # current solve's own (its oldest ones if it is the first solve too).
            counts = self._counts
            if len(counts) > 2 and counts[1] > 0:
                start, drop = counts[0], counts[1]
                counts.pop(1)
            elif len(counts) == 2 and counts[1] > 1:
                start = counts[0]
                drop = max(1, counts[1] // 2)
                counts[1] -= drop
            else:
                start = 0
                drop = max(1, self.m // 4)
                counts[0] -= drop
            keep = self.m - (start + drop)
            if keep > 0:
                self.U[start:start + keep] = self.U[start + drop:self.m].copy()
                self.C[start:start + keep] = self.C[start + drop:self.m].copy()
            self.m -= drop
            return
        xp = self.xp
        grow = min(self.max_directions, max(16, 2 * self.U.shape[0])) - self.U.shape[0]
        self.U = xp.concatenate([self.U, xp.empty((grow, self.n))])
        self.C = xp.concatenate([self.C, xp.empty((grow, self.n))])

    def solve(self, b):
        """Returns ``(x, r)``: the solution and its residual ``b - V x``, evaluated with the operator (not
        the residual of the recurrence), so that it is the residual of the returned ``x``.

        The recurrence updates the residual with the stored images ``c``; in floating point ``V u = c`` holds
        to about ``eps |V| |u|`` per direction, so the residual of the recurrence can fall below the true one
        (by many orders of magnitude when the metric is ill-conditioned: Cartesian auxiliary functions). When
        the recurrence reaches the tolerance, or stops making progress (no new minimum in 25 iterations, or a
        search direction that is numerically contained in the stored ones), the residual is recomputed and,
        if it is still above the tolerance, the iterations go on from it (iterative refinement). A lack of
        progress alone, with a recurrence that agrees with the operator, is a plateau of the convergence and
        not counted as a refinement. A direction that is contained in the stored ones is first replaced by
        the next vector of the Krylov space (the preconditioner applied to the image of the last direction):
        the direction of the residual repeats itself when a step leaves the residual unchanged, which is a
        stagnation of the method and not the end of the convergence. The solve
        ends when the true residual is below the tolerance or a refinement no longer halves it, and returns
        the iterate with the smallest true residual: accepted when that residual is within
        ``stagnation_factor`` (10) of the tolerance or below ``1e-10 |b|``, an error otherwise. Before it
        comes to that error, the stored directions are dropped once and the solve goes on from its best
        iterate with new ones (``restarts`` counts these): the pairs kept from earlier solves carry their
        own rounding errors, which add up to a floor of the residual (reached with an ill-conditioned metric
        and a tight tolerance: Cartesian auxiliary functions, 1e-8), and a new set does not. The residual
        reached is in ``residuals``; the fitted Coulomb energy is second order in it.

        A new direction is orthogonalized against the stored ones; what is left of its image, ``nc`` of
        ``nc0``, carries the rounding error of the whole image, so the pair ``(u, c)`` satisfies ``V u = c``
        only to about ``eps nc0 / nc``. Directions with ``nc < breakdown_tol * nc0`` (1e-6) are therefore
        not stored: two of them in a row (from the residual, then from the last image) are what the
        iterations produce once the residual is at its attainable accuracy.
        """
        xp = self.xp
        b = xp.ascontiguousarray(b, dtype=xp.float64)
        tm = self.timings
        t0 = timer()
        if self.x_last is None:
            x = xp.zeros(self.n)
            r = b.copy()
        else:
            # from the previous solution: its residual plus the change of the right-hand side
            x = self.x_last.copy()
            r = self.r_last + (b - self.b_last)
        coarse = self.coarse
        if coarse is not None:
            # the coarse part of the residual, solved directly (the stored images c are orthogonal to Z, so
            # the projection below keeps Z^T r = 0)
            y = coarse.solve(coarse.restrict(r))
            x += coarse.prolong(y)
            r -= coarse.image(y)
        if self.m:
            a = self.C[:self.m] @ r
            x += a @ self.U[:self.m]
            r -= a @ self.C[:self.m]
        tm['projection'] += timer() - t0
        self._counts.append(0)
        bnorm = float(xp.linalg.norm(b))
        its = 0
        best = np.inf                 # smallest residual of the recurrence since the true one was last evaluated
        its_best = 0
        fails = 0                     # directions in a row that were contained in the stored ones
        fails_recent = 0              # such directions since the residual last made progress
        true_last = np.inf            # true residual at the last refinement
        refinements = 0
        x_best = None                 # the iterate with the smallest true residual
        r_best = None
        true_best = np.inf
        restarted = False
        while True:
            rnorm = float(xp.linalg.norm(r))
            if not np.isfinite(rnorm):
                raise FitNotConverged('The fitting equations broke down (the residual is not finite).')
            if rnorm < 0.9 * best:
                best = rnorm
                its_best = its
                fails_recent = 0
            exhausted = fails >= 2            # neither the residual nor the last image gave a new direction
            slow = its - its_best >= 25
            if rnorm <= self.tol or exhausted or slow or its >= self.max_iterations:
                # the residual of the operator instead of that of the recurrence
                recurrence = rnorm
                t0 = timer()
                r = b - self.matvec(x)
                self.n_matvec += 1
                tm['matvec'] += timer() - t0
                rnorm = float(xp.linalg.norm(r))
                if np.isfinite(rnorm) and rnorm < true_best:
                    true_best = rnorm
                    x_best = x.copy()
                    r_best = r.copy()
                plateau = (slow and not exhausted and recurrence > self.tol and fails_recent == 0
                           and rnorm <= 2.0 * recurrence)
                self.events.append((len(self.iterations), its, recurrence, rnorm,
                                    'converged' if rnorm <= self.tol else 'iteration limit'
                                    if its >= self.max_iterations else 'plateau' if plateau else
                                    'no new direction' if exhausted else 'slow' if slow else 'recurrence converged'))
                if rnorm <= self.tol or its >= self.max_iterations:
                    break
                if not plateau:
                    # (25 iterations without much progress, with new directions throughout and a recurrence
                    # that is true to the operator, are a plateau of the convergence: a minimal-residual
                    # method has them when the metric is ill-conditioned. The iterations simply go on.)
                    if not rnorm <= 0.5 * true_last or refinements >= 10:
                        # the refinements have stalled above the tolerance: the end of the solve if the best
                        # iterate is acceptable (see below), else one new start
                        acceptable = (true_best <= self.stagnation_factor * self.tol
                                      or true_best <= 1e-10 * bnorm)
                        if restarted or self.m == 0 or x_best is None or acceptable:
                            break
                        # once per solve: from the best iterate, with a new set of directions, judged
                        # like a first solve (no residual of an earlier refinement to compare with)
                        restarted = True
                        self.restarts += 1
                        self.m = 0
                        self._counts = [0]
                        x = x_best.copy()
                        r = r_best.copy()
                        rnorm = np.inf
                        refinements = -1
                    true_last = rnorm
                    refinements += 1
                best = rnorm if np.isfinite(rnorm) else float(xp.linalg.norm(r))
                its_best = its
                fails = 0
                fails_recent = 0
                if coarse is not None:
                    y = coarse.solve(coarse.restrict(r))
                    x += coarse.prolong(y)
                    r -= coarse.image(y)
            t0 = timer()
            if fails == 1 and self.m > 0:
                # The direction of the residual was contained in the stored ones. That is what happens when
                # the last step did not change the residual (generalized conjugate residuals stagnate where
                # r . V W r = 0, which a non-symmetric preconditioner allows). The next vector of the Krylov
                # space, from the image of the last direction, is a new direction then.
                z = self.precond(xp.ascontiguousarray(self.C[self.m - 1]))
            else:
                z = self.precond(r)
            t1 = timer()
            c = self.matvec(z)
            self.n_matvec += 1
            if coarse is not None:
                # u = z - Z y with V u = (1 - V Z E^-1 Z^T) V z
                y = coarse.solve(coarse.restrict(c))
                z -= coarse.prolong(y)
                c -= coarse.image(y)
            t2 = timer()
            nc0 = float(xp.linalg.norm(c))
            if self.m:
                for _ in range(2):                    # classical Gram-Schmidt, twice
                    h = self.C[:self.m] @ c
                    c -= h @ self.C[:self.m]
                    z -= h @ self.U[:self.m]
            nc = float(xp.linalg.norm(c))
            if not np.isfinite(nc):
                raise FitNotConverged('The fitting equations broke down (a search direction is not finite).')
            its += 1
            if not nc > self.breakdown_tol * nc0:
                # the new direction is contained in the stored ones as far as its image can be trusted
                fails += 1 if self.m > 0 else 2
                fails_recent += 1
                tm['precond'] += t1 - t0
                tm['matvec'] += t2 - t1
                continue
            fails = 0
            c /= nc
            z /= nc
            self._reserve()
            self.U[self.m] = z
            self.C[self.m] = c
            self.m += 1
            self._counts[-1] += 1
            a = float(c @ r)
            x += a * z
            r -= a * c
            t3 = timer()
            tm['precond'] += t1 - t0
            tm['matvec'] += t2 - t1
            tm['orthogonalization'] += t3 - t2
        if x_best is None:
            raise FitNotConverged('The fitting equations broke down (no finite residual).')
        x, r, rnorm = x_best, r_best, true_best
        if rnorm > self.tol and rnorm > self.stagnation_factor * self.tol and rnorm > 1e-10 * bnorm:
            raise FitNotConverged('The fitting equations did not converge: residual ' + format(rnorm, '.2e')
                                  + ' after ' + str(its) + ' iterations (tolerance ' + format(self.tol, '.1e')
                                  + ', norm of the right-hand side ' + format(bnorm, '.2e')
                                  + '). The Coulomb metric of the auxiliary basis is too ill-conditioned for '
                                  'the iterative fit at this tolerance: diffuse (augmented) auxiliary functions '
                                  'make it so, and Cartesian functions more than spherical ones (sao=True). '
                                  'Use the dense fit (fit_solver = "direct"), or larger domains of the '
                                  'preconditioner (fit_options: overlap_lmax, overlap_radius).')
        self.iterations.append(its)
        self.residuals.append(rnorm)
        self.x_last = x
        self.b_last = b.copy()
        self.r_last = r
        return x.copy(), r.copy()
