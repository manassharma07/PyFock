"""
The Coulomb metric as an operator on the GPU: the device counterpart of
:mod:`pyfock.Integrals.coulomb_metric_sparse` and of the preconditioner of
:mod:`pyfock.Integrals.coulomb_metric_solver`.

The stored near field and the local inverses of the preconditioner are built on the host (the routines of the
CPU path, on the threads Numba uses) and uploaded once; what runs in every iteration of the solver is on the
device:

* the near field: a sparse matrix-vector product (cuSPARSE, CSR);
* the multipole far field (:func:`far_local`): one thread block per target atom, the threads share out the source
  atoms; a thread evaluates the irregular harmonics of a pair of atoms and contracts the interaction tensor
  with the source moments in its own registers, and adds its part of the local expansion of the target once at
  the end;
* the preconditioner (:func:`ras_apply`): one block per domain, a thread per row of its local inverse;
* the coarse space of the block charges (:class:`ChargeDeflationGPU`): the far fields of the coarse vectors are
  evaluated once on the device (:func:`far_local_blocks`) and kept there.

The solver itself is :class:`pyfock.Integrals.coulomb_metric_solver.MetricSolver` on CuPy arrays.
"""
import math
from timeit import default_timer as timer

import numpy as np
from numba import cuda, float64

try:
    import cupy as cp
    import cupyx.scipy.sparse as cpsp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None
    cpsp = None

__all__ = ['SparseCoulombMetricGPU', 'RestrictedSchwarzGPU', 'ChargeDeflationGPU', 'far_local', 'far_local_blocks',
           'ras_apply']

SQRT2 = 1.4142135623730951
_MAX_IRR = 169          # (2 * 6 + 1)^2: auxiliary shells up to l = 6
_MAX_SMALL = 49


@cuda.jit(device=True, cache=True)
def _irregular(x, y, z, lmax, out):
    """Real scaled irregular solid harmonics ``I_lm(x, y, z)``, ``l <= lmax``, into ``out`` (the recurrence of
    :func:`pyfock.Integrals.multipole_helpers.irregular_harmonics`)."""
    rr = x * x + y * y + z * z
    inv_rr = 1.0 / rr
    out[0] = math.sqrt(inv_rr)
    if lmax == 0:
        return
    out[1] = -y * inv_rr * out[0] * SQRT2
    out[2] = z * inv_rr * out[0]
    out[3] = -x * inv_rr * out[0] * SQRT2
    for l in range(2, lmax + 1):
        base = l * l + l
        pbase = (l - 1) * (l - 1) + (l - 1)
        ppbase = (l - 2) * (l - 2) + (l - 2)
        re_p = out[pbase + (l - 1)]
        im_p = out[pbase - (l - 1)]
        f = (2.0 * l - 1.0) * inv_rr
        out[base + l] = -f * (x * re_p - y * im_p)
        out[base - l] = -f * (x * im_p + y * re_p)
        for m in range(0, l):
            t = (2.0 * l - 1.0) * z * out[pbase + m]
            if l - 2 >= m:
                t -= ((l - 1) * (l - 1) - m * m) * out[ppbase + m]
            out[base + m] = t * inv_rr
            if m > 0:
                t = (2.0 * l - 1.0) * z * out[pbase - m]
                if l - 2 >= m:
                    t -= ((l - 1) * (l - 1) - m * m) * out[ppbase - m]
                out[base - m] = t * inv_rr


@cuda.jit(cache=True)
def far_local(Ssigned, atom_coords, atom_lmax, rm_atom, n_small, npidx, tab_LM, tab_coef, Lloc):
    """
    ``Lloc[A, lm] += sum_{B far from A} sum_jk T_{lm,jk}(R_B - R_A) S[B, jk]`` (``Ssigned[B, jk] =
    (-1)^j S[B, jk]``; the addition coefficients in the fixed-width form ``tab_LM``/``tab_coef`` with two slots
    per pair ``lm * n_small + jk``). One block per target atom ``A``; the threads stride over the source atoms.
    """
    a = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    nth = cuda.blockDim.x
    natoms = Ssigned.shape[0]
    IR = cuda.local.array(_MAX_IRR, float64)
    acc = cuda.local.array(_MAX_SMALL, float64)
    la = atom_lmax[a]
    nsa = (la + 1) * (la + 1)
    for lm in range(nsa):
        acc[lm] = 0.0
    ax = atom_coords[a, 0]
    ay = atom_coords[a, 1]
    az = atom_coords[a, 2]
    ra = rm_atom[a]
    for b in range(tid, natoms, nth):
        if b == a:
            continue
        dx = atom_coords[b, 0] - ax
        dy = atom_coords[b, 1] - ay
        dz = atom_coords[b, 2] - az
        rr = ra + rm_atom[b]
        if dx * dx + dy * dy + dz * dz < rr * rr:
            continue
        lb = atom_lmax[b]
        nsb = (lb + 1) * (lb + 1)
        _irregular(dx, dy, dz, la + lb, IR)
        for lm in range(nsa):
            s = 0.0
            base = lm * n_small
            for jk in range(nsb):
                p = base + jk
                s += Ssigned[b, jk] * (tab_coef[p] * IR[tab_LM[p]] + tab_coef[npidx + p] * IR[tab_LM[npidx + p]])
            acc[lm] += s
    for lm in range(nsa):
        if acc[lm] != 0.0:
            cuda.atomic.add(Lloc, (a, lm), acc[lm])


@cuda.jit(cache=True)
def far_local_blocks(Ssigned, S, atom_coords, atom_lmax, rm_atom, blk_atom_ptr, blk_atoms, n_small, npidx, tab_LM,
                     tab_coef, Lz, D):
    """
    The far field of one vector per block, kept apart by block: ``Lz[J, A, lm] = sum_{B in block J, far from A}
    sum_jk T_{lm,jk}(R_B - R_A) S[B, jk]`` and ``D[J, A] = sum_lm Lz[J, A, lm] S[A, lm]`` (``Ssigned`` as in
    :func:`far_local`). One thread per pair of a block ``J`` and a target atom ``A``, which owns ``Lz[J, A]``;
    block ``J`` has the atoms ``blk_atoms[blk_atom_ptr[J]:blk_atom_ptr[J + 1]]``.
    """
    idx = cuda.grid(1)
    natoms = Ssigned.shape[0]
    nblk = blk_atom_ptr.shape[0] - 1
    if idx >= nblk * natoms:
        return
    J = idx // natoms
    a = idx - J * natoms
    IR = cuda.local.array(_MAX_IRR, float64)
    acc = cuda.local.array(_MAX_SMALL, float64)
    la = atom_lmax[a]
    nsa = (la + 1) * (la + 1)
    for lm in range(n_small):
        acc[lm] = 0.0
    ax = atom_coords[a, 0]
    ay = atom_coords[a, 1]
    az = atom_coords[a, 2]
    ra = rm_atom[a]
    for q in range(blk_atom_ptr[J], blk_atom_ptr[J + 1]):
        b = blk_atoms[q]
        if b == a:
            continue
        dx = atom_coords[b, 0] - ax
        dy = atom_coords[b, 1] - ay
        dz = atom_coords[b, 2] - az
        rr = ra + rm_atom[b]
        if dx * dx + dy * dy + dz * dz < rr * rr:
            continue
        lb = atom_lmax[b]
        nsb = (lb + 1) * (lb + 1)
        _irregular(dx, dy, dz, la + lb, IR)
        for lm in range(nsa):
            s = 0.0
            base = lm * n_small
            for jk in range(nsb):
                p = base + jk
                s += Ssigned[b, jk] * (tab_coef[p] * IR[tab_LM[p]] + tab_coef[npidx + p] * IR[tab_LM[npidx + p]])
            acc[lm] += s
    d = 0.0
    for lm in range(n_small):
        Lz[J, a, lm] = acc[lm]
        d += acc[lm] * S[a, lm]
    D[J, a] = d


@cuda.jit(cache=True)
def ras_apply(dom_fn_ptr, dom_fn, own_n, w_off, W, r, z):
    """``z[own functions of block I] = W_I r[domain functions of I]``: one block per domain, a thread per row
    of ``W_I`` (striding when the block has more rows than threads)."""
    I = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    nth = cuda.blockDim.x
    p0 = dom_fn_ptr[I]
    n = dom_fn_ptr[I + 1] - p0
    k = own_n[I]
    o = w_off[I]
    for i in range(tid, k, nth):
        acc = 0.0
        base = o + i * n
        for j in range(n):
            acc += W[base + j] * r[dom_fn[p0 + j]]
        z[dom_fn[p0 + i]] = acc


def _fixed_width_table(pair_off, ent_LM, ent_coef):
    """The addition coefficients with two slots per pair (zero-padded): ``LM[w * n_pairs + p]``,
    ``coef[w * n_pairs + p]`` (as in the DF_algo=12 CUDA driver)."""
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


class SparseCoulombMetricGPU:
    """
    A :class:`pyfock.Integrals.coulomb_metric_sparse.SparseCoulombMetric` (built on the host) on the device:
    ``matvec`` takes and returns CuPy vectors over the working functions.
    """

    def __init__(self, host):
        if cp is None:
            raise ImportError('The GPU metric needs CuPy.')
        t0 = timer()
        self.host = host
        self.n = host.n
        self.naux = host.naux
        self.sao = host.sao
        self.natoms = host.natoms
        self.n_small = host.n_small
        if host.lmax > 6:
            raise ValueError('The GPU metric supports auxiliary shells up to l = 6.')
        if int(host.indptr[-1]) >= 2 ** 31:
            raise ValueError('The stored near field has ' + str(int(host.indptr[-1])) + ' elements; the sparse '
                             'matrices of the device are limited to 2^31 (about 2 million auxiliary functions '
                             'with def2-universal-jfit). Run the fit on the CPU.')
        self.stream = cp.cuda.get_current_stream()
        self.nb_stream = cuda.external_stream(self.stream.ptr)
        self.csr = cpsp.csr_matrix((cp.asarray(host.data), cp.asarray(host.indices),
                                    cp.asarray(host.indptr.astype(np.int32))), shape=(host.n, host.n))
        self.mom = cp.asarray(host.mom)
        self.fn_atom = cp.asarray(host.fn_atom)
        self.atom_coords = cp.asarray(host.atom_coords)
        self.atom_lmax = cp.asarray(host.atom_lmax)
        self.rm_atom = cp.asarray(host.rm_atom)
        self.sign = cp.asarray(host.sign)
        self.npidx, tab_LM, tab_coef = _fixed_width_table(*host.table)
        self.tab_LM = cp.asarray(tab_LM)
        self.tab_coef = cp.asarray(tab_coef)
        # the moments of the functions of an atom are summed with a sparse matrix: S = Mfa^T-like scatter
        # (rows: atoms x n_small, built as a CSR matrix natoms*n_small x n from mom)
        rows = (host.fn_atom[:, None] * host.n_small + np.arange(host.n_small)[None, :]).ravel()
        cols = np.repeat(np.arange(host.n), host.n_small)
        vals = host.mom.ravel()
        keep = vals != 0.0
        import scipy.sparse as sp
        Mh = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(host.natoms * host.n_small, host.n))
        self.Mop = cpsp.csr_matrix(Mh)                  # S.ravel() = Mop @ x ;  far part of y = Mop^T @ L.ravel()
        self.MopT = cpsp.csr_matrix(Mh.T.tocsr())
        # transformations between the Cartesian and the working functions (vectors), per angular momentum
        self._groups = []
        if host.sao:
            for l in range(host.lmax + 1):
                sel = np.flatnonzero(host.lsh == l)
                if sel.size == 0:
                    continue
                ncart = (l + 1) * (l + 2) // 2
                T = host.c2s[l, :2 * l + 1, :ncart]
                cart = host.off[sel][:, None] + np.arange(ncart)[None, :]
                sph = host.woff[sel][:, None] + np.arange(2 * l + 1)[None, :]
                self._groups.append((cp.asarray(np.ascontiguousarray(T)), cp.asarray(cart), cp.asarray(sph)))
        self.threads = 128
        self.stream.synchronize()
        self.timings = {'upload': timer() - t0, 'matvec_near': 0.0, 'matvec_far': 0.0}
        self.n_matvec = 0

    @property
    def memory_gb(self):
        return (self.csr.data.nbytes + self.csr.indices.nbytes + self.csr.indptr.nbytes + self.mom.nbytes
                + self.Mop.data.nbytes * 2 + self.Mop.indices.nbytes * 2) / 1e9

    def to_work(self, x):
        """``C x`` with ``sao`` (a vector that transforms like the integrals), device arrays."""
        x = cp.asarray(x, dtype=cp.float64)
        if not self.sao:
            return x
        out = cp.empty(self.n)
        for T, cart, sph in self._groups:
            out[sph] = x[cart] @ T.T
        return out

    def to_cart(self, c):
        """``C^T c`` with ``sao`` (coefficients), device arrays."""
        c = cp.asarray(c, dtype=cp.float64)
        if not self.sao:
            return c
        out = cp.empty(self.naux)
        for T, cart, sph in self._groups:
            out[cart] = c[sph] @ T
        return out

    def matvec(self, x):
        """``V x`` on the device (new array)."""
        t0 = timer()
        y = self.csr @ x
        self.stream.synchronize()
        t1 = timer()
        S = (self.Mop @ x).reshape(self.natoms, self.n_small)
        S *= self.sign[None, :]
        Lloc = cp.zeros((self.natoms, self.n_small))
        if self.natoms > 1:
            far_local[self.natoms, self.threads, self.nb_stream](
                cuda.as_cuda_array(S, sync=False), cuda.as_cuda_array(self.atom_coords, sync=False),
                cuda.as_cuda_array(self.atom_lmax, sync=False), cuda.as_cuda_array(self.rm_atom, sync=False),
                self.n_small, self.npidx, cuda.as_cuda_array(self.tab_LM, sync=False),
                cuda.as_cuda_array(self.tab_coef, sync=False), cuda.as_cuda_array(Lloc, sync=False))
            y += self.MopT @ Lloc.ravel()
        self.stream.synchronize()
        t2 = timer()
        self.timings['matvec_near'] += t1 - t0
        self.timings['matvec_far'] += t2 - t1
        self.n_matvec += 1
        return y


class RestrictedSchwarzGPU:
    """A :class:`pyfock.Integrals.coulomb_metric_solver.RestrictedSchwarz` (built on the host) on the device."""

    def __init__(self, host):
        self.host = host
        self.stream = cp.cuda.get_current_stream()
        self.nb_stream = cuda.external_stream(self.stream.ptr)
        self.dom_fn_ptr = cp.asarray(host.dom_fn_ptr)
        self.dom_fn = cp.asarray(host.dom_fn)
        self.own_n = cp.asarray(host.own_n)
        self.w_off = cp.asarray(host.w_off)
        self.W = cp.asarray(host.W)
        self.nblocks = host.nblocks
        self.n = int(host.metric.n)
        # a thread per row; blocks with more rows than threads stride
        self.threads = int(min(1024, max(32, 32 * ((int(host.own_n.max()) + 31) // 32)))) if host.nblocks else 32
        self.timings = {'apply': 0.0}

    @property
    def memory_gb(self):
        return (self.W.nbytes + self.dom_fn.nbytes) / 1e9

    def apply(self, r):
        t0 = timer()
        z = cp.empty(self.n)
        ras_apply[self.nblocks, self.threads, self.nb_stream](
            cuda.as_cuda_array(self.dom_fn_ptr, sync=False), cuda.as_cuda_array(self.dom_fn, sync=False),
            cuda.as_cuda_array(self.own_n, sync=False), cuda.as_cuda_array(self.w_off, sync=False),
            cuda.as_cuda_array(self.W, sync=False), cuda.as_cuda_array(r, sync=False),
            cuda.as_cuda_array(z, sync=False))
        self.stream.synchronize()
        self.timings['apply'] += timer() - t0
        return z


class ChargeDeflationGPU:
    """
    :class:`pyfock.Integrals.coulomb_metric_solver.ChargeDeflation` on the device. The coarse vectors and the
    near-field parts come from the host (``ChargeDeflation(..., far=False)``); the far fields of the coarse
    vectors are evaluated on the device (:func:`far_local_blocks`) and stay there (blocks x atoms x moments);
    the coarse matrix, which has one row per block, is factored on the host and its inverse uploaded.
    The coarse space is left out (``ok`` False) when its far fields would take more than half of the free
    device memory.
    """

    def __init__(self, host, metric):
        import scipy.linalg
        import scipy.sparse as sp
        t0 = timer()
        self.metric = metric
        self.nblocks = nblk = int(host.nblocks)
        self.memory_gb = host.memory_gb
        self.ok = False
        self.reason = host.reason
        self.Lz = None
        self.block_condition = host.block_condition
        self.timings = {'total': 0.0, 'apply': 0.0}
        if host.Z is None or host.reason:
            return
        natoms = int(metric.natoms)
        n_small = int(metric.n_small)
        n = int(metric.n)
        need = nblk * natoms * (n_small + 2) * 8
        free = cp.cuda.Device().mem_info[0] + cp.get_default_memory_pool().free_bytes()
        if need > 0.5 * free:
            self.reason = ('the far field of the coarse vectors would need ' + format(need / 1e9, '.1f')
                           + ' GB of ' + format(free / 1e9, '.1f') + ' GB free device memory')
            return
        self.Z = cp.asarray(host.Z)
        self.fn_block = cp.asarray(host.fn_block)
        self.R = cpsp.csr_matrix(sp.csr_matrix((host.Z, (host.fn_block, np.arange(n))), shape=(nblk, n)))
        self.NZ = cpsp.csr_matrix((cp.asarray(host.nz_vals), cp.asarray(host.nz_cols),
                                   cp.asarray(host.nz_ptr.astype(np.int32))), shape=(n, nblk))
        S = cp.ascontiguousarray((metric.Mop @ self.Z).reshape(natoms, n_small))
        Ssigned = cp.ascontiguousarray(S * metric.sign[None, :])
        ab = np.asarray(host.atom_block, dtype=np.int64)
        blk_atoms = cp.asarray(np.ascontiguousarray(np.argsort(ab, kind='stable'), dtype=np.int64))
        ptr = np.zeros(nblk + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(np.bincount(ab, minlength=nblk))
        blk_atom_ptr = cp.asarray(ptr)
        self.Lz = cp.empty((nblk, natoms, n_small))
        D = cp.empty((nblk, natoms))
        threads = 128
        nwork = nblk * natoms
        far_local_blocks[(nwork + threads - 1) // threads, threads, metric.nb_stream](
            cuda.as_cuda_array(Ssigned, sync=False), cuda.as_cuda_array(S, sync=False),
            cuda.as_cuda_array(metric.atom_coords, sync=False), cuda.as_cuda_array(metric.atom_lmax, sync=False),
            cuda.as_cuda_array(metric.rm_atom, sync=False), cuda.as_cuda_array(blk_atom_ptr, sync=False),
            cuda.as_cuda_array(blk_atoms, sync=False), n_small, metric.npidx,
            cuda.as_cuda_array(metric.tab_LM, sync=False), cuda.as_cuda_array(metric.tab_coef, sync=False),
            cuda.as_cuda_array(self.Lz, sync=False), cuda.as_cuda_array(D, sync=False))
        # E = Z^T V Z: the near part from the host, the far part E[I, J] = sum_{A in I} D[J, A]
        member = cpsp.csr_matrix(sp.csr_matrix((np.ones(natoms), (ab, np.arange(natoms))), shape=(nblk, natoms)))
        # (in C order: `asnumpy` of any other array makes the default stream the current one, CuPy 13.6)
        E = host.E_near + cp.asnumpy(cp.ascontiguousarray(member @ cp.ascontiguousarray(D.T)))
        del D
        E = 0.5 * (E + E.T)
        try:
            factor = scipy.linalg.cho_factor(E, lower=True, check_finite=True)
        except (scipy.linalg.LinAlgError, ValueError):
            self.reason = 'the coarse matrix is not positive definite'
            self.Lz = None
            return
        Einv = scipy.linalg.cho_solve(factor, np.eye(nblk), check_finite=False)
        self.E = E
        self.Einv = cp.asarray(0.5 * (Einv + Einv.T))
        self._Lz2 = self.Lz.reshape(nblk, natoms * n_small)
        self.ok = True
        metric.stream.synchronize()
        self.timings['total'] = timer() - t0

    @property
    def device_memory_gb(self):
        if not self.ok:
            return 0.0
        return (self.Lz.nbytes + self.Einv.nbytes + self.NZ.data.nbytes + self.NZ.indices.nbytes
                + self.R.data.nbytes * 2 + self.Z.nbytes) / 1e9

    def describe(self):
        from .coulomb_metric_solver import _describe_coarse
        return _describe_coarse(self)

    def restrict(self, v):
        """``Z^T v``."""
        return self.R @ v

    def solve(self, t):
        """``E^-1 t``."""
        return self.Einv @ t

    def prolong(self, y):
        """``Z y``."""
        return self.Z * y[self.fn_block]

    def image(self, y):
        """``V Z y`` from the stored near and far fields of the coarse vectors."""
        t0 = timer()
        out = self.NZ @ y
        out += self.metric.MopT @ (y @ self._Lz2)
        self.metric.stream.synchronize()
        self.timings['apply'] += timer() - t0
        return out
