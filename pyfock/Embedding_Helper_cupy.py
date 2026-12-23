"""
GPU counterparts of the shared machinery of the embedding modules (:mod:`pyfock.Embedding_Helper`):
the density-fitted Coulomb term of a sum of subsystem densities on the device (:class:`DensityFitGPU`),
DIIS on device arrays (:class:`DIISGPU`), the linear algebra of one subsystem (:class:`OrbitalSpaceGPU`)
and of many small subsystem blocks batched over subsystems of equal size (:class:`BlockSpacesGPU`), the
one-electron blocks of all subsystems, and the Harris energy of the converged subsystem densities
(:func:`harris_energy_cupy`). Used by :class:`pyfock.sDFT` and :class:`pyfock.FDE` with ``use_gpu=True``.

The arithmetic follows the CPU classes: the same metric (``Integrals.mmd_2c2e_symm``, evaluated on the
host and uploaded once), the same three-center plans (DF_algo=12; ``shell_groups`` for the pairs within
the subsystems), the same orthogonalizers (computed on the host from the same overlap blocks) and the same
DIIS, so that the energies of a GPU run agree with those of the CPU run to the rounding of the different
summation orders (cuSOLVER's Cholesky factor and Jacobi eigensolver against LAPACK's, atomic additions in
the grid and Coulomb passes).
"""
from timeit import default_timer as timer

import numpy as np
import scipy.linalg

try:
    import cupy as cp
    from cupy_backends.cuda.libs import cublas as _cublas
    from cupy_backends.cuda.libs import cusolver as _cusolver
except Exception:                       # pragma: no cover - CPU-only install
    cp = None
    _cublas = None
    _cusolver = None

from . import Integrals
from . import Embedding_Helper as EH
from .Basis import Basis
from .Basis_cupy import spherical_projection_inplace_cupy, spherical_complement_add_inplace_cupy

__all__ = ['cholesky_inplace_cupy', 'cholesky_solve_cupy', 'DensityFitGPU', 'DensityFitSparseGPU', 'DIISGPU',
           'OrbitalSpaceGPU', 'BlockSpacesGPU', 'block_one_electron_cupy', 'harris_energy_cupy', 'inner_product',
           'double_precision_is_fast', 'release_reserved_memory']


def release_reserved_memory():
    """
    Give the device memory back that no array uses: the stacks of the kernels and the unused blocks of CuPy's pool.

    The driver reserves the stack of the most demanding kernel for every thread the device can hold and keeps it: 4 GB
    on an A100 after the nuclear attraction integrals, 11 GB after a grid with ``partition_radius``. Setting the limit
    of the stack to CUDA's initial value frees that memory; a kernel that needs more gets it when it is launched. The
    unused blocks of the pool are freed too, because that launch fails when the pool holds all the remaining memory.
    Called between the setup and the cycles of ``sDFT``, and before and during its Harris step.
    """
    runtime = cp.cuda.runtime
    runtime.deviceSynchronize()
    if runtime.deviceGetLimit(runtime.cudaLimitStackSize) > 1024:
        runtime.deviceSetLimit(runtime.cudaLimitStackSize, 1024)
    cp.get_default_memory_pool().free_all_blocks()


def double_precision_is_fast():
    """Whether the current GPU runs double precision at least at a quarter of its single-precision rate
    (data-centre cards such as the A100: 1/2; GeForce cards: 1/64), i.e. whether double-precision setup work
    (the Becke partitioning of the grid, the Coulomb metric) is better done on the device than on the host."""
    try:
        return int(cp.cuda.Device().attributes.get('SingleToDoublePrecisionPerfRatio', 64)) <= 4
    except Exception:                               # pragma: no cover
        return False


def block_one_electron_cupy(basis, mol, block_ptr, schwarz_screening=True, ncores=1):
    """
    The one-electron blocks of :func:`pyfock.Integrals.block_one_electron.block_one_electron` (same arguments,
    same flat layout), with the expensive part on the device: the overlap, kinetic-energy and Schwarz factors
    of the pairs within the blocks are computed on the host (their pass of the CPU routine, a small part of
    its time), the attraction of every pair by all nuclei on the device (the kernel of
    ``Integrals.nuc_mat_symm_cupy`` for the pairs within the blocks,
    :func:`pyfock.Integrals.nuc_mat_symm_cupy.nuc_blocks_cupy`).
    Returns ``(S, T, Q)`` as host arrays and ``V`` as a device array (flat blocks).
    """
    from .Integrals import block_one_electron as B1
    from .Integrals.df_algo10_helpers import pack_basis_arrays
    import numba
    block_ptr = np.asarray(block_ptr, dtype=np.int64)
    blk_n = np.ascontiguousarray(np.diff(block_ptr))
    blk_bf0 = np.ascontiguousarray(block_ptr[:-1])
    blk_off = np.zeros(blk_n.shape[0], dtype=np.int64)
    blk_off[1:] = np.cumsum(blk_n ** 2)[:-1]
    size = int(np.sum(blk_n ** 2))
    tri = {}
    items_i, items_j, items_b = [], [], []
    for I, n in enumerate(blk_n.tolist()):
        if n not in tri:
            tri[n] = np.tril_indices(n)
        r, c = tri[n]
        items_i.append(r)
        items_j.append(c)
        items_b.append(np.full(r.shape[0], I, dtype=np.int64))
    item_i = np.ascontiguousarray(np.concatenate(items_i), dtype=np.int64)
    item_j = np.ascontiguousarray(np.concatenate(items_j), dtype=np.int64)
    item_b = np.ascontiguousarray(np.concatenate(items_b), dtype=np.int64)
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(nthreads)
    S = np.empty(size)
    T = np.empty(size)
    Q = np.empty(size)
    B1._block_kernel_stq(*pack_basis_arrays(basis), item_b, item_i, item_j, blk_bf0, blk_n, blk_off, 8,
                         np.zeros(1, dtype=np.int64), nthreads, S, T, Q)
    # the attraction by all nuclei of the same work items (the lower triangles of the blocks) on the device,
    # written to both orders of every pair in the flat layout: no matrix of the whole basis
    from .Integrals.nuc_mat_symm_cupy import nuc_blocks_cupy
    n_of = blk_n[item_b]
    off_of = blk_off[item_b]
    stream = cp.cuda.get_current_stream()
    try:
        V = nuc_blocks_cupy(basis, mol, blk_bf0[item_b] + item_i, blk_bf0[item_b] + item_j,
                            off_of + item_i * n_of + item_j, off_of + item_j * n_of + item_i, size,
                            Q=Q if schwarz_screening else None, cp_stream=stream)
    finally:
        stream.use()
    stream.synchronize()
    return S, T, V, Q


def inner_product(a, b):
    """``sum(a * b)`` of two CuPy arrays as a Python float, reduced along rows first (a reduction of a whole
    array to a scalar runs in a single thread block without CUB)."""
    a = a.ravel()
    b = b.ravel()
    n = a.shape[0]
    if n <= 65536:
        return float(cp.dot(a, b))
    rows = -(-n // 1024)
    pad = rows * 1024 - n
    if pad:
        a = cp.concatenate((a, cp.zeros(pad, dtype=a.dtype)))
        b = cp.concatenate((b, cp.zeros(pad, dtype=b.dtype)))
    return float((a.reshape(rows, 1024) * b.reshape(rows, 1024)).sum(axis=1).sum())


# ---------------------------------------------------------------------------------------
# Cholesky factorization of the fit metric, in place
# ---------------------------------------------------------------------------------------
def cholesky_inplace_cupy(A):
    """
    Cholesky factorization of the symmetric positive definite CuPy matrix ``A`` (C-contiguous) in its own
    memory (cuSOLVER ``potrf``, no copy of the matrix: 14 GB for 42 000 auxiliary functions). Returns the
    F-contiguous view ``L`` of the same memory whose lower triangle is the factor (``A = L L^T``; its upper
    triangle still holds the matrix and is never read), for :func:`cholesky_solve_cupy`.
    """
    if not A.flags.c_contiguous or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('A must be a square C-contiguous matrix.')
    n = int(A.shape[0])
    if A.dtype != cp.float64:
        raise ValueError('A must be float64.')
    handle = cp.cuda.device.get_cusolver_handle()
    _cusolver.setStream(handle, cp.cuda.get_current_stream().ptr)
    uplo = _cublas.CUBLAS_FILL_MODE_LOWER
    lwork = _cusolver.dpotrf_bufferSize(handle, uplo, n, A.data.ptr, n)
    work = cp.empty(max(int(lwork), 1), dtype=cp.float64)
    info = cp.zeros((), dtype=cp.int32)
    # the column-major view of the (symmetric) C-contiguous matrix is the matrix itself
    _cusolver.dpotrf(handle, uplo, n, A.data.ptr, n, work.data.ptr, int(lwork), info.data.ptr)
    if int(info) != 0:
        raise np.linalg.LinAlgError('The Coulomb metric is not positive definite (cuSOLVER potrf info '
                                    + str(int(info)) + ').')
    del work
    return A.T


def cholesky_solve_cupy(L, b):
    """Solve ``L L^T x = b`` with the factor of :func:`cholesky_inplace_cupy` (two triangular solves)."""
    from cupyx.scipy.linalg import solve_triangular
    handle = cp.cuda.device.get_cublas_handle()
    _cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
    y = solve_triangular(L, cp.asarray(b, dtype=cp.float64), trans='N', lower=True)
    return solve_triangular(L, y, trans='T', lower=True, overwrite_b=True)


# ---------------------------------------------------------------------------------------
# Coulomb term with density fitting on the device
# ---------------------------------------------------------------------------------------
class DensityFitGPU:
    """
    Density-fitted Coulomb term of a density that is the sum of subsystem densities, on the device: the
    GPU counterpart of :class:`pyfock.Embedding_Helper.DensityFit` (same fit, same plans).

    The metric is evaluated on the host with ``Integrals.mmd_2c2e_symm`` (the routine of the CPU path, on
    the threads Numba uses), uploaded once and factorized on the device in its own memory; every iteration
    costs two triangular solves with the factor, the ``gamma`` and ``J`` passes of the GPU driver of
    DF_algo=12 (:mod:`pyfock.Integrals.df_algo12_helpers_cupy`) on dense device matrices.
    """

    def __init__(self, auxbasis, sao=False, threshold_schwarz=1e-9, strict_schwarz=True, multipole_options=None,
                 max_memory_ints3c2e=None, verbose=True, metric=None):
        if metric is None:
            metric = 'device' if double_precision_is_fast() else 'host'
        if metric not in ('host', 'device'):
            raise ValueError("metric must be 'host' or 'device'.")
        self.metric_on = metric
        self.auxbasis = auxbasis
        self.sao = bool(sao)
        self.threshold_schwarz = float(threshold_schwarz)
        self.strict_schwarz = bool(strict_schwarz)
        self.multipole_options = dict(multipole_options or {})
        self.max_memory_ints3c2e = max_memory_ints3c2e
        self.timings = {'metric': 0.0, 'cholesky': 0.0, 'plans': 0.0, 'gamma': 0.0, 'solve': 0.0, 'J': 0.0}
        t0 = timer()
        stream = cp.cuda.get_current_stream()
        if metric == 'host':
            V = Integrals.mmd_2c2e_symm(auxbasis)
            if self.sao:
                # as in Embedding_Helper.DensityFit: projected in place, its null space filled with the
                # identity (positive definite, the same fit)
                auxbasis.spherical_projection_inplace(V)
                self.sqrt_diag = np.sqrt(np.abs(np.diag(V) + 1e-12))
                auxbasis.spherical_complement_add_inplace(V)
            else:
                self.sqrt_diag = np.sqrt(np.abs(np.diag(V)))
            Vd = cp.asarray(np.ascontiguousarray(V))
            del V
        else:
            try:
                Vd = Integrals.rys_2c2e_symm_cupy(auxbasis, cp_stream=stream)
            finally:
                stream.use()
            Vd = cp.ascontiguousarray(Vd)
            if self.sao:
                spherical_projection_inplace_cupy(Vd, auxbasis)
                self.sqrt_diag = cp.asnumpy(cp.sqrt(cp.abs(cp.diagonal(Vd) + 1e-12)))
                spherical_complement_add_inplace_cupy(Vd, auxbasis)
            else:
                self.sqrt_diag = cp.asnumpy(cp.sqrt(cp.abs(cp.diagonal(Vd))))
        self.naux = int(Vd.shape[0])
        stream.synchronize()
        self.timings['metric'] = timer() - t0
        t0 = timer()
        self._factor = cholesky_inplace_cupy(Vd)
        del Vd
        cp.cuda.get_current_stream().synchronize()
        self.timings['cholesky'] = timer() - t0
        if verbose:
            print('Density fitting (GPU): ' + str(self.naux) + ' auxiliary functions; two-center integrals ('
                  + ('host, McMurchie-Davidson' if metric == 'host' else 'device, Rys quadrature') + ') '
                  + format(self.timings['metric'], '.2f') + ' s, Cholesky factorization (device) '
                  + format(self.timings['cholesky'], '.2f') + ' s.', flush=True)

    @property
    def memory_gb(self):
        return self.naux * self.naux * 8 / 1e9

    def make_plan(self, basis, sqrt_ints4c2e_diag=None, shell_groups=None, verbose=True, blocks=False):
        """Three-center plan of ``basis`` with the auxiliary basis on the device (see
        :meth:`pyfock.Embedding_Helper.DensityFit.make_plan`)."""
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        if sqrt_ints4c2e_diag is None:
            if blocks:
                raise ValueError('blocks=True needs the Schwarz factors of the blocks.')
            sqrt_ints4c2e_diag = EH.schwarz_factors(basis)
        plan = df12g.build_plan_cupy(basis, self.auxbasis, sqrt_ints4c2e_diag, self.sqrt_diag, self.threshold_schwarz,
                                     self.strict_schwarz, sao=self.sao, max_memory_gb=self.max_memory_ints3c2e,
                                     options=self.multipole_options, shell_groups=shell_groups, blocks=blocks)
        self.timings['plans'] += timer() - t0
        if verbose:
            print(plan.summary(), flush=True)
        return plan

    def gamma(self, plan, dmat):
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        g = df12g.gamma_from_plan_cupy(plan, dmat)
        self.timings['gamma'] += timer() - t0
        return g

    def solve(self, gamma):
        t0 = timer()
        c = cholesky_solve_cupy(self._factor, gamma)
        cp.cuda.get_current_stream().synchronize()
        self.timings['solve'] += timer() - t0
        return c

    def energy(self, gamma, coeff):
        """Fitted Coulomb energy ``gamma . c / 2`` for the coefficients ``coeff = solve(gamma)``."""
        return 0.5 * inner_product(gamma, coeff)

    def J(self, plan, coeff):
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        J = df12g.J_from_plan_cupy(plan, coeff)
        self.timings['J'] += timer() - t0
        return J

    def release(self):
        """Free the device memory of the factor."""
        self._factor = None


class DensityFitSparseGPU:
    """
    :class:`pyfock.Embedding_Helper.DensityFitSparse` on the device: the same sparse metric and the same local
    inverses of the preconditioner (built on the host with the routines of the CPU path and uploaded once), the
    applications of the metric, the preconditioner and the solver itself on the GPU
    (:mod:`pyfock.Integrals.coulomb_metric_sparse_cupy`), the three-center passes of the GPU driver of
    DF_algo=12. The interface is that of :class:`DensityFitGPU`.
    """

    def __init__(self, auxbasis, atom_groups=None, sao=False, threshold_schwarz=1e-9, strict_schwarz=True,
                 multipole_options=None, max_memory_ints3c2e=None, verbose=True, precision=None,
                 overlap_radius=None, overlap_lmax=None, tol=None, max_directions=600, direct_below=None,
                 coarse=True, coarse_memory=None, max_iterations=None):
        from .Integrals import coulomb_metric_sparse as cms
        from .Integrals import coulomb_metric_solver as cmsolve
        from .Integrals import coulomb_metric_sparse_cupy as cmsg
        self.auxbasis = auxbasis
        self.sao = bool(sao)
        self.threshold_schwarz = float(threshold_schwarz)
        self.strict_schwarz = bool(strict_schwarz)
        self.multipole_options = dict(multipole_options or {})
        self.max_memory_ints3c2e = max_memory_ints3c2e
        self.timings = {'metric': 0.0, 'cholesky': 0.0, 'plans': 0.0, 'gamma': 0.0, 'solve': 0.0, 'J': 0.0}
        stream = cp.cuda.get_current_stream()
        t0 = timer()
        host = cms.SparseCoulombMetric(auxbasis, sao=self.sao,
                                       precision=cms.DEFAULT_PRECISION if precision is None else precision)
        self.naux = int(host.naux)
        self.sqrt_diag = np.sqrt(np.abs(host.diag_cart + (1e-12 if self.sao else 0.0)))
        self.metric = cmsg.SparseCoulombMetricGPU(host)
        self.timings['metric'] = timer() - t0
        t0 = timer()
        direct_below = cmsolve.DEFAULT_DIRECT_BELOW if direct_below is None else int(direct_below)
        if atom_groups is None or host.n <= direct_below:
            blocks = np.zeros(host.natoms, dtype=np.int64)
        else:
            atom_groups = np.asarray(atom_groups, dtype=np.int64)
            first_shell = host.atom_shells[host.atom_shell_ptr[:-1]]
            mol_atom = np.asarray(auxbasis.bfs_atoms, dtype=np.int64)[host.off[first_shell]]
            blocks = atom_groups[mol_atom]
        pre = cmsolve.RestrictedSchwarz(
            host, blocks,
            overlap_radius=cmsolve.DEFAULT_OVERLAP_RADIUS if overlap_radius is None else overlap_radius,
            overlap_lmax=cmsolve.DEFAULT_OVERLAP_LMAX if overlap_lmax is None else overlap_lmax)
        self.precond = cmsg.RestrictedSchwarzGPU(pre)
        description = host.describe() + ', ' + format(self.timings['metric'], '.2f') + ' s; ' + pre.describe()
        self.coarse = None
        self.block_condition = None
        if coarse and pre.nblocks > 1:
            space = cmsg.ChargeDeflationGPU(
                cmsolve.ChargeDeflation(
                    host, pre, far=False,
                    max_memory_gb=cmsolve.DEFAULT_COARSE_MEMORY if coarse_memory is None else coarse_memory),
                self.metric)
            description += ', ' + space.describe()
            self.block_condition = space.block_condition
            if space.ok:
                self.coarse = space
            if self.block_condition is not None and self.block_condition > cmsolve.ILL_CONDITIONED:
                description += (
                    '. WARNING: the metric of a block has the condition number '
                    + format(self.block_condition, '.1e') + ', beyond what the iterative fit handles reliably ('
                    + format(cmsolve.ILL_CONDITIONED, '.0e') + '); use spherical auxiliary functions (sao) or the '
                    'dense fit')
        # the host copies of the two large arrays are not needed any more
        host.data = None
        host.indices = None
        pre.W = None
        self.solver = cmsolve.MetricSolver(
            self.metric.matvec, self.precond.apply, self.metric.n,
            tol=cmsolve.DEFAULT_TOLERANCE if tol is None else tol, max_directions=max_directions, xp=cp,
            coarse=self.coarse,
            max_iterations=cmsolve.DEFAULT_MAX_ITERATIONS if max_iterations is None else int(max_iterations))
        stream.synchronize()
        self.timings['cholesky'] = timer() - t0
        self._correction = 0.0
        if verbose:
            print('Density fitting (iterative, GPU): ' + description + ', ' + format(self.timings['cholesky'], '.2f')
                  + ' s.', flush=True)

    @property
    def memory_gb(self):
        return (self.metric.memory_gb + self.precond.memory_gb
                + (0.0 if self.coarse is None else self.coarse.device_memory_gb))

    def make_plan(self, basis, sqrt_ints4c2e_diag=None, shell_groups=None, verbose=True, blocks=False):
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        if sqrt_ints4c2e_diag is None:
            if blocks:
                raise ValueError('blocks=True needs the Schwarz factors of the blocks.')
            sqrt_ints4c2e_diag = EH.schwarz_factors(basis)
        plan = df12g.build_plan_cupy(basis, self.auxbasis, sqrt_ints4c2e_diag, self.sqrt_diag, self.threshold_schwarz,
                                     self.strict_schwarz, sao=self.sao, max_memory_gb=self.max_memory_ints3c2e,
                                     options=self.multipole_options, shell_groups=shell_groups, blocks=blocks)
        self.timings['plans'] += timer() - t0
        if verbose:
            print(plan.summary(), flush=True)
        return plan

    def gamma(self, plan, dmat):
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        g = df12g.gamma_from_plan_cupy(plan, dmat)
        self.timings['gamma'] += timer() - t0
        return g

    def solve(self, gamma):
        t0 = timer()
        g = self.metric.to_work(gamma)
        x, r = self.solver.solve(g)
        self._correction = 0.5 * float(cp.dot(x, r))
        c = self.metric.to_cart(x)
        cp.cuda.get_current_stream().synchronize()
        self.timings['solve'] += timer() - t0
        return c

    def energy(self, gamma, coeff):
        """The robust fitted Coulomb energy of the coefficients of the last :meth:`solve` (see
        :meth:`pyfock.Embedding_Helper.DensityFitSparse.energy`)."""
        return 0.5 * inner_product(gamma, coeff) + self._correction

    def J(self, plan, coeff):
        from .Integrals import df_algo12_helpers_cupy as df12g
        t0 = timer()
        J = df12g.J_from_plan_cupy(plan, coeff)
        self.timings['J'] += timer() - t0
        return J

    def solver_summary(self):
        if self.solver is None:
            return self._summary
        s = self.solver
        m = self.metric
        return ('Fitting equations: ' + str(sum(s.iterations)) + ' iterations in ' + str(len(s.iterations))
                + ' solves (' + ', '.join(str(i) for i in s.iterations) + '), ' + str(s.n_matvec)
                + ' applications of the metric (near field ' + format(m.timings['matvec_near'], '.2f')
                + ' s, multipoles ' + format(m.timings['matvec_far'], '.2f') + ' s), preconditioner '
                + format(self.precond.timings['apply'], '.2f') + ' s, '
                + ('' if self.coarse is None else 'coarse space ' + format(self.coarse.timings['apply'], '.2f')
                   + ' s, ')
                + 'orthogonalization '
                + format(s.timings['orthogonalization'] + s.timings['projection'], '.2f') + ' s; '
                + str(s.m) + ' directions kept')

    def release(self):
        """Free the device memory of the metric, the preconditioner, the coarse space and the stored
        directions."""
        if self.solver is None:
            return
        self._summary = self.solver_summary()
        self.metric = None
        self.precond = None
        self.coarse = None
        self.solver = None


# ---------------------------------------------------------------------------------------
# DIIS
# ---------------------------------------------------------------------------------------
class DIISGPU:
    """:class:`pyfock.Embedding_Helper.DIIS` on CuPy arrays (the small linear system on the host)."""

    def __init__(self, space=6):
        self.space = int(space)
        self.F = []
        self.e = []
        self._B = {}

    def reset(self):
        self.F = []
        self.e = []
        self._B = {}

    def extrapolate(self, F, err):
        self.F.append(cp.array(F, copy=True))
        self.e.append(cp.array(err, copy=True).ravel())
        if len(self.F) > self.space:
            self.F.pop(0)
            self.e.pop(0)
        n = len(self.F)
        if n == 1:
            return F
        B = np.zeros((n + 1, n + 1))
        B[-1, :] = -1.0
        B[:, -1] = -1.0
        B[-1, -1] = 0.0
        for i in range(n):
            for j in range(i + 1):
                B[i, j] = B[j, i] = inner_product(self.e[i], self.e[j])
        rhs = np.zeros(n + 1)
        rhs[-1] = -1.0
        try:
            c = scipy.linalg.solve(B, rhs)
        except (scipy.linalg.LinAlgError, ValueError):
            self.F = self.F[-1:]
            self.e = self.e[-1:]
            return F
        if not np.all(np.isfinite(c)):
            self.F = self.F[-1:]
            self.e = self.e[-1:]
            return F
        out = c[0] * self.F[0]
        for i in range(1, n):
            out = out + c[i] * self.F[i]
        return out


# ---------------------------------------------------------------------------------------
# Linear algebra of one subsystem
# ---------------------------------------------------------------------------------------
class OrbitalSpaceGPU:
    """:class:`pyfock.Embedding_Helper.OrbitalSpace` with the matrices on the device: the orthogonalizer is
    computed on the host from the same overlap matrix (so it is the CPU's), the Kohn-Sham matrices are
    diagonalized with cuSOLVER."""

    def __init__(self, basis, S, sao=False, lindep=1e-7):
        cpu = EH.OrbitalSpace(basis, np.asarray(S), sao=sao, lindep=lindep)
        self.basis = basis
        self.sao = bool(sao)
        self.n = cpu.n
        self.S = cp.asarray(cpu.S)
        self.X = cp.asarray(cpu.X)
        self.cpu = cpu
        if self.sao:
            self.c2s = cp.asarray(basis.cart2sph_basis())
            self.s2c = cp.asarray(basis.sph2cart_basis())

    def work(self, A_cao):
        """Operator matrix CAO -> working representation: ``C A C^T`` in SAO mode (as ``OrbitalSpace.work``)."""
        if not self.sao:
            return A_cao
        return self.c2s @ A_cao @ self.c2s.T

    def density_to_cao(self, D_work):
        """Density matrix working -> CAO representation: ``C^T D C`` in SAO mode (as
        ``OrbitalSpace.density_to_cao``; not the inverse of :meth:`work`)."""
        if not self.sao:
            return D_work
        return self.c2s.T @ D_work @ self.c2s

    def density_to_work(self, D_cao):
        """Density matrix CAO -> working representation: ``C^+^T D C^+`` in SAO mode (``C^+ =
        sph2cart_basis()``; the inverse of :meth:`density_to_cao`)."""
        if not self.sao:
            return D_cao
        return self.s2c.T @ D_cao @ self.s2c

    def diagonalize(self, F_work, nocc):
        Fo = self.X.T @ F_work @ self.X
        eps, c = cp.linalg.eigh(Fo)
        C = self.X @ c
        Cocc = C[:, :nocc]
        return eps, C, 2.0 * (Cocc @ Cocc.T)

    def diis_error(self, F_work, D_work):
        FDS = F_work @ D_work @ self.S
        return self.X.T @ (FDS - FDS.T) @ self.X

    def density_factor(self, C_work, nocc):
        L = np.sqrt(2.0) * C_work[:, :nocc]
        if not self.sao:
            return cp.ascontiguousarray(L)
        return cp.ascontiguousarray(self.c2s.T @ L)


class BlockSpacesGPU:
    """
    The device counterpart of ``sDFT._BlockSpaces``: the linear algebra of many small subsystem blocks,
    batched over the subsystems with the same numbers of basis functions and of occupied orbitals (all
    molecules of a water cluster form one batch). The orthogonalizers are computed on the host exactly as on
    the CPU; the stacked matrix products run as batched cuBLAS calls and the diagonalizations as one batched
    cuSOLVER call per batch (``syevjBatched`` for blocks of up to 32 functions).
    """

    def __init__(self, cpu_spaces, ptr):
        self.cpu = cpu_spaces
        self.sao = cpu_spaces.sao
        self.nsub = cpu_spaces.nsub
        self.groups = []
        ptr = np.asarray(ptr, dtype=np.int64)
        for g in cpu_spaces.groups:
            nc = int(g['nc'])
            idx = ptr[g['members']][:, None] + np.arange(nc * nc)[None, :]
            d = {'members': g['members'], 'nc': nc, 'nw': int(g['nw']), 'm': int(g['m']), 'nocc': int(g['nocc']),
                 'S': cp.asarray(g['S']), 'X': cp.asarray(g['X']), 'idx': cp.asarray(idx.ravel())}
            d['Xt'] = cp.ascontiguousarray(d['X'].transpose(0, 2, 1))
            if self.sao:
                d['T'] = cp.asarray(g['T'])
                d['P'] = cp.asarray(g['P'])
            self.groups.append(d)

    def gather(self, flat):
        """Flat CAO blocks (device) -> list of stacks ``(members, nc, nc)``."""
        return [flat[g['idx']].reshape(-1, g['nc'], g['nc']) for g in self.groups]

    def scatter(self, stacks, size):
        flat = cp.empty(size)
        for g, A in zip(self.groups, stacks):
            flat[g['idx']] = A.reshape(-1)
        return flat

    def work(self, stacks):
        """Operator matrices CAO -> working representation: ``T A T^T`` per block in SAO mode."""
        if not self.sao:
            return stacks
        return [cp.matmul(cp.matmul(g['T'], A), g['T'].transpose(0, 2, 1)) for g, A in zip(self.groups, stacks)]

    def density_to_work(self, stacks):
        """Density matrices CAO -> working representation: ``P^T D P`` per block in SAO mode (``P = pinv(T)``,
        the inverse of :meth:`density_to_cao`)."""
        if not self.sao:
            return stacks
        return [cp.matmul(cp.matmul(g['P'].transpose(0, 2, 1), A), g['P']) for g, A in zip(self.groups, stacks)]

    def density_to_cao(self, stacks):
        """Density matrices working -> CAO representation: ``T^T D T`` per block in SAO mode (not the inverse
        of :meth:`work`)."""
        if not self.sao:
            return stacks
        return [cp.matmul(cp.matmul(g['T'].transpose(0, 2, 1), A), g['T']) for g, A in zip(self.groups, stacks)]

    def diis_error(self, F, D):
        out = []
        for g, Fg, Dg in zip(self.groups, F, D):
            FDS = cp.matmul(cp.matmul(Fg, Dg), g['S'])
            out.append(cp.matmul(cp.matmul(g['Xt'], FDS - FDS.transpose(0, 2, 1)), g['X']))
        return out

    def diagonalize(self, F):
        """Orbital energies, coefficients and closed-shell density matrices (working representation)."""
        eps, C, D = [], [], []
        for g, Fg in zip(self.groups, F):
            Fo = cp.matmul(cp.matmul(g['Xt'], Fg), g['X'])
            e, c = cp.linalg.eigh(Fo)
            Cg = cp.matmul(g['X'], c)
            Co = Cg[:, :, :g['nocc']]
            eps.append(e)
            C.append(Cg)
            D.append(2.0 * cp.matmul(Co, Co.transpose(0, 2, 1)))
        return eps, C, D

    def orbitals_to_cao(self, C):
        """Orbitals working -> CAO representation: ``T^T C`` per block in SAO mode, so that ``C^T A C`` is the same
        for an operator in either representation (:meth:`work`)."""
        if not self.sao:
            return C
        return [cp.matmul(g['T'].transpose(0, 2, 1), Cg) for g, Cg in zip(self.groups, C)]

    def density_factors(self, C):
        """Per subsystem (host arrays): ``L`` (CAO, one column per occupied orbital) with ``L L^T`` the density
        matrix of the orbitals ``C`` (list over the batches, working representation)."""
        out = [None] * self.nsub
        for g, Cg in zip(self.groups, C):
            L = np.sqrt(2.0) * Cg[:, :, :g['nocc']]
            if self.sao:
                L = cp.matmul(g['T'].transpose(0, 2, 1), L)
            L = cp.asnumpy(L)
            for k, I in enumerate(g['members']):
                out[int(I)] = np.ascontiguousarray(L[k])
        return out

    def flatten(self, stacks):
        return cp.concatenate([A.ravel() for A in stacks])

    def unflatten(self, flat):
        out = []
        o = 0
        for g in self.groups:
            shape = (len(g['members']), g['nw'], g['nw'])
            n = int(np.prod(shape))
            out.append(flat[o:o + n].reshape(shape))
            o += n
        return out

    def per_subsystem(self, stacks):
        """List over the batches (device) -> list over the subsystems (host)."""
        out = [None] * self.nsub
        for g, A in zip(self.groups, stacks):
            Ah = cp.asnumpy(A)
            for k, I in enumerate(g['members']):
                out[int(I)] = np.array(Ah[k])
        return out


# ---------------------------------------------------------------------------------------
# Harris energy of a sum of subsystem densities
# ---------------------------------------------------------------------------------------
def _one_electron_cupy(basis, mol, stream, sqrt_diag=None):
    """Overlap, kinetic and nuclear-attraction matrices of the whole basis on the device (the GPU integral
    routines, on ``stream``; the current stream is restored afterwards). With the Schwarz factors ``sqrt_diag``
    the attraction leaves out the pairs of functions that the strict screening drops from the Coulomb matrix."""
    try:
        S = Integrals.overlap_mat_symm_cupy(basis, cp_stream=stream)
        T = Integrals.kin_mat_symm_cupy(basis, cp_stream=stream)
        V = Integrals.nuc_mat_symm_cupy(basis, mol, None, stream, sqrt_diag)
    finally:
        stream.use()
    return S, T, V


def harris_energy_cupy(mol, basis, dmat, coords, weights, xc, auxbasis=None, df=None, dfplan=None, isDF=True,
                       sao=False, ncores=1, threshold_schwarz=1e-9, strict_schwarz=True, multipole_options=None,
                       max_memory_ints3c2e=None, threshold_4c2e=1e-11, rys=True,
                       auxbasis_exchange='def2-universal-jkfit', factor=None, verbose=False):
    """
    The Harris energy of :func:`pyfock.Embedding_Helper.harris_energy` on the GPU (same arguments and result):
    the one-electron matrices of the whole basis, the density-fitted Coulomb matrix (``df`` a
    :class:`DensityFitGPU`; its plan for all pairs of functions is built here when not given), the
    exchange-correlation matrix (:func:`pyfock.Integrals.eval_xc_emb_cupy.eval_embedded_cupy` on the plan
    of the grid) and the occupied eigenvalues (cuSOLVER) on the device. Four-center integrals (``isDF``
    False) and the exact exchange of a hybrid with density fitting are evaluated on the host.
    """
    from .Integrals import df_algo10_helpers_cupy
    from .Integrals import eval_xc_emb as emb
    from .Integrals import eval_xc_emb_cupy as embg
    from .Integrals.eval_xc_3 import build_xc_plan
    stream = cp.cuda.get_current_stream()
    tm = {}
    ncores = max(1, int(ncores))
    nelec = int(mol.nelectrons)
    if nelec % 2 != 0:
        raise ValueError('The Harris energy is implemented for an even number of electrons (closed shells).')
    nocc = nelec // 2
    nao = int(basis.bfs_nao)
    D = cp.ascontiguousarray(cp.asarray(dmat, dtype=cp.float64))
    if D.shape != (nao, nao):
        raise ValueError('dmat must be the density matrix in the basis of the whole system.')
    funcs = emb.EmbeddingFunctionals(xc, None, None, hybrid=True)
    exx = funcs.exx

    # ---- one-electron part
    t0 = timer()
    # the strict Schwarz screening leaves pairs of functions out of the Coulomb matrix; the attraction by the
    # nuclei has to leave out the same ones, or the far field of a large neutral system does not cancel
    sqrt_diag = None
    if isDF:
        if max(int(sh) for sh in basis.shells) - 1 > 4:
            sqrt_diag = cp.asarray(np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis))))
        else:
            sqrt_diag = cp.sqrt(cp.abs(df_algo10_helpers_cupy.eri_4c2e_diag_cupy(basis, cp_stream=stream)))
            stream.use()
    S, T, V = _one_electron_cupy(basis, mol, stream, sqrt_diag if strict_schwarz else None)
    H = T + V
    del T, V
    if getattr(basis, 'has_ecp', False):
        H += cp.asarray(Integrals.ecp_mat_symm(basis))
    Enn = EH.nuclear_repulsion(mol)
    stream.synchronize()
    tm['one_electron'] = timer() - t0

    # ---- Coulomb (and, without density fitting, the exact exchange from the same integrals, on the host)
    t0 = timer()
    K = None
    if isDF:
        own_timings = None
        if df is None:
            if auxbasis is None:
                auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
            df = DensityFitGPU(auxbasis, sao=sao, threshold_schwarz=threshold_schwarz, strict_schwarz=strict_schwarz,
                               multipole_options=multipole_options, max_memory_ints3c2e=max_memory_ints3c2e,
                               verbose=False)
        else:
            own_timings = dict(df.timings)
        if dfplan is None:
            dfplan = df.make_plan(basis, sqrt_diag, verbose=False)
        del sqrt_diag
        gamma = df.gamma(dfplan, D)
        coeff = df.solve(gamma)
        J = df.J(dfplan, coeff)
        EJ = df.energy(gamma, coeff)
        dfplan = None
        if own_timings is not None:
            df.timings.update(own_timings)
    else:
        fc = EH.FourCenterCoulomb(basis, None, threshold=threshold_4c2e, rys=rys, verbose=False)
        Dh = cp.asnumpy(D)
        if exx != 0.0:
            Jh, Kh = fc.JK(Dh)
            K = cp.asarray(Kh)
        else:
            Jh = fc.J(Dh)
        J = cp.asarray(Jh)
        EJ = 0.5 * inner_product(D, J)
    stream.synchronize()
    tm['coulomb'] = timer() - t0

    # ---- exchange-correlation of the sum density (the functional of an isolated system)
    t0 = timer()
    xcplan = build_xc_plan(basis, np.ascontiguousarray(np.asarray(coords), dtype=np.float64),
                           np.ascontiguousarray(np.asarray(weights), dtype=np.float64), ncores=ncores)
    en, Vxc = embg.eval_embedded_cupy(xcplan, D, funcs, embg.zero_background_cupy(xcplan.ngrids))
    Exc = float(en['Exc'])
    del xcplan
    stream.synchronize()
    tm['xc'] = timer() - t0

    # ---- exact exchange of a hybrid functional (host)
    Ex = 0.0
    if exx != 0.0:
        t0 = timer()
        if isDF:
            species = {str(sp) for sp in mol.basisSpecies}
            aux_k = EH.submolecule(mol, range(int(mol.natoms)), 0, EH.basis_text(species, str(auxbasis_exchange))).basis
            xk = EH.FittedExchange(basis, aux_k, EH.schwarz_factors(basis), sao=sao, threshold_schwarz=threshold_schwarz,
                                   strict_schwarz=strict_schwarz, verbose=False)
            Dh = cp.asnumpy(D)
            K = cp.asarray(xk.K(np.ascontiguousarray(factor) if factor is not None else EH.density_factor(Dh)))
        Ex = -0.25 * exx * inner_product(D, K)
        Vxc = Vxc - 0.5 * exx * K
        tm['exchange'] = timer() - t0

    # ---- occupied eigenvalues of the Kohn-Sham matrix of the given density
    t0 = timer()
    F = H + J + Vxc
    del J, Vxc
    E_func = inner_product(D, H) + EJ + Exc + Ex + Enn
    if sao:
        # operators to the spherical functions, C A C^T (dense C of the orbital basis)
        c2s = cp.asarray(basis.cart2sph_basis())
        Sw = c2s @ S @ c2s.T
        Fw = c2s @ F @ c2s.T
    else:
        Sw = S
        Fw = F
    w, v = cp.linalg.eigh(Sw)
    keep = w > 1e-7
    X = v[:, keep] / cp.sqrt(w[keep])
    del v, w
    Fo = X.T @ Fw @ X
    nmo = int(Fo.shape[0])
    if nmo < nocc:
        raise ValueError('The basis has fewer functions than occupied orbitals.')
    eps = cp.asnumpy(cp.linalg.eigvalsh(Fo))[:min(nocc + 1, nmo)]
    band = 2.0 * float(np.sum(eps[:nocc]))
    gap = float(eps[nocc] - eps[nocc - 1]) if eps.shape[0] > nocc else None
    E_harris = E_func + band - inner_product(D, F)
    del F, Fw, Fo, X, Sw, S, H
    stream.synchronize()
    tm['eigenvalues'] = timer() - t0
    if verbose:
        print('Harris energy (GPU): Kohn-Sham matrix of the whole system (' + str(nao) + ' basis functions) in '
              + format(sum(tm.values()), '.2f') + ' s (one-electron ' + format(tm['one_electron'], '.2f')
              + ', Coulomb ' + format(tm['coulomb'], '.2f') + ', exchange-correlation ' + format(tm['xc'], '.2f')
              + (', exact exchange ' + format(tm['exchange'], '.2f') if 'exchange' in tm else '')
              + ', eigenvalues ' + format(tm['eigenvalues'], '.2f') + ').', flush=True)
    return {'harris': E_harris, 'functional': E_func, 'band': band, 'gap': gap, 'timings': tm}
