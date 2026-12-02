__all__ = ["gpu_available", "atomic_grids_cupy", "becke_partition_weights_cupy",
           "becke_partition_weights_local_cupy", "box_grouping_order_cupy", "build_treutler_grid_cupy",
           "MAX_GPU_ATOMS", "MAX_LOCAL_ATOMS", "THREADS_PER_BLOCK", "GridsGPUError"]
# Grids_cupy.py
# Author: Manas Sharma (manassharma07@live.com)
# This is a part of CrysX (https://bragitoff.com/crysx)
"""GPU generation of the native ('treutler') XC grids of :mod:`pyfock.Grids`.

The three steps of a grid build run on the device:

1. **Assembly of the atomic grids** (:func:`atomic_grids_cupy`): only the distinct element templates
   (the single-atom grids of :func:`pyfock.Grids.single_atom_grid`, which are cached on the host) cross
   the bus. The molecular point set is built on the device by a gather from that pool, so nothing of
   size N is transferred or allocated on the host.
2. **Becke partitioning** (:func:`becke_partition_weights_cupy`): one thread per grid point. By default the
   CUDA port of the screened CPU kernel (``becke_partition_weights(..., screening=True)``): the cell functions
   of the point's own atom and of its nearest atoms are evaluated in full, every other atom is first bounded
   by its factors with the eight nearest atoms and dropped when the bound cannot change the normalisation
   beyond ``PARTITION_SCREENING_TOL``, so the cost per point is N_atoms times the number of atoms around it.
   The distances of a point to all atoms are kept in per-thread local memory for up to ``MAX_GPU_ATOMS``
   atoms (variants compiled for 32, 128, 512 and 2048 atoms, the smallest that fits is launched) and
   recomputed beyond that, so there is no limit on the size of the molecule. ``screening=False`` launches the
   all-pairs kernel that mirrors ``becke_partition_weights(..., screening=False)`` pair for pair
   (N_points x N_atoms^2, at most ``MAX_GPU_ATOMS`` atoms).
3. **Box grouping** (:func:`box_grouping_order_cupy`): the same 1.2 Bohr boxes as the host path, ordered
   by a stable device sort.

The finished grid is copied back to the host, so the rest of PyFock sees the same NumPy arrays as the
CPU path, and the two agree: the points, their atom indices and their box order are bit for bit
identical. Individual weights are not quite, because NVVM contracts multiply-adds into FMAs and that
moves ``nu`` by an ulp; where Becke's cutoff profile saturates (``0.5 * (1 - g)`` with ``g`` within an
ulp of 1) the ulp is amplified, so a handful of points on a cell boundary differ in a late digit of an
already negligible weight (up to 1e-13 in absolute value below a hundred atoms; 83 of the 5.2 million
points of olestra, 453 atoms, by up to 1.7e-8, which is 1.5e-10 of the largest weight there). The GPU
value is the more accurate one (one rounding instead of two), and it integrates the same: the volume
of the fuzzy cells agrees to 9e-14 relative and quadratures of nucleus-centred Gaussians, diffuse and
sharp, come out bit for bit equal even for olestra.
"""
import math
import warnings

import numpy as np
import numba
from numba import cuda
from numba.core.errors import NumbaPerformanceWarning

try:
    import cupy as cp
except Exception:
    # Handle the case when Cupy is not installed
    cp = None

from .Grids import single_atom_grid, size_adjustment_table, size_adjustment_types, atom_cells


class GridsGPUError(RuntimeError):
    """Raised when a grid cannot be built on the GPU (no CUDA device, or too many atoms)."""


def gpu_available():
    """Whether CuPy and a CUDA device are available for the grid kernels."""
    if cp is None:
        return False
    try:
        return cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------
# Becke partitioning
# ---------------------------------------------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _becke_point(p, coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, d, P, out):
    # Becke's fuzzy-cell weight of one grid point for the atom it belongs to, evaluated exactly as in the
    # CPU kernel ``pyfock.Grids._becke_partition_kernel`` (all atom pairs, no screening):
    #   P_A(r) / sum_B P_B(r),  P_A = prod_{B != A} s(nu_AB),  s(nu) = (1 - f(f(f(nu))))/2,  f(x) = (3x - x^3)/2,
    #   nu_AB = mu_AB + a_AB (1 - mu_AB^2),  mu_AB = (|r - R_A| - |r - R_B|) / |R_A - R_B|.
    # ``d`` and ``P`` are the thread's scratch arrays of at least ``natm`` elements.
    natm = atm_coords.shape[0]
    x = coords[p, 0]
    y = coords[p, 1]
    z = coords[p, 2]
    for k in range(natm):
        dx = x - atm_coords[k, 0]
        dy = y - atm_coords[k, 1]
        dz = z - atm_coords[k, 2]
        d[k] = math.sqrt(dx * dx + dy * dy + dz * dz)
        P[k] = 1.0
    for i in range(natm):
        di = d[i]
        pi = P[i]   # P[i] is untouched by the iterations before this one; keep it in a register
        for j in range(i):
            g = (di - d[j]) * inv_dist[i, j]
            if use_adjust:
                g += a_table[i, j] * (1.0 - g * g)
            g = (3.0 - g * g) * g * 0.5
            g = (3.0 - g * g) * g * 0.5
            g = (3.0 - g * g) * g * 0.5
            pi *= 0.5 * (1.0 - g)
            P[j] *= 0.5 * (1.0 + g)
        P[i] = pi
    s = 0.0
    for k in range(natm):
        s += P[k]
    out[p] = P[atom_idx[p]] / s


@cuda.jit(cache=True)
def _becke_kernel_32(coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, out):
    p = cuda.grid(1)
    d = cuda.local.array(32, numba.float64)
    P = cuda.local.array(32, numba.float64)
    if p < coords.shape[0]:
        _becke_point(p, coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, d, P, out)


@cuda.jit(cache=True)
def _becke_kernel_128(coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, out):
    p = cuda.grid(1)
    d = cuda.local.array(128, numba.float64)
    P = cuda.local.array(128, numba.float64)
    if p < coords.shape[0]:
        _becke_point(p, coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, d, P, out)


@cuda.jit(cache=True)
def _becke_kernel_512(coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, out):
    p = cuda.grid(1)
    d = cuda.local.array(512, numba.float64)
    P = cuda.local.array(512, numba.float64)
    if p < coords.shape[0]:
        _becke_point(p, coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, d, P, out)


@cuda.jit(cache=True)
def _becke_kernel_2048(coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, out):
    p = cuda.grid(1)
    d = cuda.local.array(2048, numba.float64)
    P = cuda.local.array(2048, numba.float64)
    if p < coords.shape[0]:
        _becke_point(p, coords, atom_idx, atm_coords, inv_dist, a_table, use_adjust, d, P, out)


# (number of atoms the kernel fits, kernel), smallest first. Only the first natm elements of the local
# arrays are touched, so an oversized variant costs no time, but the driver reserves the backing store of
# the local memory for the whole device (16 bytes per atom of the variant and resident thread, about
# 0.1 GB for the 32-atom kernel and 1.8 GB for the 2048-atom one): take the smallest that fits.
_MAX_ATOMS_VARIANTS = ((32, _becke_kernel_32), (128, _becke_kernel_128),
                       (512, _becke_kernel_512), (2048, _becke_kernel_2048))

THREADS_PER_BLOCK = 128
"""Threads per block of the partition kernels (the kernel is insensitive to this between 32 and 256)."""

SCREENING_MIN_ATOMS = 64
"""Smallest molecule for which the screened partitioning is used on the GPU: below it the all-pairs kernel is
cheaper (the screening evaluates the cell functions of the point's atom and of eight probes and bounds every
other atom, which for a few dozen atoms is more work than all pairs). The two agree to the screening tolerance."""

MAX_GPU_ATOMS = _MAX_ATOMS_VARIANTS[-1][0]
"""Largest number of atoms of the partition kernels that keep the distances to all atoms in per-thread local
memory. Larger molecules use the screened kernel that recomputes the distances (there is no limit)."""


def _select_becke_kernel(natm):
    for max_atoms, kernel in _MAX_ATOMS_VARIANTS:
        if natm <= max_atoms:
            return kernel
    raise GridsGPUError('The all-pairs GPU partition kernels are compiled for at most ' + str(MAX_GPU_ATOMS)
                        + ' atoms, this molecule has ' + str(natm) + ' (the screened partitioning has no limit).')


# ---------------------------------------------------------------------------------------------------------------
# Screened Becke partitioning (the CPU default of pyfock.Grids.becke_partition_weights, screening=True)
# ---------------------------------------------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _cell_stored(c, d, inv_dist, a_cb, natm):
    # Becke cell function P_c = prod_b s(nu_cb) from the stored distances d[b] of the point to the atoms. The
    # diagonal inv_dist[c, c] = 0, a_cb[c, c] = -1 makes the b == c factor exactly 1, as on the CPU.
    dc = d[c]
    p = 1.0
    for b in range(natm):
        g = (dc - d[b]) * inv_dist[c, b]
        g += a_cb[c, b] * (1.0 - g * g)
        g = (3.0 - g * g) * g * 0.5
        g = (3.0 - g * g) * g * 0.5
        g = (3.0 - g * g) * g * 0.5
        p *= 0.5 * (1.0 - g)
    return p


@cuda.jit(device=True, inline=True)
def _dist(x, y, z, atm_coords, k):
    dx = x - atm_coords[k, 0]
    dy = y - atm_coords[k, 1]
    dz = z - atm_coords[k, 2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


@cuda.jit(device=True, inline=True)
def _cell_onfly(c, dc, x, y, z, atm_coords, inv_dist, a_cb, natm):
    # _cell_stored with the distances recomputed (no per-thread array of natm elements)
    p = 1.0
    for b in range(natm):
        g = (dc - _dist(x, y, z, atm_coords, b)) * inv_dist[c, b]
        g += a_cb[c, b] * (1.0 - g * g)
        g = (3.0 - g * g) * g * 0.5
        g = (3.0 - g * g) * g * 0.5
        g = (3.0 - g * g) * g * 0.5
        p *= 0.5 * (1.0 - g)
    return p


@cuda.jit(device=True, inline=True)
def _probe_factor(dc, db, inv_cb, a):
    g = (dc - db) * inv_cb
    g += a * (1.0 - g * g)
    g = (3.0 - g * g) * g * 0.5
    g = (3.0 - g * g) * g * 0.5
    g = (3.0 - g * g) * g * 0.5
    return 0.5 * (1.0 - g)


@cuda.jit(device=True, inline=True)
def _becke_screened_point(p, coords, atom_idx, atm_coords, inv_dist, a_cb, nprobe, tol, stored, d, probe, pdist, out):
    # The screened Becke factor P_A(r) / Z(r) of one point, as pyfock.Grids._becke_weight_screened:
    # 1. the nearest atom N bounds Z >= P_A + P_N; a point with P_A <= tol Z lies deep in another cell and that
    #    bound is returned;
    # 2. otherwise the cell functions of the nprobe nearest atoms are added in full, and every other atom c gets
    #    the upper bound q_c = prod_{probes b} s(nu_cb) >= P_c; atoms with q_c < tol / natm Z are dropped, the
    #    rest are added in full.
    # With ``stored`` the distances to all atoms are kept in ``d`` (natm elements), otherwise recomputed.
    natm = atm_coords.shape[0]
    x = coords[p, 0]
    y = coords[p, 1]
    z = coords[p, 2]
    A = atom_idx[p]
    for k in range(nprobe):
        pdist[k] = 1.0e300
        probe[k] = -1
    for k in range(natm):
        dk = _dist(x, y, z, atm_coords, k)
        if stored:
            d[k] = dk
        if dk < pdist[nprobe - 1]:
            j = nprobe - 1
            while j > 0 and pdist[j - 1] > dk:
                pdist[j] = pdist[j - 1]
                probe[j] = probe[j - 1]
                j -= 1
            pdist[j] = dk
            probe[j] = k
    dA = _dist(x, y, z, atm_coords, A)
    if stored:
        PA = _cell_stored(A, d, inv_dist, a_cb, natm)
    else:
        PA = _cell_onfly(A, dA, x, y, z, atm_coords, inv_dist, a_cb, natm)
    N = probe[0]
    Z = PA
    if N != A:
        if stored:
            Z += _cell_stored(N, d, inv_dist, a_cb, natm)
        else:
            Z += _cell_onfly(N, pdist[0], x, y, z, atm_coords, inv_dist, a_cb, natm)
        if PA <= tol * Z:
            out[p] = PA / Z
            return
    for ip in range(1, nprobe):
        c = probe[ip]
        if c != A:
            if stored:
                Z += _cell_stored(c, d, inv_dist, a_cb, natm)
            else:
                Z += _cell_onfly(c, pdist[ip], x, y, z, atm_coords, inv_dist, a_cb, natm)
    threshold = tol / natm * Z
    for c in range(natm):
        if c == A:
            continue
        is_probe = False
        for ip in range(nprobe):
            if probe[ip] == c:
                is_probe = True
        if is_probe:
            continue
        if stored:
            dc = d[c]
        else:
            dc = _dist(x, y, z, atm_coords, c)
        q = 1.0
        for ip in range(nprobe):
            b = probe[ip]
            q *= _probe_factor(dc, pdist[ip], inv_dist[c, b], a_cb[c, b])
        if q >= threshold:
            if stored:
                Z += _cell_stored(c, d, inv_dist, a_cb, natm)
            else:
                Z += _cell_onfly(c, dc, x, y, z, atm_coords, inv_dist, a_cb, natm)
    out[p] = PA / Z


_MAX_PROBES = 16


def _make_screened_kernel(max_atoms):
    if max_atoms is None:
        @cuda.jit(cache=True)
        def kernel(coords, atom_idx, atm_coords, inv_dist, a_cb, nprobe, tol, out):
            p = cuda.grid(1)
            probe = cuda.local.array(_MAX_PROBES, numba.int64)
            pdist = cuda.local.array(_MAX_PROBES, numba.float64)
            if p < coords.shape[0]:
                _becke_screened_point(p, coords, atom_idx, atm_coords, inv_dist, a_cb, nprobe, tol, False, pdist,
                                      probe, pdist, out)
        return kernel

    @cuda.jit(cache=True)
    def kernel(coords, atom_idx, atm_coords, inv_dist, a_cb, nprobe, tol, out):
        p = cuda.grid(1)
        d = cuda.local.array(max_atoms, numba.float64)
        probe = cuda.local.array(_MAX_PROBES, numba.int64)
        pdist = cuda.local.array(_MAX_PROBES, numba.float64)
        if p < coords.shape[0]:
            _becke_screened_point(p, coords, atom_idx, atm_coords, inv_dist, a_cb, nprobe, tol, True, d, probe,
                                  pdist, out)
    return kernel


# (number of atoms the kernel stores distances for, kernel); beyond the last, the distances are recomputed
_SCREENED_VARIANTS = tuple((n, _make_screened_kernel(n)) for n in (32, 128, 512, 2048))
_SCREENED_ONFLY = _make_screened_kernel(None)


def _select_screened_kernel(natm):
    for max_atoms, kernel in _SCREENED_VARIANTS:
        if natm <= max_atoms:
            return kernel
    return _SCREENED_ONFLY


def _stream_pair(cp_stream):
    """Return ``(cupy stream, numba external stream)`` for the given (or the current) CuPy stream."""
    if cp_stream is None:
        cp_stream = cp.cuda.get_current_stream()
    return cp_stream, cuda.external_stream(cp_stream.ptr)


def becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table=None, cp_stream=None, screening=True,
                                 nprobe=None, tol=None, screening_min_atoms=None):
    """Becke partitioning factors P_A(r)/sum_B P_B(r) of grid points belonging to the atoms ``atom_idx``.

    The GPU counterpart of :func:`pyfock.Grids.becke_partition_weights`: ``coords`` (N, 3) and
    ``atom_idx`` (N,) may be host or device arrays, ``atm_coords`` (natoms, 3) and the atomic-size
    adjustment ``a_table`` are small and read on the host. Returns a CuPy array of length N.

    With ``screening`` (default) the screened kernel of the CPU default is used (``nprobe`` probe atoms and the
    tolerance ``tol``, by default ``Grids.PARTITION_SCREENING_PROBES`` and ``PARTITION_SCREENING_TOL``): every
    factor within ``tol`` of the all-pairs value, at a cost per point proportional to the number of atoms
    times the number of atoms around the point. It has no limit on the number of atoms: up to
    :data:`MAX_GPU_ATOMS` the distances of a point to all atoms are kept in per-thread memory, beyond that
    they are recomputed. ``screening=False`` evaluates all atom pairs, and so does ``screening=True`` for molecules
    of fewer than ``screening_min_atoms`` atoms (default :data:`SCREENING_MIN_ATOMS`), where that is cheaper.

    Raises
    ------
    GridsGPUError
        For ``screening=False`` and more than :data:`MAX_GPU_ATOMS` atoms.
    """
    if cp is None:
        raise GridsGPUError('CuPy is not installed; the XC grids cannot be built on the GPU.')
    from .Grids import PARTITION_SCREENING_PROBES, PARTITION_SCREENING_TOL
    atm_coords = np.ascontiguousarray(np.asarray(atm_coords, dtype=np.float64).reshape(-1, 3))
    natm = atm_coords.shape[0]
    d_coords = cp.ascontiguousarray(cp.asarray(coords, dtype=cp.float64)).reshape(-1, 3)
    npts = int(d_coords.shape[0])
    out = cp.ones(npts, dtype=cp.float64)
    if natm < 2 or npts == 0:
        return out
    if screening_min_atoms is None:
        screening_min_atoms = SCREENING_MIN_ATOMS
    if screening and (natm >= screening_min_atoms or natm > MAX_GPU_ATOMS):
        return _becke_screened_cupy(d_coords, atom_idx, atm_coords, a_table, cp_stream,
                                    PARTITION_SCREENING_PROBES if nprobe is None else nprobe,
                                    PARTITION_SCREENING_TOL if tol is None else tol, out)
    kernel = _select_becke_kernel(natm)

    # The same small host-side tables as the CPU path
    diff = atm_coords[:, None, :] - atm_coords[None, :, :]
    dist = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
    inv_dist = np.zeros((natm, natm))
    off = ~np.eye(natm, dtype=bool)
    inv_dist[off] = 1.0 / dist[off]
    if a_table is None:
        a_table = np.zeros((natm, natm))
        use_adjust = False
    else:
        a_table = np.ascontiguousarray(a_table, dtype=np.float64)
        use_adjust = True

    d_atom_idx = cp.ascontiguousarray(cp.asarray(atom_idx, dtype=cp.int64))
    d_atm = cp.asarray(atm_coords)
    d_inv = cp.asarray(inv_dist)
    d_a = cp.asarray(a_table)

    cp_stream, nb_stream = _stream_pair(cp_stream)
    threads = THREADS_PER_BLOCK
    blocks = (npts + threads - 1) // threads
    with warnings.catch_warnings():
        # a small molecule has too few points to fill the device; nothing the caller can do about it
        warnings.simplefilter('ignore', NumbaPerformanceWarning)
        kernel[blocks, threads, nb_stream](d_coords, d_atom_idx, d_atm, d_inv, d_a, use_adjust, out)
    cp_stream.synchronize()
    return out


def _becke_screened_cupy(d_coords, atom_idx, atm_coords, a_table, cp_stream, nprobe, tol, out):
    natm = atm_coords.shape[0]
    npts = int(d_coords.shape[0])
    diff = atm_coords[:, None, :] - atm_coords[None, :, :]
    dist = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
    inv_dist = np.zeros((natm, natm))
    off = ~np.eye(natm, dtype=bool)
    inv_dist[off] = 1.0 / dist[off]
    # as on the CPU: the diagonal -1 makes the self factor of every cell function exactly 1
    a_cb = np.zeros((natm, natm)) if a_table is None else np.array(a_table, dtype=np.float64)
    np.fill_diagonal(a_cb, -1.0)
    nprobe = int(max(1, min(int(nprobe), natm, _MAX_PROBES)))
    upload_stream = cp.cuda.get_current_stream()
    cp_stream, nb_stream = _stream_pair(cp_stream)
    if cp_stream.ptr != upload_stream.ptr:
        cp_stream.wait_event(upload_stream.record())    # the caller's uploads of coords and out come first
    with cp_stream:
        d_atom_idx = cp.ascontiguousarray(cp.asarray(atom_idx, dtype=cp.int64))
        d_atm = cp.asarray(atm_coords)
        d_inv = cp.asarray(inv_dist)
        d_acb = cp.asarray(a_cb)
    kernel = _select_screened_kernel(natm)
    threads = THREADS_PER_BLOCK
    blocks = (npts + threads - 1) // threads
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumbaPerformanceWarning)
        kernel[blocks, threads, nb_stream](cuda.as_cuda_array(d_coords, sync=False),
                                           cuda.as_cuda_array(d_atom_idx, sync=False),
                                           cuda.as_cuda_array(d_atm, sync=False), cuda.as_cuda_array(d_inv, sync=False),
                                           cuda.as_cuda_array(d_acb, sync=False), nprobe, float(tol),
                                           cuda.as_cuda_array(out, sync=False))
    cp_stream.synchronize()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Becke partitioning with the atoms around the grid point only (pyfock.Grids.becke_partition_weights_local)
# ---------------------------------------------------------------------------------------------------------------
@cuda.jit(device=True, inline=True)
def _cell_local(c, m, loc, d, atm_coords, atom_type, a_type):
    # Becke cell function of the local atom c over the m local atoms of a point (their indices loc and their
    # distances d from the point); the distances between the atoms are computed here, as on the CPU.
    kc = loc[c]
    dc = d[c]
    xc = atm_coords[kc, 0]
    yc = atm_coords[kc, 1]
    zc = atm_coords[kc, 2]
    tc = atom_type[kc]
    p = 1.0
    for b in range(m):
        kb = loc[b]
        ex = xc - atm_coords[kb, 0]
        ey = yc - atm_coords[kb, 1]
        ez = zc - atm_coords[kb, 2]
        rr = ex * ex + ey * ey + ez * ez
        if rr > 0.0:
            g = (dc - d[b]) / math.sqrt(rr)
            g += a_type[tc, atom_type[kb]] * (1.0 - g * g)
            g = (3.0 - g * g) * g * 0.5
            g = (3.0 - g * g) * g * 0.5
            g = (3.0 - g * g) * g * 0.5
            p *= 0.5 * (1.0 - g)
    return p


@cuda.jit(device=True, inline=True)
def _becke_local_point(p, coords, atom_idx, atm_coords, atom_type, a_type, origin, inv_h, ncell, cell_ptr,
                       cell_atoms, nreach, r2, nprobe, tol, loc, d, probe, pdist, out):
    # The local Becke factor of one point, as pyfock.Grids._becke_weight_local. ``loc`` and ``d`` are the
    # thread's arrays for the local atoms (the launch guarantees that they are large enough).
    x = coords[p, 0]
    y = coords[p, 1]
    z = coords[p, 2]
    A = atom_idx[p]
    ix = int(math.floor((x - origin[0]) * inv_h))
    iy = int(math.floor((y - origin[1]) * inv_h))
    iz = int(math.floor((z - origin[2]) * inv_h))
    ix = min(max(ix, 0), ncell[0] - 1)
    iy = min(max(iy, 0), ncell[1] - 1)
    iz = min(max(iz, 0), ncell[2] - 1)
    m = 0
    iA = -1
    for cx in range(max(ix - nreach, 0), min(ix + nreach + 1, ncell[0])):
        for cy in range(max(iy - nreach, 0), min(iy + nreach + 1, ncell[1])):
            for cz in range(max(iz - nreach, 0), min(iz + nreach + 1, ncell[2])):
                c = (cx * ncell[1] + cy) * ncell[2] + cz
                for s in range(cell_ptr[c], cell_ptr[c + 1]):
                    k = cell_atoms[s]
                    dx = x - atm_coords[k, 0]
                    dy = y - atm_coords[k, 1]
                    dz = z - atm_coords[k, 2]
                    dd = dx * dx + dy * dy + dz * dz
                    if dd <= r2:
                        if k == A:
                            iA = m
                        loc[m] = k
                        d[m] = math.sqrt(dd)
                        m += 1
    if iA < 0:
        out[p] = 0.0
        return
    if m == 1:
        out[p] = 1.0
        return
    npr = min(nprobe, m)
    for k in range(npr):
        pdist[k] = 1.0e300
        probe[k] = -1
    for k in range(m):
        dk = d[k]
        if dk < pdist[npr - 1]:
            j = npr - 1
            while j > 0 and pdist[j - 1] > dk:
                pdist[j] = pdist[j - 1]
                probe[j] = probe[j - 1]
                j -= 1
            pdist[j] = dk
            probe[j] = k
    PA = _cell_local(iA, m, loc, d, atm_coords, atom_type, a_type)
    N = probe[0]
    Z = PA
    if N != iA:
        Z += _cell_local(N, m, loc, d, atm_coords, atom_type, a_type)
        if PA <= tol * Z:
            out[p] = PA / Z
            return
    for ip in range(1, npr):
        c = probe[ip]
        if c != iA:
            Z += _cell_local(c, m, loc, d, atm_coords, atom_type, a_type)
    threshold = tol / m * Z
    for c in range(m):
        if c == iA:
            continue
        is_probe = False
        for ip in range(npr):
            if probe[ip] == c:
                is_probe = True
        if is_probe:
            continue
        kc = loc[c]
        dc = d[c]
        tc = atom_type[kc]
        q = 1.0
        for ip in range(npr):
            kb = loc[probe[ip]]
            ex = atm_coords[kc, 0] - atm_coords[kb, 0]
            ey = atm_coords[kc, 1] - atm_coords[kb, 1]
            ez = atm_coords[kc, 2] - atm_coords[kb, 2]
            rr = ex * ex + ey * ey + ez * ez
            if rr > 0.0:
                q *= _probe_factor(dc, pdist[ip], 1.0 / math.sqrt(rr), a_type[tc, atom_type[kb]])
        if q >= threshold:
            Z += _cell_local(c, m, loc, d, atm_coords, atom_type, a_type)
    out[p] = PA / Z


def _make_local_kernel(max_local):
    @cuda.jit(cache=True)
    def kernel(coords, atom_idx, atm_coords, atom_type, a_type, origin, inv_h, ncell, cell_ptr, cell_atoms, nreach,
               r2, nprobe, tol, out):
        p = cuda.grid(1)
        loc = cuda.local.array(max_local, numba.int32)
        d = cuda.local.array(max_local, numba.float64)
        probe = cuda.local.array(_MAX_PROBES, numba.int64)
        pdist = cuda.local.array(_MAX_PROBES, numba.float64)
        if p < coords.shape[0]:
            _becke_local_point(p, coords, atom_idx, atm_coords, atom_type, a_type, origin, inv_h, ncell, cell_ptr,
                               cell_atoms, nreach, r2, nprobe, tol, loc, d, probe, pdist, out)
    return kernel


# (largest number of local atoms the kernel has room for, kernel), smallest first
_LOCAL_VARIANTS = tuple((n, _make_local_kernel(n)) for n in (256, 1024, 4096))
MAX_LOCAL_ATOMS = _LOCAL_VARIANTS[-1][0]


def becke_partition_weights_local_cupy(coords, atom_idx, atm_coords, charges, radius, size_adjustment='treutler',
                                       cp_stream=None, nprobe=None, tol=None):
    """Becke partitioning factors from the atoms within ``radius`` (Bohr) of every grid point: the GPU
    counterpart of :func:`pyfock.Grids.becke_partition_weights_local` (the same cells of half the radius, the
    same local evaluation), one thread per point. Returns a CuPy array.

    The local atoms of a point are kept in per-thread memory; the kernel is chosen for the largest number of
    atoms in any block of cells a point can see (a bound on the number of atoms within the radius).

    Raises
    ------
    GridsGPUError
        When that number exceeds :data:`MAX_LOCAL_ATOMS` (use a smaller radius, or the CPU).
    """
    if cp is None:
        raise GridsGPUError('CuPy is not installed; the XC grids cannot be built on the GPU.')
    from .Grids import PARTITION_SCREENING_PROBES, PARTITION_SCREENING_TOL
    atm_coords = np.ascontiguousarray(np.asarray(atm_coords, dtype=np.float64).reshape(-1, 3))
    natm = atm_coords.shape[0]
    d_coords = cp.ascontiguousarray(cp.asarray(coords, dtype=cp.float64)).reshape(-1, 3)
    npts = int(d_coords.shape[0])
    out = cp.ones(npts, dtype=cp.float64)
    if natm < 2 or npts == 0:
        return out
    radius = float(radius)
    if not radius > 0.0:
        raise ValueError('partition_radius must be positive.')
    atom_type, a_type = size_adjustment_types(charges, size_adjustment)
    origin, inv_h, ncell, cell_ptr, cell_atoms = atom_cells(atm_coords, 0.5 * radius)
    nreach = int(np.ceil(radius * inv_h - 1e-12))
    # the largest number of atoms in the (2 nreach + 1)^3 cells around any cell, plus the point's own atom
    counts = np.diff(cell_ptr).reshape(tuple(int(n) for n in ncell))
    box = counts.astype(np.int64)
    for axis in range(3):
        csum = np.cumsum(box, axis=axis)
        n = box.shape[axis]
        hi = np.minimum(np.arange(n) + nreach, n - 1)
        lo = np.arange(n) - nreach - 1
        upper = np.take(csum, hi, axis=axis)
        lower = np.where(np.expand_dims(lo >= 0, tuple(a for a in range(3) if a != axis)),
                         np.take(csum, np.maximum(lo, 0), axis=axis), 0)
        box = upper - lower
    max_local = int(box.max()) + 1
    kernel = None
    for limit, candidate in _LOCAL_VARIANTS:
        if max_local <= limit:
            kernel = candidate
            break
    if kernel is None:
        raise GridsGPUError('The GPU kernels of the local partitioning have room for ' + str(MAX_LOCAL_ATOMS)
                            + ' atoms around a grid point; partition_radius = ' + format(radius, 'g')
                            + ' bohr may need ' + str(max_local) + '.')
    nprobe = int(max(1, min(int(PARTITION_SCREENING_PROBES if nprobe is None else nprobe), natm, _MAX_PROBES)))
    tol = float(PARTITION_SCREENING_TOL if tol is None else tol)
    upload_stream = cp.cuda.get_current_stream()
    cp_stream, nb_stream = _stream_pair(cp_stream)
    if cp_stream.ptr != upload_stream.ptr:
        cp_stream.wait_event(upload_stream.record())
    with cp_stream:
        arrays = [cp.ascontiguousarray(cp.asarray(atom_idx, dtype=cp.int64)), cp.asarray(atm_coords),
                  cp.asarray(atom_type), cp.asarray(a_type), cp.asarray(origin),
                  cp.asarray(np.ascontiguousarray(ncell, dtype=np.int64)), cp.asarray(cell_ptr), cp.asarray(cell_atoms)]
    views = [cuda.as_cuda_array(a, sync=False) for a in arrays]
    threads = THREADS_PER_BLOCK
    blocks = (npts + threads - 1) // threads
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', NumbaPerformanceWarning)
        kernel[blocks, threads, nb_stream](cuda.as_cuda_array(d_coords, sync=False), views[0], views[1], views[2],
                                           views[3], views[4], float(inv_h), views[5], views[6], views[7], nreach,
                                           radius * radius, nprobe, tol, cuda.as_cuda_array(out, sync=False))
    cp_stream.synchronize()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Assembly of the single-atom grids
# ---------------------------------------------------------------------------------------------------------------
def atomic_grids_cupy(atm_coords, charges, level=3, pruning='regions', overrides=None):
    """Join the single-atom grids of all atoms into device arrays, in the order of the CPU path.

    Returns ``(coords, vol, atom_idx)`` as CuPy arrays: the points of every atom translated to its
    nucleus (Bohr), their volume elements ``4 pi r^2 dr w_ang`` and the index of the atom each point
    belongs to. ``overrides`` is ``{charge: (n_rad, n_ang)}``. Only the distinct element templates are
    uploaded; the molecular arrays are gathered from them on the device.
    """
    if cp is None:
        raise GridsGPUError('CuPy is not installed; the XC grids cannot be built on the GPU.')
    overrides = overrides or {}
    charges = np.asarray(charges, dtype=np.int64)
    atm_coords = np.ascontiguousarray(np.asarray(atm_coords, dtype=np.float64).reshape(-1, 3))
    natm = charges.shape[0]

    template_index = {}
    template_coords = []
    template_vol = []
    index_of_atom = np.empty(natm, dtype=np.int64)
    for ia in range(natm):
        z = int(charges[ia])
        n_rad, n_ang = overrides.get(z, (None, None))
        key = (z, n_rad, n_ang)
        index = template_index.get(key)
        if index is None:
            c, v = single_atom_grid(z, level=level, pruning=pruning, n_rad=n_rad, n_ang=n_ang)
            index = len(template_coords)
            template_index[key] = index
            template_coords.append(c)
            template_vol.append(v)
        index_of_atom[ia] = index

    template_sizes = np.array([v.shape[0] for v in template_vol], dtype=np.int64)
    template_start = np.concatenate(([0], np.cumsum(template_sizes)))[:-1]
    pool_coords = cp.asarray(np.vstack(template_coords))
    pool_vol = cp.asarray(np.hstack(template_vol))

    counts = template_sizes[index_of_atom]
    ends = np.cumsum(counts)
    npts = int(ends[-1]) if natm else 0
    starts = ends - counts
    # point p belongs to the atom whose block contains it, and to the template point at the same offset
    atom_idx = cp.searchsorted(cp.asarray(ends), cp.arange(npts, dtype=cp.int64), side='right')
    shift = cp.asarray(template_start[index_of_atom] - starts)
    src = cp.arange(npts, dtype=cp.int64) + shift[atom_idx]
    coords = pool_coords[src] + cp.asarray(atm_coords)[atom_idx]
    vol = pool_vol[src]
    return coords, vol, atom_idx


# ---------------------------------------------------------------------------------------------------------------
# Box grouping
# ---------------------------------------------------------------------------------------------------------------
def box_grouping_order_cupy(atm_coords, coords, box_size=1.2, boundary_penalty=4.2):
    """Permutation grouping grid points into cubic boxes of edge ``box_size`` Bohr, computed on the device.

    The GPU counterpart of :func:`pyfock.Grids.box_grouping_order`; ``coords`` may be a host or a device
    array and the returned permutation is a CuPy one. The box index of a point is evaluated in the same
    order as on the host, and the sort is stable, so the permutation is the same as the CPU one.
    """
    if cp is None:
        raise GridsGPUError('CuPy is not installed; the XC grids cannot be built on the GPU.')
    atm_coords = np.asarray(atm_coords, dtype=np.float64).reshape(-1, 3)
    coords = cp.asarray(coords, dtype=cp.float64).reshape(-1, 3)
    lower = atm_coords.min(axis=0) - boundary_penalty
    upper = atm_coords.max(axis=0) + boundary_penalty
    boxes = np.maximum(((upper - lower) * (1.0 / box_size)).round().astype(np.int64), 1)
    box_size = (upper - lower) / boxes
    shifted = coords - cp.asarray(lower)
    scaled = shifted * cp.asarray(1.0 / box_size)
    box_ids = cp.floor(scaled).astype(cp.int64)
    box_ids[box_ids < -1] = -1
    d_boxes = cp.asarray(boxes)
    box_ids = cp.minimum(box_ids, d_boxes)
    # linear box index with x as the slowest index (same order as sorting the (ix, iy, iz) triples)
    lin = ((box_ids[:, 0] + 1) * (int(boxes[1]) + 2) + (box_ids[:, 1] + 1)) * (int(boxes[2]) + 2) + (box_ids[:, 2] + 1)
    # stable sort: ties keep their original order, as numpy's kind='stable' does
    return cp.lexsort(cp.stack((cp.arange(lin.shape[0], dtype=cp.int64), lin)))


# ---------------------------------------------------------------------------------------------------------------
# Complete build
# ---------------------------------------------------------------------------------------------------------------
def build_treutler_grid_cupy(atm_coords, charges, level=3, pruning='regions', size_adjustment='treutler',
                             overrides=None, sort=True, box_size=1.2, cp_stream=None, to_host=True,
                             return_atomic_weights=False, screening=True, partition_radius=None):
    """Build a complete native ('treutler') molecular grid on the GPU.

    Parameters are those of the CPU path (:meth:`pyfock.Grids.Grids._build_treutler`): ``overrides`` is
    ``{charge: (n_rad, n_ang)}`` and ``sort`` groups the points into ``box_size`` Bohr boxes.
    Returns ``(coords, weights, atom_idx)`` as NumPy arrays, or as CuPy arrays for ``to_host=False``.
    With ``return_atomic_weights`` the unpartitioned single-atom weights are appended as a fourth array.
    ``screening`` selects the screened Becke partitioning (default, any number of atoms) or the all-pairs one.
    With ``partition_radius`` (Bohr) a point is partitioned among the atoms within that distance of it
    (:func:`becke_partition_weights_local_cupy`).

    Raises
    ------
    GridsGPUError
        If CuPy or a CUDA device is unavailable, or for ``screening=False`` and more than :data:`MAX_GPU_ATOMS`
        atoms.
    """
    if cp is None:
        raise GridsGPUError('CuPy is not installed; the XC grids cannot be built on the GPU.')
    if not gpu_available():
        raise GridsGPUError('No CUDA device is available; the XC grids cannot be built on the GPU.')
    charges = np.asarray(charges, dtype=np.int64)
    if not screening and charges.shape[0] > MAX_GPU_ATOMS:
        raise GridsGPUError('The all-pairs GPU partition kernels are compiled for at most ' + str(MAX_GPU_ATOMS)
                            + ' atoms, this molecule has ' + str(charges.shape[0]) + '.')
    coords, vol, atom_idx = atomic_grids_cupy(atm_coords, charges, level=level, pruning=pruning,
                                              overrides=overrides)
    if partition_radius is not None:
        weights = vol * becke_partition_weights_local_cupy(coords, atom_idx, atm_coords, charges, partition_radius,
                                                           size_adjustment=size_adjustment, cp_stream=cp_stream)
    else:
        a_table = size_adjustment_table(charges, size_adjustment)
        weights = vol * becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table, cp_stream=cp_stream,
                                                     screening=screening)
    if sort and coords.shape[0] > 0:
        perm = box_grouping_order_cupy(atm_coords, coords, box_size=box_size)
        coords = coords[perm]
        weights = weights[perm]
        atom_idx = atom_idx[perm]
        vol = vol[perm]
    out = [coords, weights, atom_idx] + ([vol] if return_atomic_weights else [])
    if to_host:
        return tuple(np.ascontiguousarray(cp.asnumpy(array)) for array in out)
    return tuple(cp.ascontiguousarray(array) for array in out)
