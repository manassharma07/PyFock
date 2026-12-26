"""
Electron density and molecular orbitals on a regular (cube file) grid on the CPU.

The points are the products of three axes, ``(x[i], y[j], z[k])``. The evaluation follows the
exchange-correlation algorithm 3 (:mod:`pyfock.Integrals.eval_xc_3`): compact batches of points, a list of
the shells that reach each batch, one Numba parallel region with a schedule made in advance (longest
processing time first), and matrix products through ``np.dot`` with one BLAS thread each. A regular grid
allows three simplifications:

- The batches are boxes of the grid. No bisection and no list of coordinates is needed, and the distance
  between a shell and the nearest point of a box is known exactly from the three axes.
- A Gaussian is a product of three one-dimensional factors, so a primitive needs ``nx + ny + nz``
  exponentials per box instead of ``nx ny nz``.
- Only the density is needed, not the potential matrix, so the symmetry of the density matrix halves the
  matrix products.

A shell listed for a box is evaluated at all of its points. The functions are never stored for the whole
grid: the memory beyond the result is a few megabytes per thread.

The GPU counterpart is :mod:`pyfock.Integrals.eval_regular_grid_cupy`.
"""
import math

import numba
import numpy as np
from numba import njit, prange
from threadpoolctl import threadpool_limits

from .eval_xc_3 import longest_first_bins, shell_data
from .eval_xc_3_helpers import EXP_CUTOFF, LMAX

__all__ = ['density_on_regular_grid', 'orbital_on_regular_grid', 'box_points']

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')

BOX_EDGE = 1.6
"""Target length of the edges of a box in Bohr."""

BOX_POINTS = (4, 10)
"""Smallest and largest number of points along the edge of a box."""

ROWS = 32
"""Rows of the density matrix per matrix product (the symmetry is used between these blocks)."""


# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------
@njit(parallel=True, **_NB)
def _axis_distances2(axis, edges, centres, out):
    """``out[box, shell]``: smallest squared distance along one axis between the shell and the points of the box."""
    for b in prange(edges.shape[0] - 1):
        for s in range(centres.shape[0]):
            best = np.inf
            for i in range(edges[b], edges[b + 1]):
                d = axis[i] - centres[s]
                best = min(best, d * d)
            out[b, s] = best


@njit(**_NB)
def _box_shells(dx2, dy2, dz2, sh_rcut2, sh_nbf, shells):
    """The shells whose radial cutoff reaches a point of the box, into ``shells``, from their squared distances
    along the three axes; returns their number and the number of their functions."""
    count = 0
    n = 0
    for s in range(sh_rcut2.shape[0]):
        if dx2[s] + dy2[s] + dz2[s] < sh_rcut2[s]:
            shells[count] = s
            count += 1
            n += sh_nbf[s]
    return count, n


@njit(parallel=True, **_NB)
def _count_functions(dx2, dy2, dz2, sh_rcut2, sh_nbf, nshells, nfun):
    """Number of shells and of functions that reach every box (boxes in the order x, y, z with z fastest)."""
    ny = dy2.shape[0]
    nz = dz2.shape[0]
    for ix in prange(dx2.shape[0]):
        shells = np.empty(sh_rcut2.shape[0], np.int64)
        for iy in range(ny):
            for iz in range(nz):
                b = (ix * ny + iy) * nz + iz
                nshells[b], nfun[b] = _box_shells(dx2[ix], dy2[iy], dz2[iz], sh_rcut2, sh_nbf, shells)


@njit(**_NB)
def _axis_factors(axis, lo, hi, centre, L, powers):
    """``powers[l, i] = (axis[lo + i] - centre)^l`` for ``l <= L`` (at least 1)."""
    for i in range(hi - lo):
        d = axis[lo + i] - centre
        powers[0, i] = 1.0
        for l in range(1, max(L, 1) + 1):
            powers[l, i] = powers[l - 1, i] * d


@njit(**_NB)
def _axis_exponentials(powers, n, a, out):
    """``out[i] = exp(-a d_i^2)`` from the distances ``powers[1]``; zero where it is negligible."""
    for i in range(n):
        t = a * powers[1, i] * powers[1, i]
        if t < EXP_CUTOFF:
            out[i] = math.exp(-t)
        else:
            out[i] = 0.0


@njit(**_NB)
def _shell_radial(s, nx, ny, nz, px, py, pz, gx, gy, gz, sh_nprim, sh_expnts, sh_coef, R):
    """Radial part of shell ``s`` (contraction of its first function) at the points of a box, into
    ``R[nx ny nz]``."""
    for m in range(nx * ny * nz):
        R[m] = 0.0
    for p in range(sh_nprim[s]):
        a = sh_expnts[s, p]
        _axis_exponentials(px, nx, a, gx)
        _axis_exponentials(py, ny, a, gy)
        _axis_exponentials(pz, nz, a, gz)
        c = sh_coef[s, p]
        for i in range(nx):
            if gx[i] == 0.0:
                continue
            for j in range(ny):
                f = c * gx[i] * gy[j]
                if f == 0.0:
                    continue
                line = R[(i * ny + j) * nz:(i * ny + j + 1) * nz]
                for k in range(nz):
                    line[k] += f * gz[k]


@njit(parallel=True, **_NB)
def _density_kernel(x, y, z, ex, ey, ez, dx2, dy2, dz2, dmat, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_bf0,
                    sh_nbf, sh_L, bf_lmn, sh_coef, bf_ratio, bin_ptr, bin_boxes, max_k, max_n, rows, rho):
    """``rho[i, j, k] = sum_mn D_mn chi_m chi_n``; thread ``t`` takes the boxes ``bin_boxes[bin_ptr[t]:]``."""
    nby = ey.shape[0] - 1
    nbz = ez.shape[0] - 1
    for t in prange(bin_ptr.shape[0] - 1):
        shells = np.empty(sh_coords.shape[0], np.int64)
        functions = np.empty(max_n, np.int64)
        chi_buf = np.empty(max_n * max_k)          # one row per function: chi[function, point]
        D_buf = np.empty(rows * max_n)
        F_buf = np.empty(rows * max_k)
        R = np.empty(max_k)
        r = np.empty(max_k)
        px = np.empty((LMAX + 1, max_k))
        py = np.empty((LMAX + 1, max_k))
        pz = np.empty((LMAX + 1, max_k))
        gx = np.empty(max_k)
        gy = np.empty(max_k)
        gz = np.empty(max_k)
        for q in range(bin_ptr[t], bin_ptr[t + 1]):
            b = bin_boxes[q]
            ix = b // (nby * nbz)
            iy = (b // nbz) % nby
            iz = b % nbz
            i0, j0, k0 = ex[ix], ey[iy], ez[iz]
            nx, ny, nz = ex[ix + 1] - i0, ey[iy + 1] - j0, ez[iz + 1] - k0
            npts = nx * ny * nz
            count, n = _box_shells(dx2[ix], dy2[iy], dz2[iz], sh_rcut2, sh_nbf, shells)
            # ---- basis functions of the box
            row = 0
            for m in range(count):
                s = shells[m]
                _axis_factors(x, i0, i0 + nx, sh_coords[s, 0], sh_L[s], px)
                _axis_factors(y, j0, j0 + ny, sh_coords[s, 1], sh_L[s], py)
                _axis_factors(z, k0, k0 + nz, sh_coords[s, 2], sh_L[s], pz)
                _shell_radial(s, nx, ny, nz, px, py, pz, gx, gy, gz, sh_nprim, sh_expnts, sh_coef, R)
                for f in range(sh_bf0[s], sh_bf0[s] + sh_nbf[s]):
                    functions[row] = f
                    pzn = pz[bf_lmn[f, 2]]
                    for i in range(nx):
                        fx = bf_ratio[f] * px[bf_lmn[f, 0], i]
                        for j in range(ny):
                            fxy = fx * py[bf_lmn[f, 1], j]
                            o = (i * ny + j) * nz
                            line = chi_buf[row * npts + o:row * npts + o + nz]
                            Rl = R[o:o + nz]
                            for k in range(nz):
                                line[k] = fxy * pzn[k] * Rl[k]
                    row += 1
            # ---- density: block rows of the upper triangle of D, the part right of the diagonal block twice
            for m in range(npts):
                r[m] = 0.0
            for a in range(0, n, rows):
                e = min(n, a + rows)
                D = D_buf[:(e - a) * (n - a)].reshape(e - a, n - a)
                for i in range(a, e):
                    fi = functions[i]
                    for j in range(a, e):
                        D[i - a, j - a] = dmat[fi, functions[j]]
                    for j in range(e, n):
                        D[i - a, j - a] = 2.0 * dmat[fi, functions[j]]
                F = F_buf[:(e - a) * npts].reshape(e - a, npts)
                np.dot(D, chi_buf[a * npts:n * npts].reshape(n - a, npts), F)
                for i in range(a, e):
                    Fi = F[i - a]
                    chi_i = chi_buf[i * npts:(i + 1) * npts]
                    for m in range(npts):
                        r[m] += Fi[m] * chi_i[m]
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz):
                        rho[i0 + i, j0 + j, k0 + k] = r[(i * ny + j) * nz + k]


@njit(parallel=True, **_NB)
def _orbital_kernel(x, y, z, ex, ey, ez, dx2, dy2, dz2, coeffs, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_bf0,
                    sh_nbf, sh_L, bf_lmn, sh_coef, bf_ratio, bin_ptr, bin_boxes, max_k, psi):
    """``psi[i, j, k] = sum_m C_m chi_m``. The functions of a shell share the radial part, and at fixed
    ``(x, y)`` their angular parts add up to one polynomial in ``z``."""
    nby = ey.shape[0] - 1
    nbz = ez.shape[0] - 1
    for t in prange(bin_ptr.shape[0] - 1):
        shells = np.empty(sh_coords.shape[0], np.int64)
        R = np.empty(max_k)
        r = np.empty(max_k)
        px = np.empty((LMAX + 1, max_k))
        py = np.empty((LMAX + 1, max_k))
        pz = np.empty((LMAX + 1, max_k))
        gx = np.empty(max_k)
        gy = np.empty(max_k)
        gz = np.empty(max_k)
        poly = np.empty(LMAX + 1)
        for q in range(bin_ptr[t], bin_ptr[t + 1]):
            b = bin_boxes[q]
            ix = b // (nby * nbz)
            iy = (b // nbz) % nby
            iz = b % nbz
            i0, j0, k0 = ex[ix], ey[iy], ez[iz]
            nx, ny, nz = ex[ix + 1] - i0, ey[iy + 1] - j0, ez[iz + 1] - k0
            for m in range(nx * ny * nz):
                r[m] = 0.0
            count, _ = _box_shells(dx2[ix], dy2[iy], dz2[iz], sh_rcut2, sh_nbf, shells)
            for m in range(count):
                s = shells[m]
                L = sh_L[s]
                _axis_factors(x, i0, i0 + nx, sh_coords[s, 0], L, px)
                _axis_factors(y, j0, j0 + ny, sh_coords[s, 1], L, py)
                _axis_factors(z, k0, k0 + nz, sh_coords[s, 2], L, pz)
                _shell_radial(s, nx, ny, nz, px, py, pz, gx, gy, gz, sh_nprim, sh_expnts, sh_coef, R)
                for i in range(nx):
                    for j in range(ny):
                        for l in range(L + 1):
                            poly[l] = 0.0
                        for f in range(sh_bf0[s], sh_bf0[s] + sh_nbf[s]):
                            poly[bf_lmn[f, 2]] += (coeffs[f] * bf_ratio[f] * px[bf_lmn[f, 0], i]
                                                   * py[bf_lmn[f, 1], j])
                        o = (i * ny + j) * nz
                        line = r[o:o + nz]
                        Rl = R[o:o + nz]
                        for l in range(L + 1):
                            c = poly[l]
                            pzl = pz[l]
                            for k in range(nz):
                                line[k] += c * pzl[k] * Rl[k]
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz):
                        psi[i0 + i, j0 + j, k0 + k] = r[(i * ny + j) * nz + k]


# ---------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------
def box_points(axis):
    """Number of points along the edge of a box: about ``BOX_EDGE`` Bohr, within ``BOX_POINTS``."""
    spacing = abs(axis[-1] - axis[0]) / max(1, axis.shape[0] - 1)
    return BOX_POINTS[1] if spacing == 0.0 else int(np.clip(round(BOX_EDGE / spacing), *BOX_POINTS))


def box_edges(axis):
    """First point of every box along ``axis`` and the end, in boxes of nearly equal size."""
    n = axis.shape[0]
    return np.linspace(0, n, max(1, int(round(n / box_points(axis)))) + 1).astype(np.int64)


def _shell_factors(sd):
    """``(sh_coef, bf_ratio)``: the contraction of the first function of every shell, and the factor of every
    function relative to it (the functions of a shell differ by their normalization only)."""
    bf_shell = np.repeat(np.arange(sd['nsh']), sd['sh_nbf'])
    sh_coef = sd['bf_coef'][sd['sh_bf0']]
    largest = np.argmax(np.abs(sh_coef), axis=1)
    ratio = sd['bf_coef'][np.arange(sd['nbf']), largest[bf_shell]] / sh_coef[bf_shell, largest[bf_shell]]
    if not np.allclose(sd['bf_coef'], ratio[:, None] * sh_coef[bf_shell], rtol=1e-12, atol=0.0):
        raise ValueError('The functions of a shell must share their contraction.')
    return np.ascontiguousarray(sh_coef), ratio


def _screen(axes, edges, sd):
    """The squared distances of the shells along the three axes, and the number of points, shells and functions of
    every box."""
    distances = []
    for c in range(3):
        distances.append(np.empty((edges[c].shape[0] - 1, sd['nsh'])))
        _axis_distances2(axes[c], edges[c], np.ascontiguousarray(sd['sh_coords'][:, c]), distances[c])
    sizes = [np.diff(e) for e in edges]
    points = (sizes[0][:, None, None] * sizes[1][None, :, None] * sizes[2][None, None, :]).ravel()
    nshells = np.empty(points.shape[0], dtype=np.int64)
    nfun = np.empty(points.shape[0], dtype=np.int64)
    _count_functions(*distances, sd['sh_rcut2'], sd['sh_nbf'], nshells, nfun)
    return distances, points, nshells, nfun


def _setup(basis, x, y, z):
    axes = [np.ascontiguousarray(a, dtype=np.float64).reshape(-1) for a in (x, y, z)]
    edges = [box_edges(a) for a in axes]
    sd = shell_data(basis)
    distances, points, _, nfun = _screen(axes, edges, sd)
    shells = (sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sd['sh_bf0'], sd['sh_nbf'],
              sd['sh_L'], sd['bf_lmn'], *_shell_factors(sd))
    return axes, edges, distances, shells, nfun, points


def density_on_regular_grid(basis, dmat, x, y, z, ncores=1):
    """
    Electron density at the points ``(x[i], y[j], z[k])``.

    Parameters
    ----------
    basis : Basis
    dmat : (nbf, nbf) ndarray
        Density matrix in the Cartesian AO basis. It must be symmetric (the upper triangle is read).
    x, y, z : (nx,), (ny,), (nz,) ndarray
        The axes of the grid in Bohr.
    ncores : int
        Number of threads.

    Returns
    -------
    (nx, ny, nz) ndarray
    """
    dmat = np.ascontiguousarray(dmat, dtype=np.float64)
    if dmat.shape != (basis.bfs_nao, basis.bfs_nao):
        raise ValueError('dmat has the wrong shape.')
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    before = numba.get_num_threads()
    numba.set_num_threads(nthreads)
    try:
        axes, edges, distances, shells, nfun, points = _setup(basis, x, y, z)
        cost = points * nfun * (nfun + 60.0)       # matrix products, and the evaluation of the functions
        rho = np.empty(tuple(a.shape[0] for a in axes))
        with threadpool_limits(limits=1, user_api='blas'):
            _density_kernel(*axes, *edges, *distances, dmat, *shells, *longest_first_bins(cost, nthreads),
                            int(points.max()), max(1, int(nfun.max())), ROWS, rho)
    finally:
        numba.set_num_threads(before)
    return rho


def orbital_on_regular_grid(basis, coeffs, x, y, z, ncores=1):
    """
    Molecular orbital with the coefficients ``coeffs`` (``(nbf,)``, Cartesian AO basis) at the points
    ``(x[i], y[j], z[k])``. The other arguments and the result are those of :func:`density_on_regular_grid`.
    """
    coeffs = np.ascontiguousarray(coeffs, dtype=np.float64)
    if coeffs.shape != (basis.bfs_nao,):
        raise ValueError('coeffs has the wrong shape.')
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    before = numba.get_num_threads()
    numba.set_num_threads(nthreads)
    try:
        axes, edges, distances, shells, nfun, points = _setup(basis, x, y, z)
        psi = np.empty(tuple(a.shape[0] for a in axes))
        _orbital_kernel(*axes, *edges, *distances, coeffs, *shells,
                        *longest_first_bins(points * (nfun + 1.0), nthreads), int(points.max()), psi)
    finally:
        numba.set_num_threads(before)
    return psi
