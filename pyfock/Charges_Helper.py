"""
Numba kernels for the charges of atomic basins (:func:`pyfock.Charges.bader`).

A batch of nearby points is handled at a time: the shells that reach the batch, their values and gradients, and one matrix
product with their block of the density matrix give the density and its gradient at all points of the batch. The paths of
steepest ascent are followed for a batch at a time in the same way, so every step costs one such evaluation per stage of the
integrator, with matrix products instead of loops over pairs of functions.

They live in their own module so that Numba's on-disk cache of the compiled kernels survives edits of the driver.
"""
import math

import numpy as np
from numba import njit, prange

from .Integrals.eval_xc_3_helpers import _eval_ao_block
from .Integrals.parallel_helpers import fetch_increment

_NB = dict(cache=True, nogil=True, fastmath=True, error_model='numpy')

CELLS = 12
"""The regions around the nuclei are described by one radius for each of 6 CELLS^2 directions."""

NOT_ASSIGNED = -1
"""Basin of a point whose path ends at a maximum of the density that is not at a nucleus."""


@njit(**_NB)
def _bounding_sphere(points, m):
    """Centre and radius of a sphere around ``points[:m]``."""
    cx = cy = cz = 0.0
    for p in range(m):
        cx += points[p, 0]
        cy += points[p, 1]
        cz += points[p, 2]
    cx /= m
    cy /= m
    cz /= m
    r2 = 0.0
    for p in range(m):
        d2 = (points[p, 0] - cx) ** 2 + (points[p, 1] - cy) ** 2 + (points[p, 2] - cz) ** 2
        r2 = max(r2, d2)
    return cx, cy, cz, math.sqrt(r2)


@njit(**_NB)
def _density_gradient(points, m, dmat, atom_coords, atom_rcut, atom_shell_ptr, sh_coords, sh_rcut, sh_rcut2, sh_nprim,
                      sh_expnts, sh_bf0, sh_nbf, sh_L, bf_lmn, bf_coef, shells, functions, work, rho, grad):
    """Density ``rho[:m]`` and its gradient ``grad[:m]`` at ``points[:m]``. ``shells``, ``functions`` and ``work`` (:func:`_work_size`)
    are work arrays of the thread: allocating them for every call would cost much of the speedup with several threads."""
    cx, cy, cz, radius = _bounding_sphere(points, m)
    count = 0
    n = 0
    for a in range(atom_coords.shape[0]):
        d = math.sqrt((atom_coords[a, 0] - cx) ** 2 + (atom_coords[a, 1] - cy) ** 2 + (atom_coords[a, 2] - cz) ** 2) - radius
        if d >= atom_rcut[a]:
            continue
        for s in range(atom_shell_ptr[a], atom_shell_ptr[a + 1]):
            if d < sh_rcut[s]:
                shells[count] = s
                count += 1
                for c in range(sh_nbf[s]):
                    functions[n] = sh_bf0[s] + c
                    n += 1
    if n == 0:
        rho[:m] = 0.0
        grad[:m] = 0.0
        return
    ao = work[:4 * m * n].reshape((4, m, n))
    _eval_ao_block(points, 0, m, shells, 0, count, sh_coords, sh_rcut2, sh_nprim, sh_expnts, sh_bf0, sh_nbf, sh_L, bf_lmn,
                   bf_coef, 4, ao)
    a = 4 * m * n
    block = work[a:a + n * n].reshape((n, n))
    for i in range(n):
        row = dmat[functions[i]]
        for j in range(n):
            block[i, j] = row[functions[j]]
    a += n * n
    X = work[a:a + m * n].reshape((m, n))
    np.dot(ao[0], block, X)
    for p in range(m):
        r = gx = gy = gz = 0.0
        for i in range(n):
            x = X[p, i]
            r += x * ao[0, p, i]
            gx += x * ao[1, p, i]
            gy += x * ao[2, p, i]
            gz += x * ao[3, p, i]
        rho[p] = r
        grad[p, 0] = 2.0 * gx
        grad[p, 1] = 2.0 * gy
        grad[p, 2] = 2.0 * gz


@njit(**_NB)
def _work_size(m, n):
    """Numbers that :func:`_density_gradient` needs for up to ``m`` points and ``n`` functions."""
    return 5 * m * n + n * n


@njit(parallel=True, **_NB)
def density_gradient(coords, leaf_lo, leaf_hi, nthreads, dmat, shell_args, rho, grad):
    """Density and gradient at all points, leaf by leaf (the points ``leaf_lo[l]:leaf_hi[l]`` are neighbours)."""
    counter = np.zeros(1, np.int64)
    longest = 0
    for leaf in range(leaf_lo.shape[0]):
        longest = max(longest, leaf_hi[leaf] - leaf_lo[leaf])
    for t in prange(nthreads):
        shells = np.empty(shell_args[3].shape[0], np.int64)
        functions = np.empty(dmat.shape[0], np.int64)
        work = np.empty(_work_size(longest, dmat.shape[0]))
        while True:
            leaf = fetch_increment(counter)
            if leaf >= leaf_lo.shape[0]:
                break
            a = leaf_lo[leaf]
            b = leaf_hi[leaf]
            _density_gradient(coords[a:b], b - a, dmat, *shell_args, shells, functions, work, rho[a:b], grad[a:b])


@njit(**_NB)
def _cell(x, y, z):
    """The cell of a direction. The directions are divided like the faces of a cube with ``CELLS`` x ``CELLS`` cells each."""
    ax = abs(x)
    ay = abs(y)
    az = abs(z)
    if ax >= ay and ax >= az:
        face, m, u, v = (0 if x > 0.0 else 1), ax, y, z
    elif ay >= az:
        face, m, u, v = (2 if y > 0.0 else 3), ay, z, x
    else:
        face, m, u, v = (4 if z > 0.0 else 5), az, x, y
    f = 0.5 * CELLS / max(m, 1e-300)
    i = min(CELLS - 1, max(0, int((u + m) * f)))
    j = min(CELLS - 1, max(0, int((v + m) * f)))
    return (face * CELLS + i) * CELLS + j


@njit(**_NB)
def _cell_directions():
    """The direction of the middle of every cell."""
    out = np.empty((6 * CELLS * CELLS, 3))
    for i in range(CELLS):
        for j in range(CELLS):
            u = (2 * i + 1) / CELLS - 1.0
            v = (2 * j + 1) / CELLS - 1.0
            norm = 1.0 / math.sqrt(1.0 + u * u + v * v)
            for axis in range(3):
                for side in range(2):
                    c = ((2 * axis + side) * CELLS + i) * CELLS + j
                    out[c, axis] = norm * (1.0 - 2.0 * side)
                    out[c, (axis + 1) % 3] = norm * u
                    out[c, (axis + 2) % 3] = norm * v
    return out


@njit(**_NB)
def _angle(a, x, y, z):
    """The angle between two unit vectors."""
    return math.acos(min(1.0, max(-1.0, a[0] * x + a[1] * y + a[2] * z)))


@njit(parallel=True, **_NB)
def capture_regions(coords, grad, leaf_lo, leaf_hi, atom_coords, attractor, inner, largest, cosine, scale, radii, reach):
    """
    A region around every atom that no path of steepest ascent leaves: ``r < radii[A, cell]`` with the cell of the direction
    from ``atom_coords[A]``, the maximum of the density (:func:`_cell`). ``reach[A]`` is the largest of these radii.

    In the region the angle between the gradient and the direction to the maximum has a cosine of at least ``cosine`` at every
    point of the grid. A path comes closer to the maximum there, and while ``ln r`` falls by ``cos t`` the direction changes by
    at most ``sin t``. So it stays inside if ``ln radius`` changes by less than ``k = cot t`` per radian. The largest such surface is
    ``min_b r_b exp(k angle(b))`` over the points ``b`` of the grid with a larger angle ``t``. It is evaluated in the middle of the
    cells, reduced to hold in the whole cell, and by the factor ``scale``, because the grid only samples the density.

    Points within ``inner[A]`` of the maximum are not tested, and the radii are at least this and at most ``largest``.
    """
    nleaf = leaf_lo.shape[0]
    centres = np.empty((nleaf, 4))
    for leaf in prange(nleaf):
        a = leaf_lo[leaf]
        b = leaf_hi[leaf]
        centres[leaf, 0], centres[leaf, 1], centres[leaf, 2], centres[leaf, 3] = _bounding_sphere(coords[a:b], b - a)
    directions = _cell_directions()
    ncell = directions.shape[0]
    k = cosine / math.sqrt(1.0 - cosine * cosine)
    margin = scale * math.exp(-k * math.sqrt(2.0) / CELLS)
    for atom in prange(atom_coords.shape[0]):
        radius = radii[atom]
        radius[:] = largest if attractor[atom] else 0.0
        top = largest if attractor[atom] else 0.0
        x = atom_coords[atom, 0]
        y = atom_coords[atom, 1]
        z = atom_coords[atom, 2]
        for leaf in range(nleaf):
            d = math.sqrt((centres[leaf, 0] - x) ** 2 + (centres[leaf, 1] - y) ** 2 + (centres[leaf, 2] - z) ** 2)
            if d - centres[leaf, 3] >= top:
                continue
            for p in range(leaf_lo[leaf], leaf_hi[leaf]):
                dx = coords[p, 0] - x
                dy = coords[p, 1] - y
                dz = coords[p, 2] - z
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                if r >= top or r <= inner[atom]:
                    continue
                g = math.sqrt(grad[p, 0] ** 2 + grad[p, 1] ** 2 + grad[p, 2] ** 2)
                if -(dx * grad[p, 0] + dy * grad[p, 1] + dz * grad[p, 2]) >= cosine * g * r:
                    continue
                dx /= r
                dy /= r
                dz /= r
                c = _cell(dx, dy, dz)
                if r >= radius[c] * math.exp(k * _angle(directions[c], dx, dy, dz)):
                    continue        # outside of the surface of the points before
                top = 0.0
                for c in range(ncell):
                    radius[c] = min(radius[c], r * math.exp(k * _angle(directions[c], dx, dy, dz)))
                    top = max(top, radius[c])
        if attractor[atom]:
            for c in range(ncell):
                radius[c] = max(margin * radius[c], inner[atom])
        reach[atom] = radius.max()


@njit(**_NB)
def _nearest(x, y, z, atom_coords, attractor):
    """The nearest atom with a nucleus and its distance."""
    best = np.inf
    nearest = -1
    for a in range(atom_coords.shape[0]):
        if attractor[a]:
            d2 = (atom_coords[a, 0] - x) ** 2 + (atom_coords[a, 1] - y) ** 2 + (atom_coords[a, 2] - z) ** 2
            if d2 < best:
                best = d2
                nearest = a
    return nearest, math.sqrt(best)


@njit(**_NB)
def _captured(points, m, atom_coords, radii, reach, near, basin):
    """``basin[p]``: the atom whose capture region holds ``points[p]``, else -1. ``near`` is a work array."""
    cx, cy, cz, radius = _bounding_sphere(points, m)
    count = 0
    for a in range(atom_coords.shape[0]):
        if reach[a] > 0.0:
            d = radius + reach[a]
            if (atom_coords[a, 0] - cx) ** 2 + (atom_coords[a, 1] - cy) ** 2 + (atom_coords[a, 2] - cz) ** 2 < d * d:
                near[count] = a
                count += 1
    for p in range(m):
        basin[p] = -1
        for q in range(count):
            a = near[q]
            dx = points[p, 0] - atom_coords[a, 0]
            dy = points[p, 1] - atom_coords[a, 1]
            dz = points[p, 2] - atom_coords[a, 2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < reach[a] * reach[a] and d2 < radii[a, _cell(dx, dy, dz)] ** 2:
                basin[p] = a
                break


@njit(parallel=True, **_NB)
def captured_points(coords, leaf_lo, leaf_hi, atom_coords, radii, reach, basin):
    """``basin[p]``: the atom whose capture region holds point ``p``, else -1."""
    for leaf in prange(leaf_lo.shape[0]):
        near = np.empty(atom_coords.shape[0], np.int64)
        a = leaf_lo[leaf]
        b = leaf_hi[leaf]
        _captured(coords[a:b], b - a, atom_coords, radii, reach, near, basin[a:b])


@njit(parallel=True, **_NB)
def nearest_atoms(coords, selected, atom_coords, attractor, basin):
    """``basin[p]``: the nearest atom with a nucleus, for the ``selected`` points."""
    for p in prange(coords.shape[0]):
        if selected[p]:
            basin[p], _ = _nearest(coords[p, 0], coords[p, 1], coords[p, 2], atom_coords, attractor)


@njit(**_NB)
def _unit(grad, m, out):
    """The directions of the gradients; zero where there is no density."""
    for p in range(m):
        g = math.sqrt(grad[p, 0] ** 2 + grad[p, 1] ** 2 + grad[p, 2] ** 2)
        f = 1.0 / g if g > 1e-200 else 0.0
        for c in range(3):
            out[p, c] = f * grad[p, c]


@njit(parallel=True, **_NB)
def follow_ascent(coords, leaf_lo, leaf_hi, nthreads, dmat, shell_args, atom_coords, attractor, inner, radii, reach, tolerance,
                  first_step, largest_step, smallest_step, max_steps, basin, end, evaluations):
    """
    Follow the paths ``dr/ds = grad rho / |grad rho|`` from all points to the atoms that capture them.

    The integrator is the embedded Runge-Kutta pair of orders 3 and 2 of Bogacki and Shampine, with a step of its own for every
    path: the estimated error of a step is kept below ``tolerance`` (Bohr). Where the steps shrink below ``smallest_step`` the
    path has arrived at a stationary point. It is moved aside once: from a saddle point it goes on, to a maximum it comes
    back, and then ``basin`` is that of the atom within ``inner`` + 0.2 Bohr or ``NOT_ASSIGNED``. ``end`` holds the last point of
    every path and ``evaluations[t]`` the number of evaluations of the density by thread ``t``.
    """
    counter = np.zeros(1, np.int64)
    natoms = atom_coords.shape[0]
    longest = 0
    for leaf in range(leaf_lo.shape[0]):
        longest = max(longest, leaf_hi[leaf] - leaf_lo[leaf])
    for t in prange(nthreads):
        shells = np.empty(shell_args[3].shape[0], np.int64)
        functions = np.empty(dmat.shape[0], np.int64)
        work = np.empty(_work_size(longest, dmat.shape[0]))
        near = np.empty(natoms, np.int64)
        index = np.empty(longest, np.int64)          # the point of the grid that a path began at
        y = np.empty((longest, 3))
        trial = np.empty((longest, 3))
        k = np.empty((4, longest, 3))
        rho = np.empty(longest)
        grad = np.empty((longest, 3))
        h = np.empty(longest)
        stopped = np.empty((longest, 3))             # where a path has stopped before
        moved = np.empty(longest, np.int64)
        found = np.empty(longest, np.int64)
        done = 0
        while True:
            leaf = fetch_increment(counter)
            if leaf >= leaf_lo.shape[0]:
                break
            m = leaf_hi[leaf] - leaf_lo[leaf]
            for p in range(m):
                index[p] = leaf_lo[leaf] + p
                h[p] = first_step
                moved[p] = 0
                for c in range(3):
                    y[p, c] = coords[index[p], c]
            _density_gradient(y, m, dmat, *shell_args, shells, functions, work, rho, grad)
            _unit(grad, m, k[0])
            done += m
            for step in range(max_steps):
                for p in range(m):
                    for c in range(3):
                        trial[p, c] = y[p, c] + 0.5 * h[p] * k[0, p, c]
                _density_gradient(trial, m, dmat, *shell_args, shells, functions, work, rho, grad)
                _unit(grad, m, k[1])
                for p in range(m):
                    for c in range(3):
                        trial[p, c] = y[p, c] + 0.75 * h[p] * k[1, p, c]
                _density_gradient(trial, m, dmat, *shell_args, shells, functions, work, rho, grad)
                _unit(grad, m, k[2])
                for p in range(m):
                    for c in range(3):
                        trial[p, c] = y[p, c] + h[p] * (2.0 * k[0, p, c] + 3.0 * k[1, p, c] + 4.0 * k[2, p, c]) / 9.0
                _density_gradient(trial, m, dmat, *shell_args, shells, functions, work, rho, grad)
                _unit(grad, m, k[3])
                done += 3 * m
                _captured(trial, m, atom_coords, radii, reach, near, found)
                kept = 0
                for p in range(m):
                    error = 0.0
                    for c in range(3):
                        e = h[p] * (-5.0 * k[0, p, c] / 72.0 + k[1, p, c] / 12.0 + k[2, p, c] / 9.0 - k[3, p, c] / 8.0)
                        error += e * e
                    error = math.sqrt(error)
                    finished = False
                    if error <= tolerance:
                        for c in range(3):
                            y[p, c] = trial[p, c]
                            k[0, p, c] = k[3, p, c]
                        if found[p] >= 0:
                            basin[index[p]] = found[p]
                            finished = True
                    h[p] = min(largest_step, h[p] * min(4.0, max(0.2, 0.9 * (tolerance / max(error, 1e-30)) ** (1.0 / 3.0))))
                    if not finished and k[0, p, 0] == 0.0 and k[0, p, 1] == 0.0 and k[0, p, 2] == 0.0:
                        # no density: the point has no weight
                        basin[index[p]], _ = _nearest(y[p, 0], y[p, 1], y[p, 2], atom_coords, attractor)
                        finished = True
                    if not finished and (h[p] < smallest_step or step == max_steps - 1):
                        back = moved[p] and (y[p, 0] - stopped[p, 0]) ** 2 + (y[p, 1] - stopped[p, 1]) ** 2 \
                            + (y[p, 2] - stopped[p, 2]) ** 2 < 0.05 ** 2
                        if back or moved[p] >= 5 or step == max_steps - 1:
                            atom, distance = _nearest(y[p, 0], y[p, 1], y[p, 2], atom_coords, attractor)
                            basin[index[p]] = atom if distance < inner[atom] + 0.2 else NOT_ASSIGNED
                            finished = True
                        else:
                            for c in range(3):
                                stopped[p, c] = y[p, c]
                            moved[p] += 1
                            y[p, 0] += 0.024
                            y[p, 1] += 0.015
                            y[p, 2] += 0.010
                            # the direction there replaces the one at the stationary point in the next step
                            h[p] = -1.0
                    if finished:
                        for c in range(3):
                            end[index[p], c] = y[p, c]
                    else:
                        index[kept] = index[p]
                        h[kept] = h[p]
                        moved[kept] = moved[p]
                        for c in range(3):
                            y[kept, c] = y[p, c]
                            k[0, kept, c] = k[0, p, c]
                            stopped[kept, c] = stopped[p, c]
                        kept += 1
                m = kept
                if m == 0:
                    break
                restart = False
                for p in range(m):
                    restart = restart or h[p] < 0.0
                if restart:
                    _density_gradient(y, m, dmat, *shell_args, shells, functions, work, rho, grad)
                    _unit(grad, m, k[1])
                    done += m
                    for p in range(m):
                        if h[p] < 0.0:
                            h[p] = 0.01
                            for c in range(3):
                                k[0, p, c] = k[1, p, c]
        evaluations[t] = done
