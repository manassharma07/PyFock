"""
Charges of the atoms in a molecule from the density matrix: Mulliken, Löwdin and Bader (QTAIM).

>>> from pyfock import Charges
>>> energy, dmat = dft.scf()
>>> charges = Charges.bader(mol, basis, dmat, ncores=4)

- :func:`mulliken` and :func:`lowdin` divide the electrons by the basis functions. They cost nothing, but depend strongly on the
  basis set, and mean little with large ones.
- :func:`bader` divides the space at the surfaces where the density between two atoms is lowest. It needs the density only and
  hardly depends on the basis set.

None of them are point charges that reproduce the dipole moment.

All functions take a density matrix in the Cartesian basis functions, as returned by :meth:`pyfock.DFT.scf` (also with
``sao = True``), and return an array with one charge per atom. For a spin-polarized calculation they take the pair
``(dmat_alpha, dmat_beta)`` and return the charges and the spin populations. Method and accuracy:
docs/developers/charges_and_localization.md.

R. S. Mulliken, J. Chem. Phys. 23, 1833 (1955);
P.-O. Löwdin, J. Chem. Phys. 18, 365 (1950);
G. Bruhn, E. R. Davidson, I. Mayer and A. E. Clark, Int. J. Quantum Chem. 106, 2065 (2006) [Löwdin and rotations];
R. F. W. Bader, Atoms in Molecules: A Quantum Theory (Oxford University Press, 1990);
J. I. Rodríguez, A. M. Köster, P. W. Ayers, A. Santos-Valle, A. Vela and G. Merino, J. Comput. Chem. 30, 1082 (2009)
[atomic basins on the grids of density functional theory].
"""
from timeit import default_timer as timer

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from . import Charges_Helper as kernels
from . import Data
from . import Integrals
from .Grids import Grids
from .Integrals.eval_xc_3 import shell_data
from .Integrals.eval_xc_3_helpers import kd_order_parallel
from .SCF_spin import mulliken_populations

__all__ = ['mulliken', 'lowdin', 'bader']

LINE = '-' * 54

# Paths of steepest ascent (bader)
LEAF = 128
"""Largest number of neighbouring points that are treated at a time."""
CAPTURE_COSINE = 0.5
"""Smallest cosine of the angle between the gradient of the density and the direction to the nucleus in a capture region."""
CAPTURE_SCALE = 0.9
"""The capture regions are smaller by this factor than the grid allows, because it only samples the density. With 0.95, or
with a cosine of 0.3, the charges of a water cluster changed by 0.001 on a grid of level 2."""
CAPTURE_LARGEST = 5.0
"""Largest radius of a capture region in Bohr."""
CAPTURE_SMALLEST = 0.1
"""Smallest one."""
CAPTURE_ECP = 1.0
"""Smallest one of an atom with an effective core potential, whose valence density has its maximum on a shell."""
PATH_TOLERANCE = 1e-3
"""Estimated error per step in Bohr."""
PATH_STEPS = (0.3, 1.0, 1e-3)
"""First, largest and smallest step in Bohr."""
PATH_MAX_STEPS = 500
LIGHT = 1e-10
"""A point of the grid with fewer electrons goes to the nearest atom."""


# ---------------------------------------------------------------------------------------
# Mulliken and Löwdin
# ---------------------------------------------------------------------------------------
def mulliken(mol, basis, dmat, verbose=True):
    """
    Mulliken charges: ``q_A = Z_A - sum_(i in A) (D S)_ii``. An overlap population is divided equally between its two atoms.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    dmat : (nbf, nbf) array, or a pair of them
        Density matrix in the Cartesian basis functions. A pair is taken as the densities of the alpha and beta electrons.
    verbose : bool
        Print the table.

    Returns
    -------
    charges : (natoms,) ndarray
    spin_populations : (natoms,) ndarray
        Alpha minus beta electrons of every atom. Only for a pair of density matrices.
    """
    dmats, spin = _densities(basis, dmat)
    S = Integrals.overlap_mat_symm(basis)
    charges, populations = mulliken_populations(mol, basis, S, *(dmats if spin else (dmats[0], np.zeros_like(S))))
    return _finish('Mulliken', mol, charges, populations if spin else None, verbose)


def lowdin(mol, basis, dmat, ncores=1, verbose=True):
    """
    Löwdin charges: ``q_A = Z_A - sum_(i in A) (S^1/2 D S^1/2)_ii``, the electrons in symmetrically orthogonalized functions.

    With Cartesian basis functions the functions of every shell are first orthogonalized among themselves. Without this step
    the charges of a molecule would change when it is rotated (Bruhn et al.). The density of a calculation with spherical
    functions (``sao = True``) is recognized and analyzed in these.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    dmat : (nbf, nbf) array, or a pair of them
        Density matrix in the Cartesian basis functions. A pair is taken as the densities of the alpha and beta electrons.
    ncores : int
        Number of threads.
    verbose : bool
        Print the table.

    Returns
    -------
    charges : (natoms,) ndarray
    spin_populations : (natoms,) ndarray
        Alpha minus beta electrons of every atom. Only for a pair of density matrices.
    """
    dmats, spin = _densities(basis, dmat)
    spherical = all(_is_spherical(basis, d) for d in dmats)
    with threadpool_limits(limits=int(ncores), user_api='blas'):
        X, atoms = lowdin_transformation(basis, Integrals.overlap_mat_symm(basis), spherical)
        if spherical:
            X = X @ basis.sph2cart_basis().T
        populations = [np.bincount(atoms, weights=np.einsum('ij,ij->i', X @ d, X), minlength=mol.natoms) for d in dmats]
    charges = np.asarray(mol.Zcharges, dtype=np.float64) - sum(populations)
    return _finish('Löwdin', mol, charges, populations[0] - populations[1] if spin else None, verbose)


def lowdin_transformation(basis, S, spherical):
    """
    ``X`` with ``C' = X C``: orbital coefficients in the symmetrically orthogonalized functions, from those in the spherical
    (``spherical``) or Cartesian functions. The functions of a shell are orthogonalized first, which changes nothing for
    spherical ones. ``S`` is the overlap matrix of the Cartesian functions. Also returns the atom of every function.
    """
    sizes = np.asarray(basis.bfs_nbfshell, dtype=np.int64)
    atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)[np.asarray(basis.shell_bfs_offset, dtype=np.int64)]
    if spherical:
        S = basis.cart2sph_operator_blockwise(S)
        sizes = 2 * np.asarray(basis.shells, dtype=np.int64) - 1
    first = np.cumsum(sizes) - sizes
    root = np.zeros_like(S)
    inverse = np.zeros_like(S)
    for a, n in zip(first, sizes):
        block = slice(a, a + n)
        e, U = np.linalg.eigh(S[block, block])
        root[block, block] = (U * np.sqrt(e)) @ U.T
        inverse[block, block] = (U / np.sqrt(e)) @ U.T
    e, U = np.linalg.eigh(inverse @ S @ inverse)
    return (U * np.sqrt(np.maximum(e, 0.0))) @ (U.T @ root), np.repeat(atoms, sizes)


# ---------------------------------------------------------------------------------------
# Bader
# ---------------------------------------------------------------------------------------
def bader(mol, basis, dmat, gridsLevel=5, grids=None, ncores=1, verbose=True):
    """
    Bader charges (quantum theory of atoms in molecules): ``q_A = Z_A`` minus the electrons in the basin of atom A.

    The basin is the region from which the paths of steepest ascent of the electron density lead to the nucleus. The path of every
    point of an integration grid is followed with the analytic gradient of the density, and the density at the point is
    counted for the atom where it ends. The error of the charges from the grid is a few thousandths of an electron.

    A maximum of the density away from the nuclei (a non-nuclear attractor, as in Li2) has a basin of its own. Its electrons
    belong to no atom: they are printed, and the charges add up to more than the charge of the molecule. A ghost atom has no
    basin and the charge 0. With an effective core potential the density of the valence electrons is analyzed.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    dmat : (nbf, nbf) array, or a pair of them
        Density matrix in the Cartesian basis functions. A pair is taken as the densities of the alpha and beta electrons;
        the basins are those of the total density.
    gridsLevel : int
        Level of the integration grid, 0 (coarsest) to 9 (finest).
    grids : Grids, optional
        Use this grid instead. The grid of the SCF (``dft.grids``) is one of level 3 by default.
    ncores : int
        Number of threads.
    verbose : bool
        Print the table.

    Returns
    -------
    charges : (natoms,) ndarray
    spin_populations : (natoms,) ndarray
        Alpha minus beta electrons of every atom. Only for a pair of density matrices.
    """
    start = timer()
    dmats, spin = _densities(basis, dmat)
    nuclei = np.asarray(mol.Zcharges, dtype=np.float64)
    attractor = nuclei > 0.0
    if not attractor.any():
        raise ValueError('Bader charges need at least one atom with a nucleus.')
    nthreads = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
    before = numba.get_num_threads()
    if grids is None:
        grids = Grids(mol, level=gridsLevel, ncores=nthreads, verbose=False)
    numba.set_num_threads(nthreads)
    try:
        with threadpool_limits(limits=1, user_api='blas'):
            populations, others, traced = _basin_populations(mol, basis, dmats, grids, attractor, nthreads)
    finally:
        numba.set_num_threads(before)
    charges = nuclei - sum(populations)
    result = _finish('Bader', mol, charges, populations[0] - populations[1] if spin else None, verbose, others)
    if verbose:
        print(f'Grid points: {len(grids.weights)}, paths of steepest ascent: {traced}, '
              f'time: {timer() - start:.2f} seconds\n', flush=True)
    return result


def _basin_populations(mol, basis, dmats, grids, attractor, nthreads):
    """Electrons in the basin of every atom, one array per density matrix, a list of the other maxima of the density
    ``(electrons, position)``, and the number of paths that were followed."""
    total = np.ascontiguousarray(sum(dmats[1:], dmats[0]))
    nuclei = np.ascontiguousarray(mol.coordsBohrs, dtype=np.float64)
    shells = _shells_by_atom(basis, nuclei)
    coords = np.ascontiguousarray(grids.coords, dtype=np.float64)
    order, low, high = kd_order_parallel(coords, LEAF, nthreads)
    coords = np.ascontiguousarray(coords[order])
    weights = np.asarray(grids.weights, dtype=np.float64)[order]
    npoints = coords.shape[0]
    rho = np.empty(npoints)
    gradient = np.empty((npoints, 3))
    kernels.density_gradient(coords, low, high, nthreads, total, shells, rho, gradient)

    # Regions around the maxima of the density that no path leaves: their points, and all paths that reach them, are done
    inner = np.full(mol.natoms, CAPTURE_SMALLEST)
    ecp = np.asarray(mol.element_numbers()) > np.asarray(mol.Zcharges)
    centres, attractor = _nuclear_maxima(nuclei, attractor, ecp, total, shells)
    if np.any(ecp & attractor):
        distances = np.linalg.norm(nuclei[:, None] - nuclei[None], axis=2)[:, attractor]
        nearest = np.min(np.where(distances > 0.0, distances, np.inf), axis=1)
        inner[ecp] = np.minimum(CAPTURE_ECP, 0.3 * nearest[ecp])
    radii = np.empty((mol.natoms, 6 * kernels.CELLS ** 2))
    reach = np.empty(mol.natoms)
    kernels.capture_regions(coords, gradient, low, high, centres, attractor, inner, CAPTURE_LARGEST, CAPTURE_COSINE, CAPTURE_SCALE,
                            radii, reach)
    basin = np.empty(npoints, dtype=np.int64)
    kernels.captured_points(coords, low, high, centres, radii, reach, basin)
    electrons = weights * rho

    # The paths of the other points
    open_points = basin < 0
    light = open_points & (np.abs(electrons) < LIGHT)
    kernels.nearest_atoms(coords, light, centres, attractor, basin)
    paths = np.flatnonzero(open_points & ~light)
    others = []
    if paths.size:
        order, low, high = kd_order_parallel(np.ascontiguousarray(coords[paths]), LEAF, nthreads)
        paths = paths[order]
        found = np.empty(paths.size, dtype=np.int64)
        end = np.empty((paths.size, 3))
        kernels.follow_ascent(np.ascontiguousarray(coords[paths]), low, high, nthreads, total, shells, centres, attractor, inner, radii,
                              reach, PATH_TOLERANCE, *PATH_STEPS, PATH_MAX_STEPS, found, end, np.zeros(nthreads, dtype=np.int64))
        basin[paths] = found
        lost = found == kernels.NOT_ASSIGNED
        others = _maxima(end[lost], electrons[paths[lost]])

    inside = basin >= 0
    if len(dmats) == 1:
        parts = [electrons]
    else:
        beta = np.empty(npoints)
        order, low, high = kd_order_parallel(coords, LEAF, nthreads)
        kernels.density_gradient(coords[order], low, high, nthreads, dmats[1], shells, beta, gradient)
        spin_beta = np.empty(npoints)
        spin_beta[order] = beta
        parts = [electrons - weights * spin_beta, weights * spin_beta]
    return [np.bincount(basin[inside], weights=p[inside], minlength=mol.natoms) for p in parts], others, int(paths.size)


def _shells_by_atom(basis, nuclei):
    """The shell data of the kernels, with the shells of every atom and their largest radius."""
    sd = shell_data(basis)
    natoms = nuclei.shape[0]
    if np.any(np.diff(sd['sh_atom']) < 0):
        raise ValueError('The basis functions must be ordered by atoms.')
    pointers = np.searchsorted(sd['sh_atom'], np.arange(natoms + 1)).astype(np.int64)
    reach = np.zeros(natoms)
    np.maximum.at(reach, sd['sh_atom'], sd['sh_rcut'])
    return (nuclei, reach, pointers, sd['sh_coords'], sd['sh_rcut'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'],
            sd['sh_bf0'], sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], sd['bf_coef'])


def _nuclear_maxima(nuclei, attractor, ecp, total, shells, distance=0.4):
    """
    The maximum of the density at every nucleus, and whether it exists.

    With Gaussian functions the maximum at a hydrogen atom in a polar bond is about 0.1 Bohr away from the nucleus. Newton steps lead
    to it, with second derivatives from differences of the gradient. An atom without a maximum within ``distance`` (Bohr) has no
    basin. The maximum of a valence density lies on a shell around the nucleus, which is kept as the centre there.
    """
    h = 1e-3
    shifts = np.concatenate([np.zeros((1, 3)), h * np.eye(3), -h * np.eye(3)])
    centres = nuclei.copy()
    found = attractor & ecp
    active = np.flatnonzero(attractor & ~ecp)
    for _ in range(50):
        if not active.size:
            break
        points = np.ascontiguousarray((centres[active][:, None] + shifts).reshape(-1, 3))
        low = 7 * np.arange(active.size)
        rho = np.empty(len(points))
        gradient = np.empty((len(points), 3))
        kernels.density_gradient(points, low, low + 7, 1, total, shells, rho, gradient)
        g = gradient.reshape(-1, 7, 3)
        H = (g[:, 1:4] - g[:, 4:7]) / (2.0 * h)
        e, U = np.linalg.eigh(0.5 * (H + H.transpose(0, 2, 1)))
        peak = e[:, 2] < 0.0
        step = np.where(peak[:, None], -np.einsum('aij,aj,akj,ak->ai', U, 1.0 / np.where(e == 0.0, 1.0, e), U, g[:, 0]), g[:, 0])
        length = np.linalg.norm(step, axis=1)
        step *= np.where(peak, np.minimum(1.0, 0.05 / np.maximum(length, 1e-300)), 0.02 / np.maximum(length, 1e-300))[:, None]
        centres[active] += step
        done = peak & (length < 1e-4)
        found[active[done]] = True
        active = active[~done & (np.linalg.norm(centres[active] - nuclei[active], axis=1) < distance)]
    centres[~found] = nuclei[~found]
    return centres, found


def _maxima(end, electrons, distance=0.3):
    """The maxima of the density away from the nuclei, ``(electrons, position)``: groups of the end points of paths."""
    maxima = []
    while len(end):
        near = np.linalg.norm(end - end[np.argmax(electrons)], axis=1) < distance
        maxima.append((float(electrons[near].sum()), end[near].mean(axis=0)))
        end, electrons = end[~near], electrons[~near]
    return maxima


# ---------------------------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------------------------
def _host(array):
    """A NumPy array of double precision from a NumPy or CuPy one."""
    return np.ascontiguousarray(array.get() if hasattr(array, 'get') else array, dtype=np.float64)


def _densities(basis, dmat):
    """``([density matrices], whether they are those of the two spins)``."""
    spin = isinstance(dmat, (tuple, list)) or np.ndim(dmat) == 3
    dmats = [_host(d) for d in dmat] if spin else [_host(dmat)]
    if (spin and len(dmats) != 2) or any(d.shape != (basis.bfs_nao, basis.bfs_nao) for d in dmats):
        raise ValueError(f'Expected a density matrix of shape {(basis.bfs_nao, basis.bfs_nao)} in the Cartesian basis functions, '
                         'or a pair of them for the alpha and beta electrons.')
    return dmats, spin


def _is_spherical(basis, dmat):
    """Whether a density matrix over the Cartesian functions contains spherical functions only."""
    rest = basis.spherical_projection_inplace(dmat.copy()) - dmat
    return bool(np.max(np.abs(rest)) <= 1e-9 * max(np.max(np.abs(dmat)), 1e-300))


def _finish(name, mol, charges, spin_populations, verbose, others=()):
    """Print the table and return the results."""
    if verbose:
        print('\n' + LINE + f'\n{name} population analysis\n' + LINE + '\n')
        print(f"{'Atom':<12}{'Charge':>16}" + ('' if spin_populations is None else f"{'Spin population':>20}"))
        for i in range(mol.natoms):
            print(f'{i + 1:>5} {str(mol.atomicSpecies[i]):<6}{charges[i]:>16.6f}'
                  + ('' if spin_populations is None else f'{spin_populations[i]:>20.6f}'))
        print(f"{'Sum':<12}{np.round(np.sum(charges), 6) + 0.0:>16.6f}"
              + ('' if spin_populations is None else f'{np.sum(spin_populations):>20.6f}'))
        for electrons, position in others:
            x, y, z = np.round(position / Data.Angs2BohrFactor, 3) + 0.0
            print(f'Maximum of the density away from the nuclei at ({x:.3f}, {y:.3f}, {z:.3f}) Angstrom with '
                  f'{electrons:.6f} electrons')
        print(LINE, flush=True)
    return charges if spin_populations is None else (charges, spin_populations)
