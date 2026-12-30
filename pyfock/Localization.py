"""
Localized orbitals: rotations of the occupied orbitals that turn delocalized canonical orbitals into bonds, lone pairs and cores.

>>> from pyfock import Localization
>>> energy, dmat = dft.scf()
>>> occupied = dft.mo_coefficients[:, dft.mo_occupations > 0]
>>> orbitals = Localization.boys(mol, basis, occupied, ncores=4)

A rotation of the occupied orbitals among themselves changes neither the density nor the energy. Three choices of what makes
an orbital local are available:

- :func:`boys`: the smallest extent in space,
- :func:`pipek_mezey`: charge on as few atoms as possible, which keeps sigma and pi orbitals apart,
- :func:`edmiston_ruedenberg`: the largest Coulomb repulsion of every orbital with itself.

The functions take the coefficients of the orbitals to localize, one per column, and return the localized ones in the same
form, for example for :func:`pyfock.Utils.write_orbital_cube`. Which orbitals these are is up to the caller: the valence orbitals
without the cores (``dft.mo_coefficients[:, ncore:nocc]``), those of one spin, or empty ones. Only orbitals with the same
occupation should be mixed.

Method: pivoted Cholesky orbitals as the starting point, then sweeps of rotations of pairs of orbitals
(:mod:`pyfock.Localization_Helper`), each with the best angle. docs/developers/charges_and_localization.md has the details.

S. F. Boys, Rev. Mod. Phys. 32, 296 (1960); J. M. Foster and S. F. Boys, Rev. Mod. Phys. 32, 300 (1960);
C. Edmiston and K. Ruedenberg, Rev. Mod. Phys. 35, 457 (1963) [also the rotations of pairs];
J. Pipek and P. G. Mezey, J. Chem. Phys. 90, 4916 (1989);
F. Aquilante, T. B. Pedersen, A. Sanchez de Meras and H. Koch, J. Chem. Phys. 125, 174101 (2006) [Cholesky orbitals].
"""
from timeit import default_timer as timer

import numba
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

from . import Data
from . import Localization_Helper as kernels
from .Integrals.eval_xc_3 import shell_data

__all__ = ['boys', 'pipek_mezey', 'edmiston_ruedenberg']

LINE = '-' * 54

THREAD_SHARE = 1.0 / 50000.0
"""Boys and Pipek-Mezey: threads per number that a round of rotations handles."""
SHAKE = 0.1
"""Size (radian) of the random rotation of the orbitals at the start."""
SHAKE_ER = 0.3
"""Edmiston-Ruedenberg: the same for the Boys orbitals it starts from, times the overlap of the two orbitals. With 0.1, two of six
random rotations ended at a poorer solution for carbon dioxide."""
PAIR_CUTOFF = 1e-5
"""Edmiston-Ruedenberg: pairs of orbitals whose Schwarz bound ``(ij|ij)^1/2`` is smaller are left out."""
COEFFICIENT_CUTOFF = 1e-9
"""Edmiston-Ruedenberg: an orbital is left out of the integrals of a shell where its contribution is below this bound."""
SCHWARZ_CUTOFF = 1e-9
"""Edmiston-Ruedenberg: threshold of the three-center integrals."""
COLLECT = 64
"""Edmiston-Ruedenberg: basis functions whose integrals are transformed at a time."""
BLOCK_MEMORY = 512 * 1024 ** 2
"""Edmiston-Ruedenberg: bytes of the half-transformed integrals that are held at a time."""


# ---------------------------------------------------------------------------------------
# The three schemes
# ---------------------------------------------------------------------------------------
def boys(mol, basis, coefficients, ncores=1, conv_crit=1e-10, max_sweeps=500, verbose=True):
    """
    Boys localization: the orbitals with the smallest sum of the spreads ``<i|r^2|i> - <i|r|i>^2``.

    Double bonds become two equivalent bent bonds; sigma and pi orbitals mix.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    coefficients : (nbf, n) array
        The orthonormal orbitals to localize, one per column, in the Cartesian or, from a calculation with ``sao = True``, in the
        spherical basis functions.
    ncores : int
        Number of threads.
    conv_crit : float
        The iteration ends when a sweep improves the sum that is optimized (atomic units) by less than this per orbital.
    max_sweeps : int
        Largest number of sweeps over all pairs.
    verbose : bool
        Print the results, with the centre, the spread and the atoms of every orbital.

    Returns
    -------
    (nbf, n) ndarray
        The localized orbitals in the same basis functions, the most compact ones (the cores) first.
    """
    start = timer()
    system = _System(mol, basis, coefficients, ncores)
    with system.threads():
        C, sweeps, converged = _boys(system, conv_crit, max_sweeps)
        return _finish('Boys', system, C, sweeps, converged, start, verbose)


def pipek_mezey(mol, basis, coefficients, population='mulliken', ncores=1, conv_crit=1e-10, max_sweeps=500, verbose=True):
    """
    Pipek-Mezey localization: the largest sum over orbitals and atoms of the squared charge of the orbital on the atom.

    Sigma and pi orbitals stay apart, so a double bond is one of each.

    The functional only sees how the charge is divided between the atoms. It cannot tell orbitals on the same atom apart, so
    cores and lone pairs of an atom can mix: leave the cores out (``dft.mo_coefficients[:, ncore:nocc]``). For a single atom
    the result is arbitrary.

    Parameters
    ----------
    mol, basis, coefficients, ncores, conv_crit, max_sweeps, verbose
        As for :func:`boys`.
    population : str
        How the charge of an orbital is divided between the atoms: ``'mulliken'`` (the original method) or ``'lowdin'``. The
        orbitals are nearly the same.

    Returns
    -------
    (nbf, n) ndarray
        The localized orbitals in the same basis functions, the most compact ones (the cores) first.
    """
    name = str(population).strip().lower().replace('ö', 'o').replace('oe', 'o')
    if name not in ('mulliken', 'lowdin'):
        raise ValueError("Unknown population '" + str(population) + "'. Available: 'mulliken', 'lowdin'.")
    start = timer()
    system = _System(mol, basis, coefficients, ncores)
    with system.threads():
        C = system.cholesky_orbitals()
        left, right, atoms = system.population_factors(C, name)
        Y = np.ascontiguousarray(np.stack([left.T, right.T], axis=1))
        U = np.eye(C.shape[1])
        history = np.zeros(max_sweeps)
        sweeps = _rotate_columns(system, Y, U, _segments(atoms, mol.natoms), conv_crit, max_sweeps, history)
        C = C @ U.T
        value = _pipek_mezey_functional(system, C, name)
        converged = bool(history[sweeps - 1] < conv_crit)
        return _finish('Pipek-Mezey', system, C, sweeps, converged, start, verbose,
                       (f"Sum of squared {'Löwdin' if name == 'lowdin' else 'Mulliken'} charges", value))


def edmiston_ruedenberg(mol, basis, coefficients, auxbasis=None, ncores=1, conv_crit=1e-10, max_sweeps=500, verbose=True):
    """
    Edmiston-Ruedenberg localization: the largest sum of the self-repulsion energies ``(ii|ii)`` of the orbitals.

    The orbitals are usually close to those of :func:`boys`, with bent bonds for a double bond. The integrals make it the most
    expensive of the three. They are evaluated with density fitting, only for the pairs of orbitals that overlap, and kept in
    memory (8 bytes times the number of these pairs times the number of auxiliary functions).

    Parameters
    ----------
    mol, basis, coefficients, ncores, conv_crit, max_sweeps, verbose
        As for :func:`boys`.
    auxbasis : Basis, optional
        Auxiliary basis set of the density fitting, used with spherical functions. Default: def2-universal-jkfit.

    Returns
    -------
    (nbf, n) ndarray
        The localized orbitals in the same basis functions, the most compact ones (the cores) first.
    """
    start = timer()
    if auxbasis is None:
        from .Basis import Basis
        auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jkfit')})
    system = _System(mol, basis, coefficients, ncores)
    with system.threads():
        # Boys orbitals are close to the solution, and local, so that most pairs need no integrals
        C, _, _ = _boys(system, 1e-5, max_sweeps)
        integrals = _PairIntegrals(system, auxbasis)
        C = _shaken(C, SHAKE_ER * np.minimum(integrals.bounds(C), 1.0))
        sweeps = 0
        while True:
            V, row = integrals.vectors(C)
            U = np.eye(C.shape[1])
            history = np.zeros(max_sweeps)
            done = kernels.rotate_pairs(system.ncores, V, row, U, conv_crit, max_sweeps - sweeps, history)
            sweeps += done
            C = C @ U.T
            converged = bool(history[done - 1] < conv_crit)
            # pairs that were left out and overlap now?
            if sweeps >= max_sweeps or not np.any((integrals.bounds(C) > 10.0 * PAIR_CUTOFF) & (row < 0)):
                break
        own = V[np.diag(row)]
        return _finish('Edmiston-Ruedenberg', system, C, sweeps, converged, start, verbose,
                       ('Sum of the self-repulsion (Hartree)', float(np.vdot(own, own))))


def _boys(system, conv_crit, max_sweeps):
    C = system.cholesky_orbitals()
    n = C.shape[1]
    Cc = system.cartesian(C)
    Y = np.empty((n, 4, n))
    Y[:, 0] = np.eye(n)
    for x in range(3):
        r = Cc.T @ system.moments[1 + x] @ Cc
        # the origin in the middle of the orbitals keeps the numbers small
        Y[:, 1 + x] = 0.5 * (r + r.T) - np.mean(np.diag(r)) * np.eye(n)
    history = np.zeros(max_sweeps)
    sweeps = _rotate_columns(system, Y, np.zeros((n, 0)), np.zeros(0, np.int64), conv_crit, max_sweeps, history)
    return C @ Y[:, 0].T, sweeps, bool(history[sweeps - 1] < conv_crit)


def _shaken(C, size):
    """
    The orbitals after a small random rotation, the same in every run. ``size`` is the typical angle, a number or one per pair.

    Rotations of pairs cannot leave a saddle point of the functional where every single pair is at its best, and symmetric
    orbitals lead to such points: without this step Boys localization of the valence orbitals of benzene ended with sigma and pi
    orbitals (sum of spreads 48.73) instead of bent bonds (47.47).
    """
    n = C.shape[1]
    K = np.random.default_rng(1).normal(size=(n, n)) * size
    K = 0.5 * (K - K.T)
    return C @ scipy.linalg.solve(np.eye(n) - 0.5 * K, np.eye(n) + 0.5 * K)


def _rotate_columns(system, Y, *args):
    """:func:`pyfock.Localization_Helper.rotate_columns` with as many threads as there is work for: a round of the tournament
    of a small molecule is done in less time than it takes to start a thread."""
    numba.set_num_threads(max(1, min(system.ncores, int(Y.size * THREAD_SHARE))))
    try:
        return kernels.rotate_columns(Y, *args)
    finally:
        numba.set_num_threads(system.ncores)


def _pipek_mezey_functional(system, C, name):
    left, right, atoms = system.population_factors(C, name)
    charges = np.add.reduceat(left * right, _segments(atoms, system.mol.natoms)[:-1], axis=0)
    return float(np.sum(charges ** 2))


def _segments(atoms, natoms):
    """First function of every atom that has any, and the end."""
    return np.unique(np.searchsorted(atoms, np.arange(natoms + 1)).astype(np.int64))


# ---------------------------------------------------------------------------------------
# Orbitals and one-electron integrals
# ---------------------------------------------------------------------------------------
class _System:
    """The orbitals to localize, in the functions they were given in, and the integrals that all schemes need."""

    def __init__(self, mol, basis, coefficients, ncores):
        self.mol = mol
        self.basis = basis
        self.ncores = max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))
        C = np.array(coefficients.get() if hasattr(coefficients, 'get') else coefficients, dtype=np.float64)
        nspherical = int(sum(2 * shell - 1 for shell in basis.shells))
        if C.ndim != 2 or C.shape[0] not in (basis.bfs_nao, nspherical) or C.shape[1] == 0:
            raise ValueError(f'Expected the coefficients of the orbitals in columns, ({basis.bfs_nao}, n) in Cartesian or '
                             f'({nspherical}, n) in spherical basis functions, instead of {C.shape}.')
        self.spherical = C.shape[0] != basis.bfs_nao
        self.C = C
        sd = shell_data(basis)
        self.moments = np.empty((5, basis.bfs_nao, basis.bfs_nao))
        with self.threads():
            kernels.moment_matrices(self.ncores, sd['sh_coords'], sd['sh_nprim'], sd['sh_expnts'], sd['sh_bf0'], sd['sh_nbf'],
                                    sd['sh_L'], sd['bf_lmn'], sd['bf_coef'], self.moments)
            Cc = self.cartesian(C)
            error = np.max(np.abs(Cc.T @ self.moments[0] @ Cc - np.eye(C.shape[1])))
        if error > 1e-6:
            raise ValueError(f'The orbitals are not orthonormal (largest error {error:.1e}).')

    def threads(self):
        return _Threads(self.ncores)

    def cartesian(self, C):
        """Coefficients in the Cartesian functions."""
        return self.basis.sph2cart_vector_blockwise(C) if self.spherical else C

    def cholesky_orbitals(self):
        """The orbitals from the pivoted Cholesky decomposition of their density matrix, slightly rotated (:func:`_shaken`): a
        first guess that is local."""
        Q, _, _ = scipy.linalg.qr(self.C.T, mode='economic', pivoting=True)
        return _shaken(self.C @ Q, SHAKE / np.sqrt(self.C.shape[1]))

    def population_factors(self, C, name='mulliken'):
        """``(L, R, atoms)``: the charge of the product of orbitals i and j on an atom is the sum of
        ``(L_ki R_kj + L_kj R_ki) / 2`` over its functions k; ``atoms`` holds the atom of every k."""
        if name == 'lowdin':
            from .Charges import lowdin_transformation
            X, atoms = lowdin_transformation(self.basis, self.moments[0], self.spherical)
            XC = X @ C
            return XC, XC, atoms
        Cc = self.cartesian(C)
        return Cc, self.moments[0] @ Cc, np.asarray(self.basis.bfs_atoms, dtype=np.int64)

    def centres_and_spreads(self, C):
        """``<i|r|i>`` and ``<i|r^2|i> - <i|r|i>^2`` of every orbital (Bohr)."""
        Cc = self.cartesian(C)
        values = np.array([np.einsum('ki,ki->i', Cc, M @ Cc) for M in self.moments[1:]])
        return values[:3].T, values[3] - np.sum(values[:3] ** 2, axis=0)


class _Threads:
    """Context with ``n`` threads for Numba and BLAS."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.before = numba.get_num_threads()
        numba.set_num_threads(self.n)
        self.blas = threadpool_limits(limits=self.n, user_api='blas')
        return self

    def __exit__(self, *exc):
        self.blas.restore_original_limits()
        numba.set_num_threads(self.before)


# ---------------------------------------------------------------------------------------
# Two-electron integrals over the orbitals
# ---------------------------------------------------------------------------------------
class _PairIntegrals:
    """
    Vectors ``v_ij`` with ``v_ij . v_kl = (ij|kl)`` in the density-fitting approximation, for the pairs of orbitals that overlap.

    ``v_ij = L^-1 (P|ij)`` with the Cholesky factor ``L`` of the metric ``(P|Q)``. The integrals over the basis functions are
    evaluated shell pair by shell pair, transformed at once and never stored.
    """

    def __init__(self, system, auxbasis):
        from . import Integrals
        from .Integrals import df_algo11_exchange, df_algo11_helpers
        self.system = system
        basis = system.basis
        metric = Integrals.rys_2c2e_symm(auxbasis)
        diagonal = np.sqrt(np.abs(auxbasis.spherical_projection_diagonal(metric)))
        self.L = df_algo11_exchange.metric_cholesky(auxbasis.cart2sph_operator_blockwise(metric), 'spherical')
        self.Q = np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis)))
        # sao=False: the kernel returns Cartesian auxiliary functions, transformed in half_transform
        self.plan = plan = df_algo11_helpers._plan_metadata(basis, auxbasis, self.Q, diagonal, SCHWARZ_CUTOFF, False, sao=False,
                                                            max_memory_gb=0.0)
        self.kernel = df_algo11_helpers._kernel_args(plan)
        self.spherical_aux = df_algo11_exchange._cart2sph_tables(auxbasis)
        self.naux = self.spherical_aux[-1]
        pairs = plan.work_iter[np.argsort(plan.pair_I[plan.work_iter], kind='stable')]
        self.pair_index = np.ascontiguousarray(pairs)
        self.pair_ptr = np.searchsorted(plan.pair_I[pairs], np.arange(len(plan.shell_off) + 1)).astype(np.int64)
        self.shell_cost = np.bincount(plan.pair_I[plan.work_iter], weights=plan.iter_cost, minlength=len(plan.shell_off))

    def bounds(self, C):
        """Upper bounds of ``(ij|ij)^1/2`` (Schwarz)."""
        A = np.abs(self.system.cartesian(C))
        return A.T @ self.Q @ A

    def vectors(self, C):
        """``(V, row)``: ``v_ij = V[row[i, j]]``, or zero if ``row[i, j]`` is -1."""
        plan = self.plan
        nthreads = self.system.ncores
        n = C.shape[1]
        listed = self.bounds(C) > PAIR_CUTOFF
        np.fill_diagonal(listed, True)
        i, j = np.nonzero(np.triu(listed))
        row = np.full((n, n), -1, dtype=np.int64)
        row[i, j] = row[j, i] = np.arange(len(i))
        V = np.zeros((len(i), self.naux))

        # The orbitals that every shell needs: mu in the shell belongs to one orbital of a pair, the other one overlaps with it
        orbitals = np.ascontiguousarray(self.system.cartesian(C))
        first = plan.shell_off
        largest = np.maximum.reduceat(np.abs(orbitals), first, axis=0)
        reach = np.maximum.reduceat(self.Q @ np.abs(orbitals), first, axis=0)
        needed = reach * np.max(largest, axis=1)[:, None] > 0.1 * COEFFICIENT_CUTOFF
        partner_ptr = np.concatenate([[0], np.cumsum(needed.sum(axis=1))]).astype(np.int64)
        partner = np.nonzero(needed)[1].astype(np.int64)
        sizes = plan.shell_nbf * np.diff(partner_ptr) * self.naux

        shells = np.arange(len(first))
        batch = np.cumsum(sizes) // max(BLOCK_MEMORY // 8, int(sizes.max()))
        X = np.empty(int(np.bincount(batch, weights=sizes).max()))
        for b in np.unique(batch):
            work = shells[batch == b]
            work = np.ascontiguousarray(work[np.argsort(-self.shell_cost[work], kind='stable')], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(sizes[work])]).astype(np.int64)
            with threadpool_limits(limits=1, user_api='blas'):
                kernels.half_transform(nthreads, work, self.pair_ptr, self.pair_index, plan.pair_J, orbitals,
                                       partner_ptr, partner, X, offsets, self.kernel, plan.dims, *self.spherical_aux[:-1], COLLECT)
            position = np.full((len(work), n + 1), -1, dtype=np.int64)
            for k, I in enumerate(work):
                own = partner[partner_ptr[I]:partner_ptr[I + 1]]
                position[k, own] = np.arange(len(own))
                position[k, -1] = len(own)
            with threadpool_limits(limits=1, user_api='blas'):
                kernels.second_transform(nthreads, row, work, X, offsets, orbitals, first, plan.shell_nbf, position, self.naux, V)
        del X
        Y = scipy.linalg.solve_triangular(self.L, V.T, lower=True, overwrite_b=True, check_finite=False)
        if not np.shares_memory(Y, V):
            V[...] = Y.T
        return V, row


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------
def _finish(name, system, C, sweeps, converged, start, verbose, functional=None):
    """Order the orbitals by their spread, print the results and return the orbitals."""
    centres, spreads = system.centres_and_spreads(C)
    order = np.argsort(np.round(spreads, 5), kind='stable')
    C, centres, spreads = C[:, order], centres[order], spreads[order]
    if not converged:
        print(f'WARNING: the {name} localization has not converged after {sweeps} sweeps.', flush=True)
    if not verbose:
        return C
    left, right, atoms = system.population_factors(C)
    charges = np.zeros((system.mol.natoms, C.shape[1]))
    np.add.at(charges, atoms, left * right)
    print('\n' + LINE + f'\n{name} localization\n' + LINE + '\n')
    if converged:
        print(f'Localization converged after {sweeps} sweeps')
    label = 40
    if functional is not None:
        print(f'{functional[0]:<{label}}{functional[1]:>18.8f}')
    print(f"{'Sum of the orbital spreads (Bohr^2)':<{label}}{np.sum(spreads):>18.8f}\n")
    print(f"{'Orbital':<9}{'Centre x, y, z (Angstrom)':>30}{'Spread (Bohr^2)':>18}   Mulliken charges on the atoms")
    for i in range(C.shape[1]):
        x, y, z = np.round(centres[i] / Data.Angs2BohrFactor, 4) + 0.0      # no -0.0000
        largest = [a for a in np.argsort(-charges[:, i], kind='stable')[:4] if charges[a, i] > 0.05]
        print(f'{i + 1:>5}    {x:>10.4f}{y:>10.4f}{z:>10.4f}{spreads[i]:>18.6f}   '
              + ', '.join(f'{system.mol.atomicSpecies[a]}{a + 1} {charges[a, i]:.2f}' for a in largest))
    print(LINE + f'\nTime taken for the localization: {timer() - start:.2f} seconds\n', flush=True)
    return C
