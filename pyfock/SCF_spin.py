"""
Spin-polarized (unrestricted) SCF: alpha and beta electrons have orbitals of their own.

The two Kohn-Sham (Pople-Nesbet) matrices are

    F_s = H + J[D_a + D_b] + V_xc,s[D_a, D_b] - a_x K[D_s],    s = a, b,

with the exact exchange energy -1/2 a_x sum_s tr(D_s K[D_s]). Every orbital holds one electron. One set of DIIS
coefficients extrapolates both matrices.

The numbers of alpha and beta electrons are fixed, or the SCF finds them (free moment, ``DFT.spin_polarized = True``
without a multiplicity): it starts from a high-spin superposition of atoms, distributes the electrons over the orbitals
of both spins with one Fermi level and a temperature that is lowered from iteration to iteration, rounds the numbers of
electrons when the moment has settled, and converges with these. An occupied orbital above an empty one of the other
spin then moves an electron between the spins, and the state with the lowest energy is kept.

`DFT.scf` prepares the integrals, the grid and the starting density as for a closed-shell calculation, hands them to
:func:`run_scf`, and finishes the calculation. :func:`spin_setup` decides whether a calculation is spin-polarized at all.

On the GPU (``DFT.use_gpu``) the same loop works on CuPy arrays: the Coulomb and exchange matrices, the
exchange-correlation term (:func:`pyfock.Integrals.eval_xc_4_spin_cupy`), DIIS and the diagonalizations run on the
device, and only the orbital energies come to the host, where the occupations are decided.

J. A. Pople and R. K. Nesbet, J. Chem. Phys. 22, 571 (1954);
O. Gunnarsson and B. I. Lundqvist, Phys. Rev. B 13, 4274 (1976) [spin-density-functional theory];
P. Pulay, J. Comput. Chem. 3, 556 (1982) [DIIS];
V. R. Saunders and I. H. Hillier, Int. J. Quantum Chem. 7, 699 (1973) [level shift];
N. D. Mermin, Phys. Rev. 137, A1441 (1965) [fractional occupations at a finite temperature];
R. S. Mulliken, J. Chem. Phys. 23, 1833 (1955) [population analysis].
"""
from timeit import default_timer as timer
from types import SimpleNamespace

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

import pyfock.Data as Data
import pyfock.Guess as Guess
import pyfock.Integrals as Integrals

__all__ = ['SpinSetup', 'spin_setup', 'starting_densities', 'run_scf', 'spin_square', 'mulliken_populations', 'spin_summary']

LABEL_WIDTH = 30
DAMPING_END = 1e-3
"""Energy change (Hartree) below which the densities are no longer mixed (``DFT.damping``)."""

# Free moment: k_B T of the Fermi-Dirac occupations in Hartree, first value, its increase with the fraction of exact
# exchange, which widens the gaps between the spins, factor per iteration and last value
TEMPERATURE_START = 0.03
TEMPERATURE_EXCHANGE = 0.22
TEMPERATURE_FACTOR = 0.6
TEMPERATURE_END = 0.002
SMEARED_MIXING = 0.3
"""Fraction of the change of the densities that is applied per iteration while the moment is free. Without mixing the
moment of a transition-metal compound can collapse in the first iterations."""
MOMENT_SETTLED = 0.05
"""Change of the moment per iteration below which it is rounded to whole electrons."""
SMEARED_ITERATIONS = 20
"""The moment is rounded after this many iterations in any case."""
MAX_ELECTRON_MOVES = 4
"""How often an electron may change its spin after that."""


class SpinSetup:
    """
    Electron numbers and starting moments of a spin-polarized calculation.

    Attributes
    ----------
    nalpha, nbeta : int
        Numbers of alpha and beta electrons; with a free moment those of the starting density, not necessarily whole.
    free : bool
        The SCF finds the numbers of alpha and beta electrons.
    moments : ndarray (natoms)
        Unpaired electrons per atom of the starting density.
    notes : list of str
        Sentences for the output: where the spin state comes from and what was adjusted.
    """

    def __init__(self, nalpha, nbeta, moments, notes, free=False):
        self.nalpha = nalpha
        self.nbeta = nbeta
        self.moments = moments
        self.notes = notes
        self.free = free

    @property
    def nelectrons(self):
        return self.nalpha + self.nbeta

    def describe(self):
        """The lines about the spin state at the top of the output."""
        lines = ['Spin-polarized (unrestricted) calculation']
        if self.free:
            lines += ['Number of electrons:        ' + format(self.nelectrons, 'g'),
                      'The numbers of alpha and beta electrons are found by the SCF.']
        else:
            lines += ['Number of alpha electrons:  ' + str(self.nalpha),
                      'Number of beta electrons:   ' + str(self.nbeta),
                      'Spin multiplicity (2S+1):   ' + str(self.nalpha - self.nbeta + 1)]
        return '\n'.join(lines + ['Note: ' + note for note in self.notes])


def spin_setup(dft):
    """
    The :class:`SpinSetup` of the calculation ``dft``, or None when it is a closed-shell one.

    ``Mol.multiplicity`` or ``Mol.unpaired_electrons`` fixes the numbers of alpha and beta electrons. A singlet is
    calculated without spin polarization unless ``dft.spin_polarized`` is True, and without a given spin state True
    leaves the moment free. Contradictions raise a ValueError.
    """
    mol = dft.mol
    nalpha, nbeta, specified = mol.spin_state()
    spin_polarized = dft.spin_polarized
    if spin_polarized not in (None, True, False):
        raise ValueError('spin_polarized must be True, False or None, not ' + repr(spin_polarized) + '.')
    if spin_polarized is False and nalpha != nbeta and (specified or (nalpha + nbeta) % 2):
        raise ValueError('spin_polarized=False is not possible with ' + str(nalpha) + ' alpha and ' + str(nbeta)
                         + ' beta electrons (multiplicity ' + str(nalpha - nbeta + 1) + '). Leave it at None, or change '
                         'the charge or the multiplicity of the Mol object.')
    if spin_polarized is False or (spin_polarized is None and nalpha == nbeta):
        if dft.atomic_moments is not None:
            raise ValueError('atomic_moments is only used in a spin-polarized calculation: set spin_polarized=True.')
        return None
    notes = []
    if spin_polarized and not specified:
        moments = _starting_moments(dft, None, notes)
        nelectrons = nalpha + nbeta
        unpaired = float(np.clip(moments.sum(), -nelectrons, nelectrons))
        return SpinSetup(0.5 * (nelectrons + unpaired), 0.5 * (nelectrons - unpaired), moments, notes, free=True)
    if not specified:
        note = mol.default_unpaired_electrons()[1]
        if note:
            notes.append(note)
    setup = SpinSetup(nalpha, nbeta, None, notes)
    setup.moments = _starting_moments(dft, nalpha - nbeta, notes)
    return setup


def _starting_moments(dft, unpaired, notes):
    """Unpaired electrons per atom of the starting density, from ``dft.atomic_moments`` or from the free atoms.
    ``unpaired`` is their fixed sum, or None if it is free."""
    mol = dft.mol
    ghost = mol.ghost_mask()
    if dft.atomic_moments is not None:
        moments = np.array(dft.atomic_moments, dtype=np.float64).reshape(-1)
        if moments.shape[0] != mol.natoms:
            raise ValueError('atomic_moments has ' + str(moments.shape[0]) + ' entries for ' + str(mol.natoms) + ' atoms.')
        if not np.all(np.isfinite(moments)):
            raise ValueError('atomic_moments must be finite numbers.')
        if np.any(moments[ghost] != 0.0):
            raise ValueError('atomic_moments must be 0 for ghost atoms, which have no electrons.')
        if unpaired is not None and abs(moments.sum() - unpaired) > 1e-6:
            notes.append('atomic_moments add up to ' + format(moments.sum(), 'g') + ' unpaired electrons and the spin state '
                         'has ' + str(unpaired) + ': the starting densities are scaled to the numbers of electrons.')
        return moments
    moments = Guess.free_atom_moments(mol)
    if unpaired is None:
        return moments
    if moments.sum() > 0:
        return moments * (unpaired / moments.sum())
    # only closed-shell atoms, e.g. He2+
    return np.where(ghost, 0.0, unpaired / max(1, np.count_nonzero(~ghost)))


def _electrons(dmat, S):
    return float(np.vdot(dmat, S))


def _guess_densities(dft, setup, mol, basis, S):
    """Starting densities of the two spins by ``dft.dmat_guess_method``."""
    method = str(dft.dmat_guess_method).strip().lower()
    dmats = None
    if method == 'sano':
        try:
            dmats, info = Guess.sano_dmat(mol, basis, S=S, moments=setup.moments)
        except ValueError as error:
            print('\nWARNING: SANO initial guess not available (' + str(error) + ')')
            print('Falling back to the core-Hamiltonian guess.\n', flush=True)
            dft.guess_info = None
        else:
            dft.guess_info = info
            dft._print_sano_summary(info)
            if np.max(np.abs(info['moments'] - setup.moments), initial=0.0) > 1e-6:
                print('Note: the atoms have no room for all the unpaired electrons of the starting density. Moments used: '
                      + ', '.join(format(m, '.2f') for m in info['moments']) + '\n', flush=True)
            dmats = _scale_to_electrons(dmats, S, setup)
    elif method not in ('core', 'hcore', '1e'):
        raise ValueError("Unknown dmat_guess_method '" + str(dft.dmat_guess_method) + "'. Available: 'core', 'sano'.")
    if dmats is None:
        orbitals = scipy.linalg.eigh(dft.getCoreH(mol, basis), S)[1]
        dmats = tuple(orbitals[:, :n] @ orbitals[:, :n].T for n in (int(round(setup.nalpha)), int(round(setup.nbeta))))
        if dft.atomic_moments is not None:
            print('Note: the core-Hamiltonian guess does not use atomic_moments.\n', flush=True)
    return dmats


def _scale_to_electrons(dmats, S, setup):
    """The two densities scaled to the numbers of electrons of ``setup``."""
    total = dmats[0] + dmats[1]
    nelectrons = _electrons(total, S)
    scaled = []
    for dmat, n in zip(dmats, (setup.nalpha, setup.nbeta)):
        ns = _electrons(dmat, S)
        if n == 0:
            scaled.append(np.zeros_like(dmat))
        elif ns > 1e-6 * n:
            scaled.append(dmat if abs(ns - n) < 1e-10 * n else dmat * (n / ns))
        else:                       # nothing of this spin in the starting moments
            scaled.append(total * (n / nelectrons))
    return tuple(scaled)


def starting_densities(dft, setup, mol, basis, S, pruning_guess=False):
    """
    The densities of the two spins that start the SCF, in the Cartesian AO basis, and the total density of the initial
    guess for the pruning of the grid (None unless ``pruning_guess`` asks for it).

    ``dft.dmat`` may hold a pair ``(alpha, beta)``, the total density of the previous spin-polarized SCF (whose spin
    densities are then used), or any other total density, which is divided in the ratio of the electron numbers.
    """
    user = dft.dmat
    guess = None
    if user is None or pruning_guess:
        guess = _guess_densities(dft, setup, mol, basis, S)
    if user is None:
        dmats = guess
    elif isinstance(user, (tuple, list)) or np.ndim(user) == 3:
        if len(user) != 2:
            raise ValueError('The starting density of a spin-polarized calculation is a pair (alpha, beta).')
        dmats = tuple(np.asarray(d, dtype=np.float64) for d in user)
    elif user is dft._total_of_spins and dft.dmat_alpha is not None:
        dmats = (dft.dmat_alpha, dft.dmat_beta)
    else:
        user = np.asarray(user, dtype=np.float64)
        dmats = tuple(user * (n / max(1, setup.nelectrons)) for n in (setup.nalpha, setup.nbeta))
        print('The starting density is divided between the spins in the ratio of the numbers of electrons.', flush=True)
    if dft.sao:
        dmats = tuple(d if d.shape == S.shape else basis.sph2cart_dmat_blockwise(d) for d in dmats)
    if any(d.shape != S.shape for d in dmats):
        raise ValueError('The starting density matrices have the shape ' + str(dmats[0].shape) + ' instead of ' + str(S.shape) + '.')
    return dmats, (guess[0] + guess[1] if pruning_guess else None)


def spin_square(dmat_alpha, dmat_beta, S, nalpha, nbeta):
    """<S^2> of the determinant with the density matrices ``dmat_alpha`` and ``dmat_beta`` (occupations 0 and 1)."""
    return float(0.25 * (nalpha - nbeta) ** 2 + 0.5 * (nalpha + nbeta) - np.vdot(dmat_alpha @ S, S @ dmat_beta))


def mulliken_populations(mol, basis, S, dmat_alpha, dmat_beta):
    """Mulliken charges and spin populations (alpha minus beta electrons) of the atoms."""
    atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
    alpha, beta = (np.bincount(atoms, weights=np.einsum('ij,ij->i', d, S), minlength=mol.natoms)
                   for d in (dmat_alpha, dmat_beta))
    return np.asarray(mol.Zcharges, dtype=np.float64) - alpha - beta, alpha - beta


def spin_summary(dft):
    """
    The spin state of a converged spin-polarized calculation as a dictionary of plain numbers and lists, or None after a
    closed-shell one. The HOMO-LUMO gaps (Hartree) are those of the alpha and beta orbitals and, as ``gap``, the one
    between the highest occupied and the lowest empty orbital of both spins.
    """
    if dft.nalpha is None:
        return None
    pairs = [_frontier(e, occ) for e, occ in zip((dft.mo_energies_alpha, dft.mo_energies_beta),
                                                 (dft.mo_occupations_alpha, dft.mo_occupations_beta))
             if e is not None]
    homos, lumos = ([p[i] for p in pairs if p[i] is not None] for i in range(2))
    return {'nalpha': int(dft.nalpha), 'nbeta': int(dft.nbeta), 'S2': float(dft.S2),
            'atomic_charges': [float(q) for q in dft.atomic_charges],
            'atomic_spin_populations': [float(m) for m in dft.atomic_spin_populations],
            'gap': float(min(lumos) - max(homos)) if homos and lumos else None,
            'gaps': [None if homo is None or lumo is None else float(lumo - homo) for homo, lumo in pairs]}


class _DIIS:
    """Pulay's extrapolation of a pair of matrices (one per spin) with one set of coefficients, from the sum of the overlaps
    of their error matrices."""

    def __init__(self, space):
        self.space = space
        self.matrices = []
        self.errors = []
        self.overlaps = np.zeros((0, 0))

    def extrapolate(self, matrices, errors):
        self.matrices.append(matrices)
        self.errors.append(errors)
        n = len(self.errors)
        overlaps = np.zeros((n, n))
        overlaps[:-1, :-1] = self.overlaps
        for i in range(n):
            overlaps[i, -1] = overlaps[-1, i] = sum(_inner(a, b) for a, b in zip(self.errors[i], errors))
        if n > self.space:
            self.matrices.pop(0)
            self.errors.pop(0)
            overlaps = overlaps[1:, 1:]
            n -= 1
        self.overlaps = overlaps
        if overlaps[-1, -1] <= 0.0:         # converged exactly: nothing to extrapolate
            return matrices
        # Minimize w^T B w with sum(w) = 1. The errors are normalized first, because they differ by many orders of
        # magnitude, and the eigenvalues of their overlaps bounded, because they can be linearly dependent.
        scale = 1.0 / np.sqrt(np.maximum(np.diag(overlaps), 1e-300))
        values, vectors = scipy.linalg.eigh(overlaps * np.outer(scale, scale))
        scale /= scale.max()
        weights = scale * (vectors @ ((vectors.T @ scale) / np.maximum(values, 1e-14)))
        weights /= weights.sum()
        return [sum(float(w) * m[s] for w, m in zip(weights, self.matrices)) for s in range(2)]


def _commutators(S, dmats, matrices):
    """The errors F_s D_s S - S D_s F_s of the Kohn-Sham matrices."""
    errors = []
    for dmat, matrix in zip(dmats, matrices):
        fds = np.linalg.multi_dot([matrix, dmat, S]) if isinstance(S, np.ndarray) else matrix @ dmat @ S
        errors.append(fds - fds.T)
    return errors


def _inner(a, b):
    """``sum_ij a_ij b_ij`` of two real matrices (NumPy, or CuPy on the GPU) as a float."""
    if isinstance(a, np.ndarray):
        return float(np.vdot(a, b))
    from pyfock.DFT import _inner_product_cupy
    return _inner_product_cupy(a, b)


def _occupy(energies, nocc):
    """Occupations (0 or 1) of the ``nocc`` lowest orbitals."""
    occupations = np.zeros(energies.shape[0])
    occupations[np.argsort(energies, kind='stable')[:nocc]] = 1.0
    return occupations


def _fermi_occupations(energies, nelectrons, temperature):
    """Fermi-Dirac occupations of the orbitals of both spins with one Fermi level."""
    levels = np.concatenate(energies)

    def occupations(level):
        return 1.0 / (1.0 + np.exp(np.clip((levels - level) / temperature, -200.0, 200.0)))

    low, high = levels.min() - 50.0 * temperature, levels.max() + 50.0 * temperature
    for _ in range(200):
        middle = 0.5 * (low + high)
        if occupations(middle).sum() < nelectrons:
            low = middle
        else:
            high = middle
    f = occupations(0.5 * (low + high))
    f[f < 1e-12] = 0.0
    return [f[:energies[0].shape[0]], f[energies[0].shape[0]:]]


def _electron_move(energies, occupations):
    """1 if an electron should change from alpha to beta to fill the lowest orbitals of both spins, -1 for the opposite,
    otherwise 0."""
    (homo_a, lumo_a), (homo_b, lumo_b) = (_frontier(e, occ) for e, occ in zip(energies, occupations))
    down = homo_a - lumo_b if homo_a is not None and lumo_b is not None else -1.0
    up = homo_b - lumo_a if homo_b is not None and lumo_a is not None else -1.0
    if max(down, up) < 1e-4:
        return 0
    return 1 if down > up else -1


def _frontier(energies, occupations):
    """Energies of the highest occupied and the lowest empty orbital, None for one that does not exist."""
    occupied = energies[occupations > 1e-8]
    empty = energies[occupations <= 1e-8]
    return (occupied.max() if occupied.size else None), (empty.min() if empty.size else None)


def run_scf(dft, setup, dmats, ctx):
    """
    The SCF iterations. ``ctx`` holds what `DFT.scf` has prepared: the matrices ``S``, ``S_sao``, ``T``, ``V``, ``V_ecp`` and
    ``H``, the orthogonalizer ``x_ortho``, the builders ``coulomb(dmat)`` -> (J, energy) and ``exchange(dmat, factor)`` of
    density fitting or ``four_center_jk(dmat)``, the grid with its plan, and the settings of the run.

    The densities, orbitals and energies are stored on ``dft``. Returns the total energy, the convergence, the number
    of the last iteration and the wall times.

    With ``ctx.use_gpu`` the matrices of ``ctx`` are CuPy arrays and the densities, the Kohn-Sham matrices, DIIS and the
    diagonalizations stay on the device; ``ctx.precision`` is then the precision of the exchange-correlation term and of
    RI-K (single precision until the energy has settled, ``DFT.dynamic_precision``). The results are stored on ``dft``
    as NumPy arrays.
    """
    mol, basis = ctx.mol, ctx.basis
    ncores = ctx.ncores
    S, S_sao = ctx.S, ctx.S_sao
    gpu = bool(getattr(ctx, 'use_gpu', False))
    if gpu:
        import cupy as cp
        from pyfock import Basis_cupy
        xp, to_host = cp, cp.asnumpy
        precision = np.dtype(ctx.precision)
        if ctx.x_ortho is None:
            # once per SCF: the overlap matrix does not change
            ctx.x_ortho = dft.orthogonalizer_cupy(S_sao if dft.sao else S)
    else:
        xp, to_host = np, np.asarray
        precision = np.dtype(np.float64)
    single = previous_single = False    # the energy of this and of the previous iteration is a single-precision one
    is_hf = ctx.xc == 'HF'
    has_exx = ctx.has_exx
    incremental = not ctx.isDF and (ctx.direct_scf or ctx.coul_algo == 2)
    nocc = [setup.nalpha, setup.nbeta]
    free = setup.free
    temperature = 0.0
    if free:
        exchange_fraction = 1.0 if is_hf else float(dft.exx_coef or 0.0) + float(dft.exx_coef_lr or 0.0)
        temperature = TEMPERATURE_START + TEMPERATURE_EXCHANGE * max(0.0, exchange_fraction)
    moment = nocc[0] - nocc[1]
    states = {}                 # free moment: the converged states by their numbers of alpha electrons
    level_shift = float(dft.level_shift or 0.0)
    damping = float(dft.damping or 0.0)
    times = SimpleNamespace(coulomb=0.0, exchange=0.0, xc=0.0, nlc=0.0, diis=0.0, diagonalization=0.0)

    norbitals = min(ctx.x_ortho.shape[1] if ctx.x_ortho is not None else S.shape[0], S_sao.shape[0] if dft.sao else S.shape[0])
    if max(nocc) > norbitals:
        raise ValueError('The basis set has only ' + str(norbitals) + ' orbitals for ' + str(max(nocc))
                         + ' electrons of one spin: choose a lower multiplicity or a larger basis set.')
    dft.mo_occupations = dft.mo_coefficients = dft.mo_energies = None
    dmats = [xp.asarray(d, dtype=np.float64) for d in dmats] if gpu else list(dmats)
    dmat_device = dmats[0] + dmats[1]
    dmat = to_host(dmat_device) if gpu else dmat_device     # the total density on the host
    factors = [None, None]          # dmats[s] = factors[s] @ factors[s].T, from the last diagonalization
    dmats_old = [0.0, 0.0]
    dmat_old = 0.0
    mixed = False
    diis = _DIIS(dft.diisSpace)
    J = 0.0
    K = [0.0, 0.0]
    Exc = Enlc = Eexchange = 0.0
    Etot = 0.0
    energy_change = float('inf')
    energies = orbitals = occupations = None
    converged = False
    itr = 1
    incremental_start = 1       # the iteration that builds J and K from the complete density

    while itr <= ctx.max_itr:
        start_iteration = timer()
        if itr > 1:
            print('\nDensity matrix difference norm: ', np.linalg.norm(dmat - dmat_old), '\n', flush=True)

        # Coulomb and exact-exchange matrices
        if ctx.isDF:
            J, Ecoul_fit = ctx.coulomb(dmat)
            if has_exx:
                start = timer()
                K = [ctx.exchange(dmats[s], factors[s], precision) if nocc[s] else xp.zeros_like(S) for s in range(2)]
                times.exchange += timer() - start
        else:
            start = timer()
            if ctx.direct_scf:
                print('\nCalculating four centered two electron integrals (ERIs)...\n\n', flush=True)
            # The change of the density with every iteration is what the screening works on (direct_scf, coul_algo=2)
            step = incremental and itr > incremental_start
            if has_exx:
                # the four-center matrices are built from and returned as NumPy arrays, also by the GPU kernels
                parts = [[xp.asarray(m) for m in ctx.four_center_jk(to_host(dmats[s] - dmats_old[s] if step else dmats[s]))]
                         if nocc[s] else (0.0, 0.0) for s in range(2)]
                J = (J if step else 0.0) + parts[0][0] + parts[1][0]
                K = [(K[s] if step else 0.0) + parts[s][1] if nocc[s] else xp.zeros_like(S) for s in range(2)]
            else:
                J = (J if step else 0.0) + xp.asarray(ctx.four_center_jk(dmat - dmat_old if step else dmat)[0])
            times.coulomb += timer() - start
            print('Cumulative time taken to evaluate Coulomb matrix: ' + str(round(times.coulomb, 2)) + ' seconds.\n', flush=True)
        if gpu:
            J = cp.asarray(J, dtype=cp.float64)
            ctx.stream.synchronize()

        # Exchange-correlation energy and potentials
        if not is_hf:
            start = timer()
            print('\n\n\n\nXC algo', 4 if gpu else 3)
            if gpu and ctx.skala is not None:
                Exc, *Vxc = Integrals.eval_xc_skala_spin_cupy(basis, dmats[0], dmats[1], ctx.grids, ctx.skala, ctx.xc_plan,
                                                              max_points_per_chunk=dft.skala_max_points_per_chunk,
                                                              cp_stream=ctx.stream, debug=ctx.debug)
            elif gpu:
                # Algorithm 4 for two spin densities: the leaves of the plan, batched GEMMs (Integrals.eval_xc_4_spin_cupy)
                Exc, *Vxc = Integrals.eval_xc_4_spin_cupy(basis, dmats[0], dmats[1], ctx.grids.weights, ctx.grids.coords,
                                                          ctx.xc, dft.use_libxc, plan=ctx.xc_plan, ncores=ncores,
                                                          precision=precision, debug=ctx.debug, cp_stream=ctx.stream,
                                                          ao_cache=ctx.save_ao_values)
            elif ctx.skala is not None:
                Exc, *Vxc = Integrals.eval_xc_skala_spin(basis, dmats[0], dmats[1], ctx.grids, ctx.skala, ctx.xc_plan, ncores,
                                                         ctx.list_ao_values, tuple(factors), dft.skala_max_points_per_chunk)
            else:
                Exc, *Vxc = Integrals.eval_xc_3_spin(basis, dmats[0], dmats[1], ctx.grids.weights, ctx.grids.coords, ctx.xc,
                                                     dft.use_libxc, ncores=ncores, list_ao_values=ctx.list_ao_values,
                                                     plan=ctx.xc_plan, debug=ctx.debug, density_factors=tuple(factors))
            times.xc += timer() - start
            if ctx.nonlocal_term is not None:
                start = timer()
                Enlc, Vnlc = ctx.nonlocal_term.scf_energy_and_potential(dmat_device, energy_change, 0.01 * ctx.conv_crit)
                Vxc = [V + Vnlc for V in Vxc]
                times.nlc += timer() - start

        # Energy
        Enuc = _inner(dmat_device, ctx.V)
        Eecp = 0.0 if ctx.V_ecp is None else _inner(dmat_device, ctx.V_ecp)
        Ekin = _inner(dmat_device, ctx.T)
        Ecoul = 0.5 * _inner(dmat_device, J)
        if ctx.isDF and ctx.DF_algo in (6, 10, 11, 12):
            Ecoul = 2.0 * Ecoul - 0.5 * float(Ecoul_fit)
        if has_exx:
            Eexchange = -0.5 * sum(_inner(d, k) for d, k in zip(dmats, K))    # K contains the coefficients
        Exc, Enlc = float(Exc), float(Enlc)
        Etot_new = Enuc + Eecp + Ekin + ctx.Enn + Ecoul + Exc + Enlc + Eexchange
        dft.scf_energies.append(Etot_new)
        terms = {'Total_energy': Etot_new, 'Kinetic_energy': Ekin, 'Nuclear_repulsion_energy': ctx.Enn, 'J_energy': Ecoul,
                 'Nuc_energy': Enuc, 'ECP_energy': Eecp}
        if not is_hf:
            terms.update(XC_energy=Exc, NLC_energy=Enlc)
        if has_exx:
            terms.update(Exx_energy=Eexchange)
        vars(dft).update(terms)
        print(f'\n\n\n------Iteration {itr}--------\n\n', flush=True)
        _print_energies(terms, ctx, is_hf, has_exx)
        print('Energy difference : ', abs(Etot_new - Etot), flush=True)

        energy_change = abs(Etot_new - Etot)
        Etot = Etot_new
        # On the GPU the energy is a double-precision one only when its exchange-correlation and exchange terms are,
        # and it is compared with one of the same kind
        previous_single, single = single, precision == np.float32 and (not is_hf or (has_exx and ctx.isDF))
        if single and energy_change < 5e-7 * abs(Etot):
            precision = np.dtype(np.float64)
            print('\nSwitching to double precision for ' + ctx.dyn_terms + ' after ' + str(itr) + ' iterations!', flush=True)
        converged = energy_change < ctx.conv_crit and not mixed and not temperature and not single and not previous_single
        if converged and free:
            states[nocc[0]] = (Etot, list(nocc), dmats, energies, orbitals, occupations, terms)
            move = _electron_move(energies, occupations) if energies is not None else 0
            best = min(states.values(), key=lambda state: state[0])
            if move and len(states) <= MAX_ELECTRON_MOVES and nocc[0] - move not in states and best[0] == Etot:
                converged = False
                itr += 1
                nocc = [nocc[0] - move, nocc[1] + move]
                occupations = [_occupy(e, n) for e, n in zip(energies, nocc)]
                dmats, factors = _spin_densities(dft, ctx, orbitals, occupations)
                dmat_device = dmats[0] + dmats[1]
                dmat = to_host(dmat_device) if gpu else dmat_device
                incremental_start = itr
                diis = _DIIS(dft.diisSpace)
                print('\nAn occupied orbital of one spin lies above an empty one of the other spin: one electron changes its '
                      'spin.\nUnpaired electrons: ' + str(abs(nocc[0] - nocc[1])) + '\n', flush=True)
                continue
            if best[0] < Etot:
                Etot, nocc, dmats, energies, orbitals, occupations, terms = best
                dmat_device = dmats[0] + dmats[1]
                dmat = to_host(dmat_device) if gpu else dmat_device
                vars(dft).update(terms)
                print('\nThe previous state with ' + str(abs(nocc[0] - nocc[1])) + ' unpaired electrons has the lower energy '
                      'and is kept.\n', flush=True)
                _print_energies(terms, ctx, is_hf, has_exx)
        if converged:
            print('\nSCF Converged after ' + str(itr) + ' iterations!', flush=True)
            print('\n-------------------------------------', flush=True)
            print('Total Energy = ', Etot, flush=True)
            print('-------------------------------------\n\n', flush=True)
            break
        itr += 1
        if itr > ctx.max_itr:
            print('\nSCF NOT Converged after ' + str(itr - 1) + ' iterations!', flush=True)
            print('A small gap between occupied and empty orbitals is the usual reason. level_shift (e.g. 0.3) or damping '
                  '(e.g. 0.3) of the DFT object can help.\n', flush=True)

        # Kohn-Sham matrices
        with threadpool_limits(limits=ncores, user_api='blas'):
            KS = []
            for s in range(2):
                F = ctx.H + J
                if not is_hf:
                    F = F + Vxc[s]
                if has_exx:
                    F = F - K[s]
                if dft.sao and gpu:
                    Basis_cupy.spherical_projection_inplace_cupy(F, basis)
                elif dft.sao:
                    # Only what the spherical functions carry (see DFT.scf)
                    basis.spherical_projection_inplace(F)
                KS.append(F)
            start = timer()
            if not temperature:
                KS = diis.extrapolate(KS, _commutators(S, dmats, KS))
            times.diis += timer() - start

            start = timer()
            shifted = level_shift and not temperature
            energies, orbitals = [], []
            for s in range(2):
                F = KS[s]
                if shifted:
                    F = F + level_shift * (S - S @ dmats[s] @ S)
                if gpu:
                    # diagonalized on the device; the orbital energies decide the occupations on the host
                    e, c = dft.solve_cupy(Basis_cupy.cart2sph_operator_cupy(F, basis) if dft.sao else F,
                                          S_sao if dft.sao else S, orthogonalize=True, x=ctx.x_ortho)
                    e = cp.asnumpy(e)
                elif dft.sao:
                    e, c = dft.solve(basis.cart2sph_operator_blockwise(F), S_sao, orthogonalize=ctx.orthogonalize, x=ctx.x_ortho)
                else:
                    e, c = dft.solve(F, S, orthogonalize=ctx.orthogonalize, x=ctx.x_ortho)
                energies.append(e)
                orbitals.append(c)
            if temperature:
                occupations = _fermi_occupations(energies, setup.nelectrons, temperature)
                nocc = [float(occ.sum()) for occ in occupations]
                moment_old, moment = moment, nocc[0] - nocc[1]
                print(f'\nUnpaired electrons: {moment:.4f} (occupations at k_B T = {temperature:.4f} Hartree)', flush=True)
                settled = temperature == TEMPERATURE_END and abs(moment - moment_old) < MOMENT_SETTLED
                temperature = max(TEMPERATURE_END, TEMPERATURE_FACTOR * temperature)
                if settled or itr > SMEARED_ITERATIONS:
                    temperature = 0.0
                    nelectrons = int(round(setup.nelectrons))
                    nalpha = min(nelectrons, max(0, int(round(nocc[0]))))
                    nocc = [nalpha, nelectrons - nalpha]
                    diis = _DIIS(dft.diisSpace)
                    print('The numbers of electrons are fixed at ' + str(nocc[0]) + ' alpha and ' + str(nocc[1]) + ' beta.', flush=True)
            if not temperature:
                occupations = [_occupy(e, n) for e, n in zip(energies, nocc)]
                if shifted:
                    for e, occ in zip(energies, occupations):
                        e[occ == 0] -= level_shift
            dmats_new, factors = _spin_densities(dft, ctx, orbitals, occupations)
        dmats_old, dmat_old = dmats, dmat
        KS = None
        if temperature:
            # The errors F_s D_s S - S D_s F_s do not see a wrong moment when symmetry determines the orbitals, so the
            # densities are extrapolated, with their change as the error
            changes = [new - old for new, old in zip(dmats_new, dmats)]
            errors = [change @ S for change in changes]
            simple = [old + SMEARED_MIXING * change for old, change in zip(dmats, changes)]
            dmats_new = diis.extrapolate(simple, errors)
            moment_in = _inner(dmats[0] - dmats[1], S)
            if (_inner(dmats_new[0] - dmats_new[1], S) - moment_in) * (moment - moment_in) < 0:
                # The extrapolation returns to an unstable solution the moment is leaving, e.g. the one without a moment
                dmats_new = simple
        mixed = bool(temperature) or (damping > 0 and energy_change > DAMPING_END)
        if mixed and not temperature:
            dmats_new = [(1.0 - damping) * new + damping * old for new, old in zip(dmats_new, dmats)]
        if mixed:
            factors = [None, None]
        dmats = dmats_new
        dmat_device = dmats[0] + dmats[1]
        dmat = to_host(dmat_device) if gpu else dmat_device
        for spin, e, occ in zip(('alpha', 'beta'), energies, occupations):
            homo, lumo = _frontier(e, occ)
            if homo is not None and lumo is not None and not temperature:
                gap = lumo - homo
                print(f'\n\nHOMO-LUMO gap ({spin}): {gap} au', flush=True)
                print(f'HOMO-LUMO gap ({spin}): {gap*Data.au2eVFactor:.3f} eV', flush=True)
        times.diagonalization += timer() - start

        print('\n\nTime taken for the previous iteration: ' + str(round(timer() - start_iteration, 2)) + ' seconds \n\n', flush=True)
        if gpu:
            Vxc = None
            cp.get_default_memory_pool().free_all_blocks()

    if gpu:
        # The results leave the device: they are small next to the work done with them
        ctx.stream.synchronize()
        dmats = [cp.asnumpy(d) for d in dmats]
        S = cp.asnumpy(S)
        orbitals = None if orbitals is None else [cp.asnumpy(c) for c in orbitals]
    dft.nalpha, dft.nbeta = (int(round(n)) for n in nocc)
    dft.dmat_alpha, dft.dmat_beta = dmats
    dft.dmat = dft._total_of_spins = dmat
    dft.mo_coefficients_alpha, dft.mo_coefficients_beta = orbitals or (None, None)
    dft.mo_energies_alpha, dft.mo_energies_beta = energies or (None, None)
    dft.mo_occupations_alpha, dft.mo_occupations_beta = occupations or (None, None)
    dft.S2 = spin_square(dmats[0], dmats[1], S, *nocc)
    dft.atomic_charges, dft.atomic_spin_populations = mulliken_populations(mol, basis, S, *dmats)
    _print_summary(dft, free, energies, occupations)
    return SimpleNamespace(energy=Etot, converged=converged, itr=min(itr, ctx.max_itr + 1), dmat=dmat, times=times)


def _spin_densities(dft, ctx, orbitals, occupations):
    """The density matrices of both spins (Cartesian AO basis) and their factors, D = factor @ factor.T."""
    dmats, factors = [], []
    gpu = bool(getattr(ctx, 'use_gpu', False))
    if gpu:
        import cupy as cp
        from pyfock import Basis_cupy
    for c, occ in zip(orbitals, occupations):
        if gpu:
            # the orbitals are on the device
            factor = cp.ascontiguousarray(c[:, cp.asarray(np.flatnonzero(occ > 0))] * cp.asarray(np.sqrt(occ[occ > 0])))
        else:
            factor = c[:, occ > 0] * np.sqrt(occ[occ > 0])
        d = factor @ factor.T
        if dft.sao and gpu:
            factor = ctx.c2sph_mat.T @ factor
            d = Basis_cupy.sph2cart_dmat_cupy(d, ctx.basis)
        elif dft.sao:
            factor = ctx.c2sph_mat.T @ factor
            d = ctx.basis.sph2cart_dmat_blockwise(d)
        dmats.append(d)
        factors.append(factor)
    return dmats, factors


def _line(label, value):
    return f'{label:<{LABEL_WIDTH}}{value:>20.13f}'


def _print_energies(terms, ctx, is_hf, has_exx):
    """The table of the energy terms, with the lines of a closed-shell calculation."""
    print('Energies (in Hartrees)\n')
    print(_line('Electron-Nuclear Energy', terms['Nuc_energy']))
    if ctx.V_ecp is not None:
        print(_line('ECP Energy', terms['ECP_energy']))
    print(_line('Nuclear repulsion Energy', terms['Nuclear_repulsion_energy']))
    print(_line('Kinetic Energy', terms['Kinetic_energy']))
    print(_line('Coulomb Energy', terms['J_energy']))
    if is_hf:
        print(_line('Exchange Energy', terms['Exx_energy']))
    else:
        print(_line('Exchange-Correlation Energy', terms['XC_energy']))
        if ctx.nonlocal_term is not None:
            print(_line('Nonlocal Correlation Energy', terms['NLC_energy']))
        if has_exx:
            print(_line('Exact Exchange Energy', terms['Exx_energy']))
    print('-' * (LABEL_WIDTH + 20))
    print(_line('Total Energy', terms['Total_energy']))
    print('-' * (LABEL_WIDTH + 20) + '\n\n\n', flush=True)


def _print_summary(dft, free, energies, occupations):
    """Spin state, frontier orbitals and Mulliken populations after the last iteration."""
    mol = dft.mol
    print('\n------------------------------------------------------')
    print('Spin state and populations')
    print('------------------------------------------------------\n')
    unpaired = abs(dft.nalpha - dft.nbeta)
    s = 0.5 * unpaired
    ideal = s * (s + 1.0)
    if free:
        print('Number of alpha electrons:  ' + str(dft.nalpha))
        print('Number of beta electrons:   ' + str(dft.nbeta))
        print(f"{'Spin multiplicity found (2S+1)':<{LABEL_WIDTH}}{unpaired + 1:>20d}")
    else:
        print(f"{'Spin multiplicity (2S+1)':<{LABEL_WIDTH}}{unpaired + 1:>20d}")
    print(_line('<S^2>', dft.S2))
    print(_line('<S^2> of a pure spin state', ideal))
    if dft.S2 - ideal > 0.1 * max(ideal, 0.75):
        print('Note: <S^2> is more than 10 % above the value of a pure spin state: the wave function is spin-contaminated.')
    if energies is not None and dft.nalpha + dft.nbeta == sum(np.count_nonzero(occ) for occ in occupations):
        frontier = [_frontier(e, occ) for e, occ in zip(energies, occupations)]
        for name, (homo, lumo) in zip(('Alpha', 'Beta'), frontier):
            for orbital, value in (('HOMO', homo), ('LUMO', lumo)):
                if value is not None:
                    print(_line(name + ' ' + orbital + ' energy', value))
        changes = ('lower', 'higher') if dft.nalpha >= dft.nbeta else ('higher', 'lower')
        for (homo, _), (_, lumo), change in ((frontier[0], frontier[1], changes[0]), (frontier[1], frontier[0], changes[1])):
            if homo is not None and lumo is not None and homo > lumo + 1e-6:
                print('Note: an occupied orbital of one spin lies above an empty one of the other spin: a state with a '
                      + change + ' multiplicity may have a lower energy.')
    print('\nMulliken population analysis')
    print(f"{'Atom':<12}{'Charge':>16}{'Spin population':>20}")
    for i in range(mol.natoms):
        print(f'{i + 1:>5} {str(mol.atomicSpecies[i]):<6}{dft.atomic_charges[i]:>16.6f}{dft.atomic_spin_populations[i]:>20.6f}')
    print(f"{'Sum':<12}{np.sum(dft.atomic_charges):>16.6f}{np.sum(dft.atomic_spin_populations):>20.6f}")
    print('------------------------------------------------------\n', flush=True)
