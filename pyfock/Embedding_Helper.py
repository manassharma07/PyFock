"""
Shared machinery of the embedding modules :mod:`pyfock.FDE` (frozen-density embedding) and
:mod:`pyfock.sDFT` (subsystem DFT): partitioning of a molecule into subsystems, subsystem
molecules and basis sets, the starting density, the density-fitted and the four-center Coulomb
terms of a density that is a sum of subsystem densities, DIIS, the Harris energy of the converged
subsystem densities (:func:`harris_energy`), and the conversion of AO matrices to the conventions
of other programs (for exporting the embedding potential).
"""
from timeit import default_timer as timer

import numpy as np
import numba
import scipy.linalg
from scipy.linalg.blas import dtrsv

from . import Integrals
from . import Guess
from .Basis import Basis
from .Data import Data
from .Mol import Mol
from .Integrals import df_algo11_exchange as df11x
from .Integrals import df_algo11_helpers as df11
from .Integrals import df_algo12_helpers as df12
from .Integrals import jk_4c2e
from .Integrals.cholesky_helpers import cho_solve_rows, cho_factor_rows_blocked
from .Integrals import coulomb_metric_sparse as cms
from .Integrals import coulomb_metric_solver as cmsolve

__all__ = ['detect_subsystems', 'basis_blocks', 'submolecule', 'atomic_guess', 'atomic_guess_blocks',
           'nuclear_repulsion', 'nuclear_repulsion_between', 'OrbitalSpace', 'DIIS', 'schwarz_factors', 'DensityFit',
           'DensityFitSparse', 'FourCenterCoulomb', 'harris_energy', 'ao_transformation', 'convert_ao_matrix',
           'write_turbomole_matrix']


# ---------------------------------------------------------------------------------------
# Subsystems
# ---------------------------------------------------------------------------------------
def detect_subsystems(mol, bond_scale=1.25):
    """
    Split a molecule into its covalently bound fragments.

    Two atoms are bonded when their distance is below ``bond_scale`` times the sum of their
    covalent radii; the subsystems are the connected components of that graph (for a water
    cluster: one subsystem per molecule).

    Returns
    -------
    list of list of int
        Atom indices of every subsystem, each sorted, the subsystems in the order of their
        first atom.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    natoms = int(mol.natoms)
    if natoms == 0:
        return []
    numbers = np.asarray(mol.element_numbers(), dtype=np.int64)
    radii = np.empty(natoms)
    for i, z in enumerate(numbers):
        try:
            radii[i] = float(Data.covalentRadius[int(z)])
        except (ValueError, IndexError):
            radii[i] = 1.5
    radii[radii <= 0.0] = 0.4
    coords = np.asarray(mol.coords, dtype=np.float64).reshape(-1, 3)
    pairs = cKDTree(coords).query_pairs(2.0 * float(radii.max()) * bond_scale, output_type='ndarray')
    if pairs.shape[0]:
        d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        pairs = pairs[d < bond_scale * (radii[pairs[:, 0]] + radii[pairs[:, 1]])]
    graph = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(natoms, natoms))
    ncomp, labels = connected_components(graph, directed=False)
    # the components in the order of their first atom, the atoms of each in ascending order
    first = np.full(ncomp, natoms, dtype=np.int64)
    np.minimum.at(first, labels, np.arange(natoms))
    order = np.argsort(first)
    by_label = np.argsort(labels, kind='stable')
    bounds = np.searchsorted(labels[by_label], np.arange(ncomp + 1))
    return [by_label[bounds[c]:bounds[c + 1]].tolist() for c in order]


def basis_blocks(basis_string, species):
    """
    The basis-set (and ECP) blocks of the elements ``species`` taken from a basis-set string in
    TURBOMOLE format, one block per element. Building a :class:`pyfock.Basis` from this short
    string instead of the per-atom string of a large molecule keeps the parsing cheap.
    """
    wanted = {str(s).lower() for s in species}
    text = ''
    ecp_text = ''
    seen = set()
    for block in Basis._readTurbomoleBlocks(basis_string):
        words = block['header'].split()
        if not words or words[0].lower() not in wanted:
            continue
        is_ecp = block['section'] == 'ecp' or 'ecp' in block['header'].lower()
        key = (words[0].lower(), is_ecp)
        if key in seen:
            continue
        seen.add(key)
        if is_ecp:
            ecp_text += Basis._turbomoleBlockToString(block)
        else:
            text += Basis._turbomoleBlockToString(block)
    if ecp_text:
        text += '\n$ecp' + ecp_text
    return text


def basis_text(species, basis_name):
    """
    Basis-set string (TURBOMOLE format, one block per element) of the basis set ``basis_name`` for
    the elements ``species``, one block per element (``Basis.load(mol=...)`` gives one block per
    atom).
    """
    wanted = sorted({str(s) for s in species})
    return basis_blocks(''.join(Basis.load(atom=sp, basis_name=basis_name) for sp in wanted), wanted)


def _atom_label(mol, i, ghost=False):
    if ghost or str(mol.atomicSpecies[i]).lower() == 'ghost':
        return 'Ghost-' + str(mol.basisSpecies[i])
    return str(mol.atomicSpecies[i])


def submolecule(mol, atoms, charge=0, basis_string=None, ghost_atoms=(), unpaired_electrons=None):
    """
    The molecule made of the atoms ``atoms`` of ``mol`` (in that order), optionally followed by
    nothing else but with the atoms ``ghost_atoms`` of ``mol`` kept as ghost atoms (basis
    functions without nuclei or electrons) at their positions in the atom order of ``mol``.

    With ``ghost_atoms`` the returned molecule has all atoms ``sorted(atoms + ghost_atoms)`` in
    the order of ``mol``, so that its basis is the basis of that whole set (supermolecular basis
    expansion). ``basis_string`` (TURBOMOLE format, see :func:`basis_blocks`) defines the basis
    attached to the molecule as ``mol.basis``. The spin of ``mol`` belongs to the whole molecule and is not
    inherited: ``unpaired_electrons`` is that of the part.
    """
    ghost_atoms = set(int(i) for i in ghost_atoms)
    real = [int(i) for i in atoms]
    if ghost_atoms:
        order = sorted(set(real) | ghost_atoms)
    else:
        order = real
    atom_list = []
    for i in order:
        atom_list.append([_atom_label(mol, i, ghost=(i in ghost_atoms and i not in real)),
                          float(mol.coords[i][0]), float(mol.coords[i][1]), float(mol.coords[i][2])])
    basis = None if basis_string is None else {'all': basis_string}
    sub = Mol(atoms=atom_list, charge=0, basis=basis, unpaired_electrons=unpaired_electrons)
    # a positive charge removes electrons (the electron count of an ECP basis is already applied)
    sub.charge = int(charge)
    sub.nelectrons = int(sub.nelectrons) - int(charge)
    return sub


def nuclear_repulsion(mol):
    """Nuclear repulsion energy of a molecule (ghost atoms carry no charge)."""
    Z = np.asarray(mol.Zcharges, dtype=np.float64)
    R = np.asarray(mol.coordsBohrs, dtype=np.float64).reshape(-1, 3)
    e = 0.0
    for i in range(R.shape[0] - 1):
        if Z[i] == 0.0:
            continue
        d = np.sqrt(((R[i + 1:] - R[i]) ** 2).sum(axis=1))
        e += Z[i] * float(np.sum(Z[i + 1:] / d))
    return e


def nuclear_repulsion_between(mol_a, mol_b):
    """Repulsion energy between the nuclei of two molecules."""
    Za = np.asarray(mol_a.Zcharges, dtype=np.float64)
    Zb = np.asarray(mol_b.Zcharges, dtype=np.float64)
    Ra = np.asarray(mol_a.coordsBohrs, dtype=np.float64).reshape(-1, 3)
    Rb = np.asarray(mol_b.coordsBohrs, dtype=np.float64).reshape(-1, 3)
    e = 0.0
    for i in range(Ra.shape[0]):
        if Za[i] == 0.0:
            continue
        d = np.sqrt(((Rb - Ra[i]) ** 2).sum(axis=1))
        ok = (Zb != 0.0) & (d > 1e-10)
        e += Za[i] * float(np.sum(Zb[ok] / d[ok]))
    return e


# ---------------------------------------------------------------------------------------
# Starting density
# ---------------------------------------------------------------------------------------
_ATOM_GUESS_CACHE = {}


def _atomic_guess_atoms(mol, basis, basis_string=None):
    """Per atom: the first and last (exclusive) basis function and the density matrix of the free atom in
    them (None for ghost atoms and for elements without tabulated atomic orbitals)."""
    if basis_string is None:
        basis_string = basis.basisSet
    bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
    first = np.searchsorted(bf_atoms, np.arange(mol.natoms), side='left')
    last = np.searchsorted(bf_atoms, np.arange(mol.natoms), side='right')
    blocks = {}
    ecp_core = getattr(mol, 'ecp_core_electrons', [0] * mol.natoms)
    out = []
    for i in range(mol.natoms):
        if str(mol.atomicSpecies[i]).lower() == 'ghost' or mol.Zcharges[i] == 0:
            out.append(None)
            continue
        sp = str(mol.basisSpecies[i])
        n = int(last[i] - first[i])
        key = (sp.lower(), n, int(ecp_core[i]))
        if key not in blocks:
            cache_key = key + (hash(basis_blocks(basis_string, [sp])),)
            if cache_key not in _ATOM_GUESS_CACHE:
                try:
                    atom = Mol(atoms=[[sp, 0.0, 0.0, 0.0]], basis={'all': basis_blocks(basis_string, [sp])})
                    d, _ = Guess.sano_dmat(atom, atom.basis)
                    if d.shape[0] != n:
                        d = None
                except Exception:
                    d = None
                _ATOM_GUESS_CACHE[cache_key] = d
            blocks[key] = _ATOM_GUESS_CACHE[cache_key]
        out.append(blocks[key])
    return first, last, out


def atomic_guess(mol, basis, basis_string=None):
    """
    Superposition of spherically averaged atomic densities: every atom gets the density of its
    free atom (:func:`pyfock.Guess.sano_dmat` of the single atom in its own basis functions),
    so the matrix is block-diagonal in the atoms and costs one small calculation per element.
    Ghost atoms get no density.

    Returns the density matrix in the CAO representation; falls back to an empty block for
    elements without tabulated atomic orbitals (the first diagonalization then fills them).
    """
    nbf = basis.bfs_nao
    dmat = np.zeros((nbf, nbf))
    first, last, atoms = _atomic_guess_atoms(mol, basis, basis_string)
    for i, d in enumerate(atoms):
        if d is not None:
            dmat[first[i]:last[i], first[i]:last[i]] = d
    return dmat


def atomic_guess_blocks(mol, basis, block_ptr, basis_string=None):
    """
    :func:`atomic_guess` for a basis whose functions are grouped into consecutive blocks (the subsystems):
    the diagonal blocks of that density matrix, one array per block ``block_ptr[I]:block_ptr[I + 1]``, without
    the matrix of the whole basis. Every atom must lie within one block.
    """
    block_ptr = np.asarray(block_ptr, dtype=np.int64)
    nblk = block_ptr.shape[0] - 1
    out = [np.zeros((int(block_ptr[I + 1] - block_ptr[I]),) * 2) for I in range(nblk)]
    first, last, atoms = _atomic_guess_atoms(mol, basis, basis_string)
    blk = np.searchsorted(block_ptr, first, side='right') - 1
    for i, d in enumerate(atoms):
        if d is None:
            continue
        I = int(blk[i])
        a = int(first[i] - block_ptr[I])
        b = int(last[i] - block_ptr[I])
        if b > out[I].shape[0]:
            raise ValueError('atomic_guess_blocks: the functions of an atom must lie within one block.')
        out[I][a:b, a:b] = d
    return out


# ---------------------------------------------------------------------------------------
# Linear algebra of one subsystem
# ---------------------------------------------------------------------------------------
class OrbitalSpace:
    """
    The orbital space of one subsystem: overlap, orthogonalizer and the Cartesian <-> spherical
    transformations. Kohn-Sham matrices are assembled in the Cartesian (CAO) representation and
    diagonalized in the *working* representation, which is the spherical (SAO) one when ``sao``
    is set and the Cartesian one otherwise.
    """

    def __init__(self, basis, S, sao=False, lindep=1e-7):
        self.basis = basis
        self.sao = bool(sao)
        self.S_cao = S
        self.S = basis.cart2sph_operator_blockwise(S) if self.sao else S
        w, v = scipy.linalg.eigh(self.S)
        keep = w > lindep
        self.X = np.ascontiguousarray(v[:, keep] / np.sqrt(w[keep]))
        self.n = int(self.S.shape[0])
        self._s2c = None
        self._c2s = None

    def work(self, A_cao):
        """Operator matrix (overlap, Kohn-Sham) CAO -> working representation: ``C A C^T`` in SAO mode
        (``C = basis.cart2sph_basis()``, :meth:`pyfock.Basis.Basis.cart2sph_operator_blockwise`)."""
        return self.basis.cart2sph_operator_blockwise(A_cao) if self.sao else A_cao

    def density_to_cao(self, D_work):
        """Density matrix working -> CAO representation: ``C^T D C`` in SAO mode
        (:meth:`pyfock.Basis.Basis.sph2cart_dmat_blockwise`), which keeps ``tr(D A)`` with the operators of
        :meth:`work`; not the inverse of :meth:`work`."""
        return self.basis.sph2cart_dmat_blockwise(D_work) if self.sao else D_work

    def density_to_work(self, D_cao):
        """Density matrix CAO -> working representation: ``C^+^T D C^+`` in SAO mode (``C^+ =
        basis.sph2cart_basis()``, dense), the inverse of :meth:`density_to_cao` (``C C^+ = 1``)."""
        if not self.sao:
            return D_cao
        if self._s2c is None:
            self._s2c = self.basis.sph2cart_basis()
        return self._s2c.T @ D_cao @ self._s2c

    def diagonalize(self, F_work, nocc):
        """Orbital energies, coefficients (working representation) and the closed-shell density matrix."""
        Fo = self.X.T @ F_work @ self.X
        eps, c = scipy.linalg.eigh(Fo, driver='evd')
        C = self.X @ c
        Cocc = C[:, :nocc]
        return eps, C, 2.0 * (Cocc @ Cocc.T)

    def diis_error(self, F_work, D_work):
        FDS = F_work @ D_work @ self.S
        return self.X.T @ (FDS - FDS.T) @ self.X

    def density_factor(self, C_work, nocc):
        """``L`` (CAO, ``nocc`` columns) with ``L L^T`` the closed-shell density matrix of the
        orbitals ``C_work`` (working representation)."""
        L = np.sqrt(2.0) * C_work[:, :nocc]
        if not self.sao:
            return np.ascontiguousarray(L)
        if self._c2s is None:
            self._c2s = self.basis.cart2sph_basis()
        return np.ascontiguousarray(self._c2s.T @ L)


class DIIS:
    """Pulay's direct inversion in the iterative subspace for Kohn-Sham matrices (or any arrays)."""

    def __init__(self, space=6):
        self.space = int(space)
        self.F = []
        self.e = []

    def reset(self):
        self.F = []
        self.e = []

    def extrapolate(self, F, err):
        self.F.append(np.array(F, copy=True))
        self.e.append(np.array(err, copy=True).ravel())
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
                B[i, j] = B[j, i] = float(np.dot(self.e[i], self.e[j]))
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
# Coulomb term with density fitting
# ---------------------------------------------------------------------------------------
def schwarz_factors(basis):
    """``sqrt(|(ij|ij)|)`` for all pairs of functions of a basis (Schwarz screening)."""
    return np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis)))


def density_factor(dmat, tol=1e-10):
    """
    ``L`` with ``dmat ~= L L^T`` for a density matrix that does not come from orbitals (a starting
    density, a density given by the user): the eigenvectors with positive occupation.
    """
    occ, vec = scipy.linalg.eigh(0.5 * (dmat + dmat.T), check_finite=False)
    keep = occ > tol * max(1.0, float(occ.max()))
    return np.ascontiguousarray(vec[:, keep] * np.sqrt(occ[keep]))


class FittedExchange:
    """
    Exact exchange of one subsystem by density fitting (RI-K), for global hybrid functionals:

        K_ij = sum_kl D_kl (ik|jl) ~= sum_PQ (ik|P) [(P|Q)^-1]_PQ (Q|jl) D_kl,

    with the orbital pairs and the auxiliary functions of that subsystem only (the exchange of a
    subsystem involves no other density), exactly as a calculation of the subsystem alone would
    fit it. The three-center integrals are the shell-pair blocks of DF_algo=11, orthonormalized in
    the fit metric once (:mod:`pyfock.Integrals.df_algo11_exchange`); every SCF iteration is a half
    transformation with the occupied orbitals. All blocks are kept in memory:
    ``(number of significant function pairs) x (auxiliary functions) x 8`` bytes, twice that when
    the partner-ordered copy is stored.
    """

    def __init__(self, basis, auxbasis, sqrt_ints4c2e_diag, sao=False, threshold_schwarz=1e-9, strict_schwarz=True,
                 verbose=True):
        t0 = timer()
        metric = Integrals.mmd_2c2e_symm(auxbasis)
        if sao:
            # fit in the spherical auxiliary functions; the plan screens with the diagonal of the
            # metric projected back onto the Cartesian functions (from its diagonal shell blocks)
            diag = auxbasis.spherical_projection_diagonal(metric) + 1e-12
            metric = auxbasis.cart2sph_operator_blockwise(metric)
        else:
            diag = np.diag(metric)
        plan = df11.build_plan(basis, auxbasis, sqrt_ints4c2e_diag, np.sqrt(np.abs(diag)), threshold_schwarz,
                               strict_schwarz, sao=bool(sao), max_memory_gb=None)
        self.exchange = df11x.build_exchange(plan, basis, auxbasis, metric, sao=bool(sao), release_plan_values=True)
        self.naux = int(metric.shape[0])
        self.time_setup = timer() - t0
        self.time = 0.0
        if verbose:
            print('Exact exchange (RI-K): ' + str(self.naux) + ' auxiliary functions, '
                  + format(float(self.exchange.memory_gb), '.2f') + ' GB of orthonormalized three-center rows, '
                  + format(self.time_setup, '.2f') + ' s.', flush=True)

    def K(self, factor):
        """Exchange matrix (CAO) of the density ``factor @ factor.T`` (``factor``: CAO, one column per occupied orbital)."""
        t0 = timer()
        K = df11x.K_from_exchange(self.exchange, factor)
        self.time += timer() - t0
        return K


class DensityFit:
    """
    Density-fitted Coulomb term of a density that is the sum of subsystem densities.

    The total density is fitted in one auxiliary basis (that of the whole system) with the
    Coulomb metric, exactly as in :class:`pyfock.DFT`:

        gamma_P = sum_X sum_{ij in X} D^X_ij (ij|P),   c = (P|Q)^-1 gamma,   E_J = 1/2 gamma . c,
        J^X_ij = sum_P (ij|P) c_P,

    so the Coulomb energy is the variational (robust) density-fitting functional of the total
    density, including the interaction between the subsystems, and the Coulomb matrix of every
    subsystem is its derivative. Fitting every subsystem in its own auxiliary functions instead
    would leave an error that is linear in the fitting error of the neighbouring subsystem
    (a few mHa per pair of molecules), because Coulomb-metric fits do not conserve the charge.

    The three-center integrals of every subsystem's orbital pairs with all auxiliary functions
    are handled by DF_algo=12 (:mod:`pyfock.Integrals.df_algo12_helpers`): shell-blocked
    near-field blocks, multipole expansions for the far field.
    """

    blocked_cholesky_from = 32768
    """Number of auxiliary functions from which the metric is factored with
    :func:`pyfock.Integrals.cholesky_helpers.cho_factor_rows_blocked` instead of LAPACK's ``potrf`` (which
    fails in OpenBLAS with several threads from about 65000 functions on)."""

    def __init__(self, auxbasis, sao=False, threshold_schwarz=1e-9, strict_schwarz=True,
                 multipole_options=None, max_memory_ints3c2e=None, verbose=True):
        self.auxbasis = auxbasis
        self.sao = bool(sao)
        self.threshold_schwarz = float(threshold_schwarz)
        self.strict_schwarz = bool(strict_schwarz)
        self.multipole_options = dict(multipole_options or {})
        self.max_memory_ints3c2e = max_memory_ints3c2e
        self.timings = {'metric': 0.0, 'cholesky': 0.0, 'plans': 0.0, 'gamma': 0.0, 'solve': 0.0, 'J': 0.0}
        t0 = timer()
        V = Integrals.mmd_2c2e_symm(auxbasis)
        if self.sao:
            # spherical fit space, represented in the Cartesian auxiliary functions (as in DFT): the
            # metric projected onto the spherical functions of every shell in place (no dense
            # transformation matrices, no second matrix). The projected metric is singular (one null
            # direction per d shell, three per f, six per g); its null space is filled with the identity
            # (Basis.spherical_complement_add_inplace), which makes it positive definite with the smallest
            # eigenvalue of the spherical fit and leaves the fit unchanged. (A shift of the diagonal by
            # 1e-12, as before, leaves pivots of that size next to rounding errors that reach 1e-13 for 139
            # water molecules, and lowers the fitted energy by 1e-12 |c|^2 / 2, 3.7e-11 Ha per molecule.)
            auxbasis.spherical_projection_inplace(V)
            self.sqrt_diag = np.sqrt(np.abs(np.diag(V) + 1e-12))      # the Schwarz bounds, as before
            auxbasis.spherical_complement_add_inplace(V)
        else:
            self.sqrt_diag = np.sqrt(np.abs(np.diag(V)))
        self.naux = int(V.shape[0])
        self.timings['metric'] = timer() - t0
        t0 = timer()
        blocked = self.naux >= int(self.blocked_cholesky_from)
        self._rows = blocked or numba.get_num_threads() > 1
        if blocked:
            V = np.ascontiguousarray(V)
            info = cho_factor_rows_blocked(V)
            if info != 0:
                raise np.linalg.LinAlgError('The Coulomb metric is not positive definite (pivot ' + str(info)
                                            + ' of the blocked Cholesky factorization).')
            self._factor, self._lower = V, True
        elif self._rows:
            # Several threads: the upper factor of the column-major view of V, which leaves the
            # lower factor stored by rows in V's memory (no copy); OpenBLAS factors the upper
            # triangle faster than the lower one on many threads (0.78 s instead of 0.87 s for
            # 11815 functions on 32 cores). The solves run in parallel (solve below).
            V = np.ascontiguousarray(V)
            _, info = scipy.linalg.lapack.dpotrf(V.T, lower=0, overwrite_a=1, clean=0)
            if info != 0:
                raise np.linalg.LinAlgError('The Coulomb metric is not positive definite (LAPACK potrf info '
                                            + str(info) + ').')
            self._factor, self._lower = V, True
        else:
            factor, lower = scipy.linalg.cho_factor(V, overwrite_a=True, check_finite=False)
            # The substitutions below need the factor in column-major order. Depending on the SciPy
            # version it comes back column- or row-major; a row-major upper factor is a column-major
            # lower one, so its transpose is used as it is. (scipy.linalg.cho_solve would copy a
            # row-major factor in every call, 0.2-0.5 s for 8500 auxiliary functions.)
            if factor.flags.f_contiguous:
                self._factor, self._lower = factor, bool(lower)
            else:
                self._factor, self._lower = np.asfortranarray(factor.T), not lower
        self.timings['cholesky'] = timer() - t0
        if verbose:
            print('Density fitting: ' + str(self.naux) + ' auxiliary functions; two-center integrals '
                  + format(self.timings['metric'], '.2f') + ' s, Cholesky factorization '
                  + ('(blocked) ' if blocked else '') + format(self.timings['cholesky'], '.2f') + ' s.', flush=True)

    def schwarz(self, basis):
        """``sqrt(|(ij|ij)|)`` of a basis."""
        return schwarz_factors(basis)

    def make_plan(self, basis, sqrt_ints4c2e_diag=None, shell_groups=None, verbose=True, blocks=False):
        """Three-center plan of the orbital basis ``basis`` with the auxiliary basis of the whole system; with
        ``blocks`` (and ``shell_groups``) the Schwarz factors are given, and the matrices of :meth:`gamma` and
        :meth:`J` taken and returned, as the flat array of the blocks of the groups
        (:func:`pyfock.Integrals.df_algo12_helpers._flat_layout`)."""
        t0 = timer()
        if sqrt_ints4c2e_diag is None:
            if blocks:
                raise ValueError('blocks=True needs the Schwarz factors of the blocks.')
            sqrt_ints4c2e_diag = self.schwarz(basis)
        plan = df12.build_plan(basis, self.auxbasis, sqrt_ints4c2e_diag, self.sqrt_diag, self.threshold_schwarz,
                               self.strict_schwarz, sao=self.sao, max_memory_gb=self.max_memory_ints3c2e,
                               options=self.multipole_options, shell_groups=shell_groups, blocks=blocks)
        self.timings['plans'] += timer() - t0
        if verbose:
            print(plan.summary(), flush=True)
        return plan

    def gamma(self, plan, dmat):
        t0 = timer()
        g = df12.gamma_from_plan(plan, dmat)
        self.timings['gamma'] += timer() - t0
        return g

    def solve(self, gamma):
        """Fitting coefficients ``(P|Q)^-1 gamma``: two triangular substitutions with the
        Cholesky factor where it is stored. They read the whole factor and are limited by the
        memory bandwidth, so with several threads they run blocked and in parallel
        (:func:`pyfock.Integrals.cholesky_helpers.cho_solve_rows`)."""
        t0 = timer()
        low = self._lower
        if self._rows:
            c = cho_solve_rows(self._factor, gamma)
        else:
            y = dtrsv(self._factor, np.asarray(gamma, dtype=np.float64), lower=int(low), trans=0 if low else 1)
            c = dtrsv(self._factor, y, lower=int(low), trans=1 if low else 0, overwrite_x=1)
        self.timings['solve'] += timer() - t0
        return c

    def J(self, plan, coeff, out=None):
        """Coulomb matrix of the fitted density; ``out`` as in :func:`pyfock.Integrals.df_algo12_helpers.J_from_plan`
        (an array kept from the previous call with the same plan is rewritten in place)."""
        t0 = timer()
        J = df12.J_from_plan(plan, coeff, out=out)
        self.timings['J'] += timer() - t0
        return J

    def energy(self, gamma, coeff):
        """Fitted Coulomb energy ``gamma . c / 2`` for the coefficients ``coeff = solve(gamma)``."""
        return 0.5 * float(np.dot(gamma, coeff))


class DensityFitSparse:
    """
    :class:`DensityFit` without the dense Coulomb metric: the same fit of the total density in the auxiliary
    basis of the whole system (the same energy functional and Coulomb matrices), with the metric applied as
    an operator and the fitting equations solved iteratively.

    * The metric is a sparse near field plus exact multipoles
      (:class:`pyfock.Integrals.coulomb_metric_sparse.SparseCoulombMetric`): memory proportional to the
      number of auxiliary functions (about 1000 stored elements, 13 kB, per function for liquid water with
      def2-universal-jfit: 2.7 GB for 3000 molecules) instead of ``8 naux^2`` bytes (520 GB), no Cholesky
      factorization (``naux^3 / 3`` operations).
    * ``c = V^-1 gamma`` by generalized conjugate residuals with a restricted-Schwarz preconditioner on the
      domains of the subsystems and a coarse space of the subsystem charges, the search directions kept from
      cycle to cycle (:mod:`pyfock.Integrals.coulomb_metric_solver`): about 30 iterations for the first
      cycle and 200 for a whole SCF, whatever the size of the system.
    * With ``sao`` the fit is done in the spherical auxiliary functions themselves (``C V C^T``, positive
      definite) and not in their Cartesian representation ``P V P`` (singular: :class:`DensityFit` fills
      its null space with the identity; it used to shift the diagonal by 1e-12, which left pivots of that
      size next to rounding errors of 1e-13 for 139 water molecules).
    * The Coulomb energy is the robust functional ``c . gamma - c . V . c / 2``, which is exact to second
      order in the residual of the equations (:meth:`energy`).

    ``atom_groups`` gives the subsystem of every atom of the molecule (the blocks of the preconditioner;
    None: one block, which makes the preconditioner the inverse of the metric of the whole system, i.e. a
    direct solution with the memory of the dense metric). Up to ``direct_below`` auxiliary functions one
    block is used in any case: for a small system that inverse costs less than the iterations it saves.
    ``coarse`` adds the coarse space of the charges of the blocks to the solver
    (:class:`pyfock.Integrals.coulomb_metric_solver.ChargeDeflation`), which keeps the number of iterations
    from growing with the size of the system; it is left out when its stored far fields would need more than
    ``coarse_memory`` GB (blocks x atoms x moments; default 16).

    Three-center plans are built with :meth:`make_plan`; with ``blocks=True`` (and ``shell_groups``) the
    density and Coulomb matrices are the flat arrays of the subsystem blocks
    (:func:`pyfock.Integrals.df_algo12_helpers._flat_layout`).

    Meant for compact fitting sets (def2-universal-jfit and -jkfit, cc-pVXZ-RIFIT). With diffuse auxiliary
    functions (aug-cc-pVXZ-RIFIT) the metric is long-ranged: the stored near field covers half of the matrix
    of 20 water molecules, the solver needs hundreds of iterations or stops with
    :class:`pyfock.Integrals.coulomb_metric_solver.FitNotConverged` after ``max_iterations`` (600) in one
    solve; :class:`DensityFit` is the method there.
    """

    def __init__(self, auxbasis, atom_groups=None, sao=False, threshold_schwarz=1e-9, strict_schwarz=True,
                 multipole_options=None, max_memory_ints3c2e=None, verbose=True, precision=None,
                 overlap_radius=None, overlap_lmax=None, tol=None, max_directions=600, direct_below=None,
                 coarse=True, coarse_memory=None, max_iterations=None):
        self.auxbasis = auxbasis
        self.sao = bool(sao)
        self.threshold_schwarz = float(threshold_schwarz)
        self.strict_schwarz = bool(strict_schwarz)
        self.multipole_options = dict(multipole_options or {})
        self.max_memory_ints3c2e = max_memory_ints3c2e
        self.timings = {'metric': 0.0, 'cholesky': 0.0, 'plans': 0.0, 'gamma': 0.0, 'solve': 0.0, 'J': 0.0}
        t0 = timer()
        self.metric = cms.SparseCoulombMetric(auxbasis, sao=self.sao,
                                              precision=cms.DEFAULT_PRECISION if precision is None else precision)
        self.naux = int(self.metric.naux)
        # the Schwarz bounds of the three-center plan, as DensityFit has them (its diagonal shift included)
        self.sqrt_diag = np.sqrt(np.abs(self.metric.diag_cart + (1e-12 if self.sao else 0.0)))
        self.timings['metric'] = timer() - t0
        t0 = timer()
        metric = self.metric
        direct_below = cmsolve.DEFAULT_DIRECT_BELOW if direct_below is None else int(direct_below)
        if atom_groups is None or metric.n <= direct_below:
            blocks = np.zeros(metric.natoms, dtype=np.int64)
        else:
            # atom of the molecule of every atom of the auxiliary basis
            atom_groups = np.asarray(atom_groups, dtype=np.int64)
            first_shell = metric.atom_shells[metric.atom_shell_ptr[:-1]]
            mol_atom = np.asarray(auxbasis.bfs_atoms, dtype=np.int64)[metric.off[first_shell]]
            blocks = atom_groups[mol_atom]
        self.precond = cmsolve.RestrictedSchwarz(
            metric, blocks,
            overlap_radius=cmsolve.DEFAULT_OVERLAP_RADIUS if overlap_radius is None else overlap_radius,
            overlap_lmax=cmsolve.DEFAULT_OVERLAP_LMAX if overlap_lmax is None else overlap_lmax)
        self.coarse = None
        self.block_condition = None      # largest condition number of the metric of a block (with coarse)
        coarse_description = ''
        if coarse and self.precond.nblocks > 1:
            space = cmsolve.ChargeDeflation(
                metric, self.precond,
                max_memory_gb=cmsolve.DEFAULT_COARSE_MEMORY if coarse_memory is None else coarse_memory)
            coarse_description = ', ' + space.describe()
            self.block_condition = space.block_condition
            if space.ok:
                self.coarse = space
            if self.block_condition is not None and self.block_condition > cmsolve.ILL_CONDITIONED:
                coarse_description += (
                    '. WARNING: the metric of a block has the condition number '
                    + format(self.block_condition, '.1e') + ', beyond what the iterative fit handles reliably ('
                    + format(cmsolve.ILL_CONDITIONED, '.0e') + '); use spherical auxiliary functions (sao) or the '
                    'dense fit')
        self.solver = cmsolve.MetricSolver(
            metric.matvec, self.precond.apply, metric.n, tol=cmsolve.DEFAULT_TOLERANCE if tol is None else tol,
            max_directions=max_directions, coarse=self.coarse,
            max_iterations=cmsolve.DEFAULT_MAX_ITERATIONS if max_iterations is None else int(max_iterations))
        self.timings['cholesky'] = timer() - t0          # the setup of the preconditioner
        self._correction = 0.0
        if verbose:
            print('Density fitting (iterative): ' + metric.describe() + ', ' + format(self.timings['metric'], '.2f')
                  + ' s; ' + self.precond.describe() + coarse_description + ', '
                  + format(self.timings['cholesky'], '.2f') + ' s.', flush=True)

    def schwarz(self, basis):
        """``sqrt(|(ij|ij)|)`` of a basis."""
        return schwarz_factors(basis)

    def make_plan(self, basis, sqrt_ints4c2e_diag=None, shell_groups=None, verbose=True, blocks=False):
        """Three-center plan of the orbital basis ``basis`` with the auxiliary basis of the whole system (see
        :func:`pyfock.Integrals.df_algo12_helpers.build_plan`); with ``blocks`` the Schwarz factors are given,
        and the matrices of :meth:`gamma` and :meth:`J` taken and returned, as the blocks of ``shell_groups``."""
        t0 = timer()
        if sqrt_ints4c2e_diag is None:
            if blocks:
                raise ValueError('blocks=True needs the Schwarz factors of the blocks.')
            sqrt_ints4c2e_diag = self.schwarz(basis)
        plan = df12.build_plan(basis, self.auxbasis, sqrt_ints4c2e_diag, self.sqrt_diag, self.threshold_schwarz,
                               self.strict_schwarz, sao=self.sao, max_memory_gb=self.max_memory_ints3c2e,
                               options=self.multipole_options, shell_groups=shell_groups, blocks=blocks)
        self.timings['plans'] += timer() - t0
        if verbose:
            print(plan.summary(), flush=True)
        return plan

    def gamma(self, plan, dmat):
        t0 = timer()
        g = df12.gamma_from_plan(plan, dmat)
        self.timings['gamma'] += timer() - t0
        return g

    def solve(self, gamma):
        """Fitting coefficients (over the Cartesian auxiliary functions, as the three-center passes use them)
        with ``|gamma - V c|`` below the tolerance of the solver."""
        t0 = timer()
        g = self.metric.to_work(gamma)
        x, r = self.solver.solve(g)
        # c . gamma - c.V.c / 2 = c . gamma / 2 + c . r / 2 with the residual r = gamma - V c
        self._correction = 0.5 * float(np.dot(x, r))
        c = self.metric.to_cart(x)
        self.timings['solve'] += timer() - t0
        return c

    def energy(self, gamma, coeff):
        """Fitted Coulomb energy of the coefficients of the last :meth:`solve`: the robust functional
        ``c . gamma - c . V . c / 2`` (``gamma . c / 2`` plus half the overlap of ``c`` with the residual)."""
        return 0.5 * float(np.dot(gamma, coeff)) + self._correction

    def J(self, plan, coeff, out=None):
        t0 = timer()
        J = df12.J_from_plan(plan, coeff, out=out)
        self.timings['J'] += timer() - t0
        return J

    def solver_summary(self):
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


# ---------------------------------------------------------------------------------------
# Coulomb term from four-center integrals
# ---------------------------------------------------------------------------------------
class FourCenterCoulomb:
    """
    Coulomb matrices without density fitting, from shell-quartet integrals evaluated on the fly
    (:mod:`pyfock.Integrals.jk_4c2e`), for a density that is block-diagonal in the subsystems.

    ``basis`` is the basis of the whole system with the shells of every subsystem consecutive
    (or, for the supermolecular expansion, simply the common basis with ``shell_groups=None``).
    Only shell pairs within a subsystem are kept, so the cost is that of the subsystem-subsystem
    interactions, not of the whole basis.
    """

    def __init__(self, basis, shell_groups=None, threshold=1e-11, rys=True, verbose=True):
        t0 = timer()
        self.plan = jk_4c2e.build_plan(basis, threshold=threshold, scheme='md' if rys else 'os')
        if shell_groups is not None:
            jk_4c2e.restrict_pairs(self.plan, np.asarray(shell_groups, dtype=np.int64))
        self.nao = int(basis.bfs_nao)
        self.time = timer() - t0
        if verbose:
            print('Four-center integrals: ' + str(self.plan.npairs) + ' of ' + str(self.plan.npairs_total)
                  + ' shell pairs kept' + ('' if shell_groups is None else ' (pairs within a subsystem)')
                  + ', screening threshold ' + format(threshold, '.1e') + '.', flush=True)

    def J(self, dmat, quartets='all'):
        """Coulomb matrix of ``dmat``; ``quartets`` 'all', 'same' (both pairs in one subsystem)
        or 'cross' (pairs in different subsystems)."""
        return jk_4c2e.direct_jk(self.plan, dmat, with_k=False, quartets=quartets)

    def JK(self, dmat, quartets='all'):
        """Coulomb and exchange matrices of ``dmat``, ``K_ij = sum_kl D_kl (ik|jl)``. With shell
        pairs restricted to pairs within a subsystem, ``K`` is the exchange within the subsystems."""
        return jk_4c2e.direct_jk(self.plan, dmat, with_k=True, quartets=quartets)


# ---------------------------------------------------------------------------------------
# Kohn-Sham energy functional of the whole system on a sum of subsystem densities
# ---------------------------------------------------------------------------------------
def harris_energy(mol, basis, dmat, coords, weights, xc, auxbasis=None, df=None, dfplan=None, isDF=True, sao=False,
                  ncores=1, threshold_schwarz=1e-9, strict_schwarz=True, multipole_options=None,
                  max_memory_ints3c2e=None, threshold_4c2e=1e-11, rys=True,
                  auxbasis_exchange='def2-universal-jkfit', factor=None, verbose=False):
    """
    Harris energy of a density that is a sum of subsystem densities: the Kohn-Sham energy
    functional of the whole system evaluated once, without self-consistency.

    With ``D`` the density matrix of the sum density in the basis of the whole system (block-diagonal
    in the monomolecular expansion) and ``F[D] = T + V_nuc + J[D] + V_xc[D]`` the Kohn-Sham matrix
    built from it,

        E_Harris = E_KS[D] + sum_i^occ 2 eps_i - tr(D F[D]),

    where ``eps_i`` are the lowest eigenvalues of ``F[D]`` in the basis of the whole system and
    ``E_KS[D]`` is the Kohn-Sham energy expression at ``D`` (kinetic energy ``tr(D T)``). For a
    functional without exact exchange this is the familiar form: the sum of the occupied
    eigenvalues minus the Coulomb energy and ``tr(D V_xc)`` plus ``E_xc`` and the nuclear
    repulsion. The kinetic energy is that of orthonormal orbitals of the whole system, so no
    kinetic-energy functional enters, and the error of the result is of second order in the
    difference between the given density and the self-consistent Kohn-Sham density. The cost is one
    Kohn-Sham matrix of the whole system (all pairs of basis functions, not only those within a
    subsystem) and its lowest eigenvalues.

    Parameters
    ----------
    mol, basis : Mol, Basis
        The whole system and its orbital basis.
    dmat : (nao, nao) ndarray
        Density matrix of the sum density in ``basis`` (Cartesian functions).
    coords, weights : ndarray
        Integration grid of the whole system.
    xc : str, int or list
        Exchange-correlation functional of the whole system: LDA, GGA, meta-GGA or a global hybrid
        (natively implemented ones). For a hybrid the exact exchange of ``dmat`` in the basis of the
        whole system is needed once, with the memory of a Kohn-Sham calculation of the whole system.
    auxbasis : Basis, optional
        Auxiliary basis of the whole system (density fitting); default def2-universal-jfit.
    df : DensityFit, optional
        An existing fit object for ``auxbasis`` (its two-center integrals are reused).
    dfplan : optional
        An existing three-center plan of ``df`` for all pairs of functions of ``basis``.
    isDF : bool
        Density fitting (True) or four-center integrals (False) for the Coulomb term.
    factor : ndarray, optional
        ``L`` with ``dmat = L L^T`` (Cartesian functions), for the exact exchange of a hybrid with
        density fitting; computed from ``dmat`` when not given.
    The remaining arguments are those of :class:`pyfock.sDFT`.

    Returns
    -------
    dict
        ``harris`` (the energy, Hartree), ``functional`` (``E_KS[D]``), ``band`` (sum of the
        occupied eigenvalues times two), ``gap`` (lowest unoccupied minus highest occupied
        eigenvalue of ``F[D]``; None when there is no unoccupied one) and ``timings`` (seconds).
    """
    from .Integrals import eval_xc_emb as emb
    from .Integrals.eval_xc_3 import build_xc_plan
    tm = {}
    ncores = max(1, int(ncores))
    nelec = int(mol.nelectrons)
    if nelec % 2 != 0:
        raise ValueError('The Harris energy is implemented for an even number of electrons (closed shells).')
    nocc = nelec // 2
    D = np.ascontiguousarray(dmat, dtype=np.float64)
    nao = int(basis.bfs_nao)
    if D.shape != (nao, nao):
        raise ValueError('dmat must be the density matrix in the basis of the whole system.')
    funcs = emb.EmbeddingFunctionals(xc, None, None, hybrid=True)
    exx = funcs.exx

    # ---- one-electron part
    t0 = timer()
    S = Integrals.overlap_mat_symm(basis)
    # the strict Schwarz screening leaves pairs of functions out of the Coulomb matrix; the attraction by the
    # nuclei has to leave out the same ones, or the far field of a large neutral system does not cancel
    sqrt_diag = schwarz_factors(basis) if isDF else None
    H = Integrals.kin_mat_symm(basis) + Integrals.nuc_mat_symm(basis, mol, None,
                                                               sqrt_diag if strict_schwarz else None)
    if getattr(basis, 'has_ecp', False):
        H = H + Integrals.ecp_mat_symm(basis)
    Enn = nuclear_repulsion(mol)
    tm['one_electron'] = timer() - t0

    # ---- Coulomb (and, without density fitting, the exact exchange from the same integrals)
    t0 = timer()
    K = None
    if isDF:
        own_timings = None
        if df is None:
            if auxbasis is None:
                auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
            df = DensityFit(auxbasis, sao=sao, threshold_schwarz=threshold_schwarz, strict_schwarz=strict_schwarz,
                            multipole_options=multipole_options, max_memory_ints3c2e=max_memory_ints3c2e,
                            verbose=False)
        else:
            own_timings = dict(df.timings)          # the caller's profile of its own passes stays as it is
        if dfplan is None:
            dfplan = df.make_plan(basis, sqrt_diag, verbose=False)
        gamma = df.gamma(dfplan, D)
        coeff = df.solve(gamma)
        J = df.J(dfplan, coeff)
        EJ = df.energy(gamma, coeff)
        if own_timings is not None:
            df.timings.update(own_timings)
    else:
        fc = FourCenterCoulomb(basis, None, threshold=threshold_4c2e, rys=rys, verbose=False)
        if exx != 0.0:
            J, K = fc.JK(D)
        else:
            J = fc.J(D)
        EJ = 0.5 * float(np.sum(D * J))
    tm['coulomb'] = timer() - t0

    # ---- exchange-correlation of the sum density (the functional of an isolated system)
    t0 = timer()
    xcplan = build_xc_plan(basis, np.ascontiguousarray(coords, dtype=np.float64),
                           np.ascontiguousarray(weights, dtype=np.float64), ncores=ncores)
    en, Vxc = emb.eval_embedded(xcplan, D, funcs, emb.zero_background(funcs, xcplan.ngrids), ncores=ncores)
    Exc = float(en['Exc'])
    tm['xc'] = timer() - t0

    # ---- exact exchange of a hybrid functional
    Ex = 0.0
    if exx != 0.0:
        t0 = timer()
        if isDF:
            species = {str(sp) for sp in mol.basisSpecies}
            aux_k = submolecule(mol, range(int(mol.natoms)), 0, basis_text(species, str(auxbasis_exchange))).basis
            xk = FittedExchange(basis, aux_k, sqrt_diag, sao=sao, threshold_schwarz=threshold_schwarz,
                                strict_schwarz=strict_schwarz, verbose=False)
            K = xk.K(np.ascontiguousarray(factor) if factor is not None else density_factor(D))
        Ex = -0.25 * exx * float(np.sum(D * K))
        Vxc = Vxc - 0.5 * exx * K
        tm['exchange'] = timer() - t0

    # ---- occupied eigenvalues of the Kohn-Sham matrix of the given density
    t0 = timer()
    F = H + J + Vxc
    E_func = float(np.sum(D * H)) + EJ + Exc + Ex + Enn
    space = OrbitalSpace(basis, S, sao=sao)
    Fo = space.X.T @ space.work(F) @ space.X
    nmo = int(Fo.shape[0])
    if nmo < nocc:
        raise ValueError('The basis has fewer functions than occupied orbitals.')
    eps = scipy.linalg.eigh(Fo, eigvals_only=True, subset_by_index=[0, min(nocc, nmo - 1)], check_finite=False)
    band = 2.0 * float(np.sum(eps[:nocc]))
    gap = float(eps[nocc] - eps[nocc - 1]) if eps.shape[0] > nocc else None
    tm['eigenvalues'] = timer() - t0
    E_harris = E_func + band - float(np.sum(D * F))
    if verbose:
        print('Harris energy: Kohn-Sham matrix of the whole system (' + str(nao) + ' basis functions) in '
              + format(sum(tm.values()), '.2f') + ' s (one-electron ' + format(tm['one_electron'], '.2f')
              + ', Coulomb ' + format(tm['coulomb'], '.2f') + ', exchange-correlation ' + format(tm['xc'], '.2f')
              + (', exact exchange ' + format(tm['exchange'], '.2f') if 'exchange' in tm else '')
              + ', eigenvalues ' + format(tm['eigenvalues'], '.2f') + ').', flush=True)
    return {'harris': E_harris, 'functional': E_func, 'band': band, 'gap': gap, 'timings': tm}


# ---------------------------------------------------------------------------------------
# AO conventions of other programs
# ---------------------------------------------------------------------------------------
# Real solid harmonics of TURBOMOLE in terms of the real solid harmonics of PyFock's spherical
# basis (ordered m = -l..l): for every TURBOMOLE function of a shell, in TURBOMOLE's order, the
# position of the PyFock function and the relative sign.
#   d: d0, d1a (xz), d1b (yz), d2a (xy), d2b (xx-yy)
#   f: f0, f1a, f1b, f2a (xyz), f2b, f3a, f3b        f3b = (yyy - 3xxy)/sqrt(24): opposite sign
#   g: g0, g1a, g1b, g2a, g2b, g3a, g3b, g4a, g4b    g2b and g3b: opposite sign
# i.e. TURBOMOLE orders m = 0, +1, -1, -2, +2, +3, -3, -4, +4. tests/test_embedding_ao_conventions.py
# checks the table against TURBOMOLE's definitions of the functions as Cartesian polynomials.
_TM_ORDER = {
    0: ((0, 1.0),),
    1: ((0, 1.0), (1, 1.0), (2, 1.0)),
    2: ((2, 1.0), (3, 1.0), (1, 1.0), (0, 1.0), (4, 1.0)),
    3: ((3, 1.0), (4, 1.0), (2, 1.0), (1, 1.0), (5, 1.0), (6, 1.0), (0, -1.0)),
    4: ((4, 1.0), (5, 1.0), (3, 1.0), (2, 1.0), (6, -1.0), (7, 1.0), (1, -1.0), (0, 1.0), (8, 1.0)),
}


def _pyscf_cart_norms(l):
    """Norms of the Cartesian functions of angular momentum ``l`` in the convention of
    PySCF (libcint): unit-normalized for s and p; for l >= 2 the radial part is normalized, so
    that ``<x^a y^b z^c | x^a y^b z^c> = (2a-1)!!(2b-1)!!(2c-1)!! 4 pi / (2l+1)!!``... relative to
    the unit-normalized functions of PyFock."""
    from .Basis import safe_factorial2
    out = []
    lmn = [Data.shell_lmn[label] for label in list(Data.shell_lmn)[Data.shell_lmn_offset[l]:Data.shell_lmn_offset[l] + Data.shell_degen[l]]]
    for a, b, c in lmn:
        if l <= 1:
            out.append(1.0)
        else:
            num = safe_factorial2(2 * a - 1) * safe_factorial2(2 * b - 1) * safe_factorial2(2 * c - 1)
            out.append(np.sqrt(4.0 * np.pi * num / safe_factorial2(2 * l + 1)))
    return np.asarray(out, dtype=np.float64)


def ao_transformation(basis, convention='pyscf', spherical=True):
    """
    Matrix ``U`` that takes PyFock's Cartesian basis functions to the basis functions of another
    program: ``chi'_p = sum_i U_pi chi_i``, so an operator matrix transforms as ``A' = U A U^T``
    (and a density matrix as ``D' = (U^+)^T D U^+`` with the pseudo-inverse of ``U``).

    Parameters
    ----------
    basis : Basis
    convention : {'pyfock', 'pyscf', 'turbomole'}
        ``'pyfock'``/``'pyscf'``: real solid harmonics ordered ``m = -l..l`` (p functions as
        x, y, z); PyFock's spherical basis follows this order up to g functions, so the two
        coincide. With ``spherical=False``: PyFock's unit-normalized Cartesian functions, or
        PySCF's (``mol.cart = True``: same order, but d and higher functions carry the common
        radial normalization instead of unit norm).
        ``'turbomole'``: the spherical functions in TURBOMOLE's order and phases (TURBOMOLE
        always uses spherical functions).
    spherical : bool
        Spherical (default) or Cartesian functions.

    The atoms and, within an atom, the shells keep the order of ``basis`` (that of the basis-set
    definition, sorted by angular momentum for the usual basis sets), which is the order both
    programs use when given the same basis-set definition.
    """
    convention = str(convention).lower()
    if convention not in ('pyfock', 'pyscf', 'turbomole'):
        raise ValueError("Unknown convention '" + convention + "'. Available: 'pyfock', 'pyscf', 'turbomole'.")
    if convention == 'turbomole' and not spherical:
        raise ValueError('TURBOMOLE uses spherical basis functions: spherical=False is not available for it.')
    blocks = []
    for k in range(basis.nshells):
        l = int(basis.shells[k]) - 1
        ncart = (l + 1) * (l + 2) // 2
        if not spherical:
            if convention == 'pyscf':
                blocks.append(np.diag(_pyscf_cart_norms(l)))
            else:
                blocks.append(np.eye(ncart))
            continue
        T = np.asarray(Basis.cart2sph(l), dtype=np.float64)
        if convention == 'turbomole':
            if l not in _TM_ORDER:
                raise NotImplementedError('TURBOMOLE ordering is tabulated up to g functions.')
            T = np.array([sign * T[pos] for pos, sign in _TM_ORDER[l]])
        elif convention == 'pyscf' and l > 4:
            raise NotImplementedError('The PySCF ordering of the spherical functions is tabulated up to g functions.')
        blocks.append(T)
    return scipy.linalg.block_diag(*blocks)


def convert_ao_matrix(A_cao, basis, convention='pyscf', spherical=True):
    """Operator matrix in PyFock's Cartesian basis -> the basis of another program (see :func:`ao_transformation`)."""
    U = ao_transformation(basis, convention, spherical)
    return U @ np.asarray(A_cao, dtype=np.float64) @ U.T


def write_turbomole_matrix(filename, matrix, label='embedding potential', fmt='%20.14E', packed=False):
    """
    Write a symmetric matrix as plain text (atomic units): a comment line, the dimension, then the
    matrix row by row; with ``packed`` only the lower triangle, row by row ((1,1), (2,1), (2,2), ...),
    one number per line.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    n = matrix.shape[0]
    with open(filename, 'w') as fh:
        fh.write('# ' + label + ', ' + str(n) + ' x ' + str(n) + ', atomic units, '
                 + ('lower triangle row by row' if packed else 'row by row') + '\n')
        fh.write(str(n) + '\n')
        if packed:
            np.savetxt(fh, matrix[np.tril_indices(n)], fmt=fmt)
        else:
            np.savetxt(fh, matrix, fmt=fmt)
