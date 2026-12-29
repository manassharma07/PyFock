# sDFT.py
# Author: Manas Sharma (manassharma07@live.com)
# This is a part of CrysX (https://bragitoff.com/crysx)
"""
Subsystem DFT (sDFT): Kohn-Sham DFT of a system as a sum of subsystem densities.

The density is ``rho = sum_I rho_I`` with every subsystem density built from its own
orbitals, and the energy is

    E[{rho_I}] = sum_I T_s[rho_I] + V_ne[rho] + E_nn + J[rho] + sum_I E_xc[rho_I]
                 + E_xc^nadd[{rho_I}] + T_s^nadd[{rho_I}],

``F^nadd = F[sum_I rho_I] - sum_I F[rho_I]``, with an LDA/GGA exchange-correlation functional and
an approximate kinetic-energy functional (:mod:`pyfock.XC.kinetic`) for the non-additive terms.
There is no active subsystem and no environment: the Kohn-Sham matrix of every subsystem contains
the embedding potential of all the others,

    F^I = h^I(all nuclei) + J^I[rho] + v_xc[rho_I] + (v_xcn[rho] - v_xcn[rho_I]) + (v_T[rho] - v_T[rho_I]),

and all subsystems are relaxed together until the energy is stationary. One cycle is one
freeze-and-thaw step in which every subsystem is thawed at the same time: all Kohn-Sham matrices
are built from the current densities in one parallel pass, every subsystem's matrix is
diagonalized, and DIIS over the whole set of matrices accelerates the convergence. With one
subsystem the method is Kohn-Sham DFT.

Cost (monomolecular expansion, the default, in which every subsystem has the basis functions of
its own atoms): the density matrix is block-diagonal, so

* the three-center integrals are needed only for orbital pairs within a subsystem (DF_algo=12
  with the pair list restricted accordingly: near-field blocks plus multipole far field),
* the grid kernel builds every subsystem's density from its own block and contracts its
  potential with its own functions (:func:`pyfock.Integrals.eval_xc_emb.eval_subsystems`),
* the diagonalizations are those of the subsystem blocks.

The Coulomb energy is the same density-fitting functional of the total density as in
:class:`pyfock.DFT` (auxiliary basis of the whole system), so a comparison with a Kohn-Sham
calculation of the whole system isolates the error of the kinetic-energy functional and of the
basis-set restriction. The *supermolecular* expansion (every subsystem in the basis of the whole
system) is available for testing; it costs more than Kohn-Sham DFT of the whole system.

With ``harris_step`` set, the Kohn-Sham energy functional of the whole system is evaluated once on
the converged sum density, without self-consistency (the Harris functional): one Kohn-Sham matrix
in the basis of the whole system and the sum of its occupied eigenvalues, both obtained from the
data of the converged subsystems in the monomolecular expansion (:mod:`pyfock.Harris_Helper`) and
from scratch otherwise (:func:`pyfock.Embedding_Helper.harris_energy`). This energy (``Harris_energy``) does not contain the
approximate kinetic-energy functional any more and is much closer to a Kohn-Sham calculation of
the whole system than the subsystem energy is; the subsystem densities are not changed.

Only closed-shell subsystems are supported. With ``use_gpu=True`` the grid terms, the density-fitted Coulomb
term, the linear algebra of the blocks, DIIS and the Harris step run on the GPU (CuPy and Numba CUDA,
:mod:`pyfock.Integrals.eval_xc_emb_cupy`, :mod:`pyfock.Embedding_Helper_cupy`, :mod:`pyfock.Harris_Helper_cupy`),
the matrices staying on the device across the cycles. See docs/developers/fde_sdft.md (section 8 for the GPU).
"""
import contextlib
import copy
import os
from timeit import default_timer as timer

import numpy as np
import numba
from threadpoolctl import threadpool_limits

from . import Integrals
from .Basis import Basis
from .Grids import Grids
from .Integrals import eval_xc_emb as emb
from .Integrals.eval_xc_3 import build_xc_plan
from .Integrals.eval_xc_3_helpers import pruning_mask
from .Integrals.block_one_electron import block_one_electron
from . import Embedding_Helper as EH
from .Integrals.coulomb_metric_solver import FitNotConverged, ILL_CONDITIONED

__all__ = ['sDFT']


def _require_gpu():
    """Raise a clear error when ``use_gpu=True`` is asked for without CuPy or a CUDA device."""
    try:
        import cupy as cp
        from numba import cuda
        available = cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        available = False
    if not available:
        raise RuntimeError('use_gpu=True needs CuPy, Numba CUDA and a CUDA device; none is available here.')


@contextlib.contextmanager
def _default_stream(use_gpu):
    """
    With ``use_gpu`` the enclosed calculation runs on the default CUDA stream; the stream that was current before is
    made current again afterwards. ``cupy.asnumpy`` of an array that is not in C order makes the default stream the
    current one (CuPy 13.6), so a calculation started on another stream, which a preceding Kohn-Sham calculation or
    integral routine can leave behind, would continue on two streams that do not wait for each other.
    """
    if not use_gpu:
        yield
        return
    import cupy as cp
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    cp.cuda.Stream.null.use()
    try:
        yield
    finally:
        cp.cuda.Stream.null.synchronize()
        stream.use()


def _gpu_name():
    try:
        import cupy as cp
        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props['name'].decode() if isinstance(props['name'], bytes) else str(props['name'])
        return name + ' (' + format(props['totalGlobalMem'] / 1e9, '.0f') + ' GB)'
    except Exception as error:                      # pragma: no cover
        return 'unknown (' + str(error) + ')'


def _gpu_double_precision_is_fast():
    """Whether the current GPU runs double precision at least at a quarter of its single-precision rate
    (data-centre cards such as the A100: 1/2; GeForce cards: 1/64)."""
    try:
        import cupy as cp
        return int(cp.cuda.Device().attributes.get('SingleToDoublePrecisionPerfRatio', 64)) <= 4
    except Exception:                               # pragma: no cover
        return False


def _basis_with_cutoff(basis, ao_cutoff):
    """A copy of ``basis`` whose radial cutoffs correspond to the function value ``ao_cutoff``
    instead of the 1e-9 of :class:`pyfock.Basis` (the same formula, per primitive)."""
    if ao_cutoff is None:
        return basis
    out = copy.copy(basis)
    log_cut = np.log(float(ao_cutoff))
    radii = []
    for expnts in basis.bfs_expnts:
        r = 0.0
        for a in expnts:
            r = max(r, np.sqrt(max((np.log(a) / 2.0 - log_cut) / a, 0.0)))
        radii.append(r)
    out.bfs_radius_cutoff = radii
    return out


class sDFT:
    """
    Subsystem DFT: every subsystem is embedded in the density of all the others and all are
    relaxed together.

    Parameters
    ----------
    mol : Mol
        The whole system.
    basis : Basis
        Orbital basis of the whole system.
    subsystems : list of sequences of int, optional
        Atom indices (starting at 0) of every subsystem. Default: the covalently bound fragments
        of ``mol`` (:func:`pyfock.Embedding_Helper.detect_subsystems`), e.g. the molecules of a
        water cluster.
    auxbasis : Basis, optional
        Auxiliary basis of the whole system for density fitting (default: def2-universal-jfit).
    xc : str, int or list, optional
        Exchange-correlation functional of the subsystems (default ``'PBE'``): LDA, GGA,
        meta-GGA or global hybrid (``'B3LYP'``, ``'B3LYP5'``, ``'PBE0'``), natively implemented.
        The exact exchange of a hybrid is that of every subsystem's own orbitals.
    kedf : str, int, list or None, optional
        Kinetic-energy functional of the non-additive kinetic term (default ``'LC94'``).
    xc_nadd : str, int or list, optional
        Functional of the non-additive exchange-correlation term, an LDA or GGA (default: ``xc``;
        PBE for a meta-GGA; the GGA a hybrid is built on, BLYP for B3LYP and PBE for PBE0).
    conv_crit : float, optional
        Convergence criterion: change of the total energy between two cycles, in Hartree.
    gridsLevel : int, optional
        Level of the integration grid.
    ncores : int, optional
        Number of threads.
    charges : sequence of int, optional
        Charge of every subsystem (default: all neutral). Positive charges remove electrons.
    basis_expansion : {'monomolecular', 'supermolecular'}, optional
        Basis functions of each subsystem: those of its own atoms (default) or those of all atoms.
    use_gpu : bool, optional
        Run on the GPU (see the attribute ``use_gpu`` and docs/developers/fde_sdft.md, section 8).

    Examples
    --------
    >>> mol = Mol(coordfile='water_cluster_100.xyz')
    >>> basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    >>> sdft = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=8)     # one subsystem per molecule
    >>> energy, dmats = sdft.scf()
    """

    def __init__(self, mol, basis, subsystems=None, auxbasis=None, xc=None, kedf='LC94', xc_nadd=None,
                 conv_crit=1e-7, gridsLevel=3, ncores=1, charges=None, basis_expansion='monomolecular',
                 use_gpu=False):
        self.mol = mol
        """ The whole system. """
        self.basis = basis
        """ Orbital basis of the whole system. """
        if subsystems is None:
            subsystems = EH.detect_subsystems(mol)
        subsystems = [sorted(int(i) for i in atoms) for atoms in subsystems]
        flat = sorted(i for atoms in subsystems for i in atoms)
        if flat != list(range(int(mol.natoms))) or any(len(atoms) == 0 for atoms in subsystems):
            raise ValueError('subsystems must assign every atom of the molecule to exactly one (non-empty) subsystem.')
        self.subsystems = subsystems
        """ Atom indices of every subsystem. """
        self.nsub = len(subsystems)
        """ Number of subsystems. """
        if charges is None:
            charges = [0] * self.nsub
        if len(charges) != self.nsub:
            raise ValueError('charges must give one charge per subsystem.')
        self.charges = [int(q) for q in charges]
        """ Charge of every subsystem. """
        self.auxbasis = auxbasis
        """ Auxiliary basis of the whole system (density fitting); default def2-universal-jfit. """
        self.xc = 'PBE' if xc is None else xc
        """ Exchange-correlation functional of the subsystems: LDA, GGA, meta-GGA or global hybrid. """
        self.kedf = kedf
        """ Kinetic-energy functional of the non-additive kinetic term (None: no such term). """
        self.xc_nadd = xc_nadd
        """ Functional of the non-additive exchange-correlation term, an LDA or GGA (None: `xc`; PBE for a
        meta-GGA `xc`; for a hybrid `xc` the GGA it is built on). """
        self.auxbasis_exchange = 'def2-universal-jkfit'
        """ Name of the auxiliary basis set for the density-fitted exact exchange of the subsystems (hybrid
        functionals, `isDF=True`): every subsystem uses the functions on its own atoms. The Coulomb term
        keeps `auxbasis`. """
        self.basis_expansion = str(basis_expansion).lower()
        """ 'monomolecular' (own basis functions) or 'supermolecular' (basis functions of the whole system). """
        if self.basis_expansion not in ('monomolecular', 'supermolecular'):
            raise ValueError("basis_expansion must be 'monomolecular' or 'supermolecular'.")

        self.conv_crit = conv_crit
        """ Convergence criterion: the energy changes by less than this between two cycles (Hartree) and the
        norm of the commutators FDS - SDF of all subsystems is below sqrt(10 conv_crit), so that an
        accidentally small energy change does not end the iterations. """
        self.max_cycles = 50
        """ Maximum number of cycles. In every cycle all subsystems are relaxed once, each in the
        density of all the others (a freeze-and-thaw step with every subsystem thawed at the same time). """
        self.diis_space = 6
        """ Number of Kohn-Sham matrices kept by DIIS (applied to all subsystem matrices together). """
        self.ncores = ncores
        """ Number of threads. """
        self.isDF = True
        """ Density fitting (DF_algo=12) for the Coulomb term. False: four-center integrals, evaluated in
        every cycle for the change of the density (direct). """
        self.rys = True
        """ Four-center integrals (`isDF=False`) by Rys quadrature (True) or the Obara-Saika scheme (False). """
        self.threshold_4c2e = 1e-11
        """ Screening threshold of the four-center Coulomb matrices (`isDF=False`). """
        self.threshold_schwarz = 1e-09
        """ Schwarz threshold of the three-center integrals. """
        self.strict_schwarz = True
        """ Stricter Schwarz screening, as in `DFT`. """
        self.multipole_options = {}
        """ Far-field parameters of DF_algo=12 (see `DFT.multipole_options`). """
        self.max_memory_ints3c2e = None
        """ Memory budget (GB) of the stored near-field three-center integrals (see `DFT.max_memory_ints3c2e`). """
        self.fit_solver = 'auto'
        """ Monomolecular expansion, density fitting: how the fitting equations `V c = gamma` of the total
        density are solved. 'iterative': the Coulomb metric as a sparse near field plus exact multipoles and a
        preconditioned iterative solver (`pyfock.Embedding_Helper.DensityFitSparse`); memory and time
        proportional to the number of auxiliary functions, the same coefficients to the tolerance of the
        solver. 'direct': the dense metric and its Cholesky factorization
        (`pyfock.Embedding_Helper.DensityFit`): 8 naux^2 bytes and naux^3/3 operations. 'auto' (default):
        'direct' up to `fit_direct_max` auxiliary functions, where the factorization is cheaper than the
        iterations, and 'iterative' beyond; the dense fit is also taken, as long as its metric fits into the
        memory, when the iterative one is out of its range: a metric of a subsystem with a condition number
        above 1e10 (Cartesian functions with a large fitting set), or a solver that does not converge
        (diffuse auxiliary functions). """
        self.fit_direct_max = 10000
        """ Number of (Cartesian) auxiliary functions up to which `fit_solver='auto'` uses the dense metric
        (10000: about 120 water molecules with def2-universal-jfit, 0.8 GB). On 16 threads the two fits
        take the same time there: the dense one is up to 0.5 s ahead for 32 to 100 molecules (its
        factorization costs less than the iterations of ten cycles), the iterative one 1 s ahead for 139
        and 3 to 4 s for 200 (docs/developers/fde_sdft.md, section 9.4). """
        self.fit_options = {}
        """ Options of the iterative solver (`fit_solver='iterative'`): `precision` (penetration error allowed
        for a pair of auxiliary shells without a stored block, 1e-13), `overlap_radius` (8 bohr) and
        `overlap_lmax` (1) of the domains of the preconditioner, `tol` (norm of the residual at which a solve
        stops, 1e-6), `max_directions` (search directions kept from cycle to cycle, 600), `direct_below`
        (up to this number of auxiliary functions the preconditioner is one block, the inverse of the whole
        metric; 0), `coarse` (the coarse space of the subsystem charges, which keeps the number of iterations
        from growing with the size of the system; True), `coarse_memory` (GB allowed for it, 16; the far
        fields of the coarse vectors take subsystems x atoms x 25 numbers, 5.4 GB for 3000 water molecules)
        and `max_iterations` (iterations allowed for one solve, 600). The iterative fit is meant for compact
        fitting sets; with diffuse auxiliary functions (aug-cc-pVXZ-RIFIT) it needs hundreds of iterations or
        does not converge: `fit_solver = 'auto'` then continues with the dense fit if its metric fits into
        the memory, `'iterative'` stops with `pyfock.Integrals.coulomb_metric_solver.FitNotConverged`. """
        self.sao = False
        """ Spherical (True) or Cartesian (False, default) basis functions. """
        self.grids = None
        """ Integration grid of the whole system (an object with `coords` and `weights`); generated when None. """
        self.gridsLevel = gridsLevel
        """ Grid level, 0 (coarsest) to 9. """
        self.grids_scheme = 'treutler'
        """ Grid scheme, as in `DFT`. """
        self.grids_options = {}
        """ Extra keyword arguments for `Grids`. """
        self.prune_grids = True
        """ Drop the points where the starting density times the weight is below 1e-11 (generated grids only). """
        self.ao_cutoff = None
        """ Monomolecular expansion: value below which a basis function is neglected on the grid. None keeps
        the radial cutoffs of the basis (function values of 1e-9, as in `DFT`). Because functions of
        different subsystems are never multiplied with each other here, a looser value (e.g. 1e-6) changes
        the energy very little and makes the grid pass cheaper; see docs/developers/fde_sdft.md. """
        self.rho_cutoff = 1e-10
        """ Monomolecular expansion: the kinetic functional of the density of a single subsystem, `rho_I`,
        is evaluated at the grid points where that density exceeds this value. On a grid of the whole
        system most points lie in the far tail of most subsystems, where the term is negligible. """
        self.rho_cutoff_xc = None
        """ Monomolecular expansion: the same for the xc functionals of `rho_I`, which are evaluated only
        when the functional of the subsystems differs from the non-additive one (meta-GGAs, hybrids, a
        given `xc_nadd`). None (default): `rho_cutoff`. Every grid point lies in the tails of several
        subsystems and a meta-GGA costs ten times a GGA per point, so a larger value saves time; what is
        neglected is the difference of the two functionals at low density, which depends on the pair of
        functionals (1e-6: 1e-12 Hartree per water molecule for TPSS with PBE, 4e-7 for PBE0 with PBE;
        see docs/developers/fde_sdft.md). """
        self.dmats_guess = None
        """ Starting density matrices, one per subsystem (CAO); default: superposition of atomic densities. """
        self.harris_step = False
        """ After the subsystems have converged, evaluate the Kohn-Sham energy functional of the whole system
        once on the sum of the subsystem densities (the Harris functional): one Kohn-Sham matrix in the basis
        of the whole system and its occupied eigenvalues, without further self-consistency (`harris_direct`
        chooses how). The result is `Harris_energy`; `Total_energy`, the
        densities and the orbitals of the subsystems are not changed. The approximate kinetic-energy
        functional then acts on this energy only through the density, to second order, which removes most of
        the error of the subsystem-DFT energy against a Kohn-Sham calculation of the whole system. The step
        needs the integrals between the subsystems once (see docs/developers/fde_sdft.md for the cost). """
        self.harris_direct = True
        """ Monomolecular expansion with density fitting: build the Kohn-Sham matrix of the Harris step from the
        fit, the matrices and the grid of the converged calculation and relax the occupied space of the
        subsystems instead of diagonalizing (`pyfock.Harris_Helper`, on the GPU `pyfock.Harris_Helper_cupy`).
        With False (and in all other cases) everything is evaluated anew
        (`pyfock.Embedding_Helper.harris_energy`), which gives the same energy to the accuracy of the integral
        screening and takes several times longer. """
        self.use_gpu = bool(use_gpu)
        """ Run on the GPU (CuPy and Numba CUDA): the grid terms of all subsystems, the density-fitted Coulomb
        term, the linear algebra of the blocks, DIIS and the Harris step on the device, the data kept there across
        the cycles (see docs/developers/fde_sdft.md, section 8). The one-electron integrals, the exact exchange of hybrid
        functionals and the four-center Coulomb term (`isDF=False`) are evaluated on the host. """
        self.verbose = True
        """ Print the progress of the calculation. """

        # results
        self.Total_energy = None
        """ Total energy (Hartree). """
        self.Harris_energy = None
        """ Harris energy of the converged subsystem densities (Hartree), when `harris_step` is set. """
        self.harris = {}
        """ Details of the Harris step: 'functional' (Kohn-Sham energy expression at the sum density),
        'band' (twice the sum of the occupied eigenvalues), 'gap' and 'timings'; with `harris_direct` also
        'info' (numbers of integrals and of iterations). """
        self.energies = {}
        """ Energy terms of the last `scf()` call. """
        self.dmats = None
        """ Density matrix of every subsystem (CAO; its own basis functions in the monomolecular expansion,
        those of the whole system in the supermolecular one). """
        self.mo_energies = None
        """ Orbital energies of every subsystem. """
        self.mo_coefficients = None
        """ Orbital coefficients of every subsystem (working representation: spherical when `sao`). """
        self.bfs_of_subsystem = None
        """ Monomolecular expansion: indices, in the basis of the whole system, of the basis functions of
        every subsystem. """
        self.converged = False
        """ Whether the last `scf()` converged. """
        self.niter = 0
        """ Number of cycles of the last `scf()`. """
        self.scf_energies = []
        """ Total energy after every cycle. """
        self.timings = {}
        """ Wall time in seconds of the parts of the calculation. """

    # ------------------------------------------------------------------------------------
    def _print(self, *args):
        if self.verbose:
            print(*args, flush=True)

    def _electrons(self, mol_s):
        """Electrons of every subsystem of the (subsystem-ordered) molecule."""
        Z = np.asarray(mol_s.Zcharges, dtype=np.int64)
        nel = []
        a0 = 0
        for I, atoms in enumerate(self.subsystems):
            n = int(Z[a0:a0 + len(atoms)].sum()) - self.charges[I]
            a0 += len(atoms)
            if n <= 0 or n % 2 != 0:
                raise ValueError('Subsystem ' + str(I) + ' has ' + str(n) + ' electrons: only closed-shell '
                                 'subsystems are supported (see the charges argument).')
            nel.append(n)
        if sum(nel) != int(self.mol.nelectrons):
            raise ValueError('The subsystem charges give ' + str(sum(nel)) + ' electrons, but the molecule has '
                             + str(int(self.mol.nelectrons)) + '.')
        return nel

    def _ordered_system(self):
        """The molecule and basis with the atoms of every subsystem consecutive (the given objects
        when they already are), and the position in the given basis of every function of the ordered one."""
        mol, basis = self.mol, self.basis
        order = [i for atoms in self.subsystems for i in atoms]
        if order == list(range(int(mol.natoms))):
            return mol, basis, np.arange(basis.bfs_nao)
        species = {str(s) for s in mol.basisSpecies}
        mol_s = EH.submolecule(mol, order, 0, EH.basis_blocks(basis.basisSet, species))
        mol_s.nelectrons = int(mol.nelectrons)
        mol_s.charge = mol.charge
        basis_s = mol_s.basis
        bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
        first = np.searchsorted(bf_atoms, np.arange(mol.natoms), side='left')
        last = np.searchsorted(bf_atoms, np.arange(mol.natoms), side='right')
        perm = np.concatenate([np.arange(first[i], last[i]) for i in order])
        return mol_s, basis_s, perm

    # ------------------------------------------------------------------------------------
    def scf(self):
        """
        Relax all subsystems until the total energy changes by less than ``conv_crit``.

        Returns
        -------
        Etot : float
            Total energy in Hartree.
        dmats : list of ndarray
            Density matrix of every subsystem (Cartesian basis functions).
        """
        t_scf = timer()
        ncores = max(1, int(self.ncores))
        self.timings = {}
        numba.set_num_threads(min(ncores, int(numba.config.NUMBA_NUM_THREADS)))
        os.environ['RAYON_NUM_THREADS'] = str(ncores)
        limiter = threadpool_limits(limits=ncores, user_api='blas')
        try:
            self._print('\n' + '=' * 78)
            self._print('Subsystem DFT: ' + str(self.nsub) + ' subsystems, ' + self.basis_expansion + ' basis expansion')
            self._print('=' * 78)
            self._print('Running on ' + str(numba.get_num_threads()) + ' threads.')
            self.funcs = emb.EmbeddingFunctionals(self.xc, self.xc_nadd, self.kedf, hybrid=True)
            self._print(self.funcs.describe())
            self.Harris_energy = None
            self.harris = {}
            self._dfplan_all = None
            self._converged_state = None
            if self.use_gpu:
                _require_gpu()
                self._print('GPU: ' + _gpu_name() + '.')
            with _default_stream(self.use_gpu):
                if self.basis_expansion == 'monomolecular':
                    E = self._scf_monomolecular_gpu() if self.use_gpu else self._scf_monomolecular()
                else:
                    E = self._scf_supermolecular_gpu() if self.use_gpu else self._scf_supermolecular()
                if self.harris_step:
                    self._harris()
            self._dfplan_all = None           # the stored three-center integrals are not kept after the run
        finally:
            limiter.restore_original_limits()
        self.timings['total'] = timer() - t_scf
        self._print_summary()
        return E, self.dmats

    def _harris(self):
        """Harris energy of the converged subsystem densities (see `harris_step`)."""
        t0 = timer()
        isDF = bool(self.isDF)
        if self._converged_state is not None:
            res = self._harris_direct()
        else:
            if self.use_gpu:
                from . import Embedding_Helper_cupy as EHG
                harris = EHG.harris_energy_cupy
            else:
                harris = EH.harris_energy
            res = harris(self.mol, self.basis, self.total_density_matrix(), self.grids.coords,
                         self.grids.weights, self.xc, auxbasis=self.auxbasis,
                         df=self._df if isDF else None, dfplan=self._dfplan_all if isDF else None,
                         isDF=isDF, sao=self.sao, ncores=int(self.ncores),
                         threshold_schwarz=self.threshold_schwarz, strict_schwarz=self.strict_schwarz,
                         multipole_options=self.multipole_options,
                         max_memory_ints3c2e=self.max_memory_ints3c2e, threshold_4c2e=self.threshold_4c2e,
                         rys=self.rys, auxbasis_exchange=self.auxbasis_exchange, verbose=self.verbose)
        self.Harris_energy = res['harris']
        self.energies['harris'] = res['harris']
        self.harris = {key: res[key] for key in ('functional', 'band', 'gap', 'timings', 'info') if key in res}
        if self.use_gpu and isDF:
            self._df.release()            # the factor of the metric on the device
        self.timings['harris'] = timer() - t0

    def _harris_direct(self):
        """The Harris energy from the last cycle of the monomolecular expansion (see `harris_direct`)."""
        from scipy.linalg import block_diag
        st = self._converged_state
        self._converged_state = None
        mol, basis = st['mol'], st['basis']
        ncores = int(self.ncores)
        sgrid = st.pop('sgrid')
        sgrid.V_store = None                            # the potential matrices of the subsystems are not needed any more
        if self.ao_cutoff is not None:                  # the grid pass of the subsystems used truncated functions
            plan = build_xc_plan(basis, np.ascontiguousarray(self.grids.coords, dtype=np.float64),
                                 np.ascontiguousarray(self.grids.weights, dtype=np.float64), ncores=ncores)
            if self.use_gpu:
                from .Integrals import eval_xc_emb_cupy as embg
                sgrid = embg.SubsystemGridGPU(plan, st['shell_groups'])
            else:
                sgrid = emb.SubsystemGrid(plan, st['shell_groups'], potential=False)
        exchange = None
        if self.funcs.exx != 0.0:
            def exchange():
                species = {str(sp) for sp in mol.basisSpecies}
                aux_k = EH.submolecule(mol, range(int(mol.natoms)), 0,
                                       EH.basis_text(species, str(self.auxbasis_exchange))).basis
                xk = EH.FittedExchange(basis, aux_k, EH.schwarz_factors(basis), sao=self.sao,
                                       threshold_schwarz=self.threshold_schwarz, strict_schwarz=self.strict_schwarz,
                                       verbose=False)
                D_flat = st['D_flat'].get() if self.use_gpu else st['D_flat']
                L = [EH.density_factor(D) for D in sgrid.unpack(D_flat)]
                return xk.K(np.ascontiguousarray(block_diag(*L)))
        if self.use_gpu:
            from .Harris_Helper_cupy import harris_energy_of_subsystems_cupy as harris
        else:
            from .Harris_Helper import harris_energy_of_subsystems as harris
        return harris(funcs=self.funcs, sgrid=sgrid, fit_mol=self.mol, auxbasis=self.auxbasis, sao=self.sao,
                      exchange=exchange, ncores=ncores, verbose=self.verbose, **st)

    # ------------------------------------------------------------------------------------
    def _fit_arguments(self):
        return dict(sao=self.sao, threshold_schwarz=self.threshold_schwarz, strict_schwarz=self.strict_schwarz,
                    multipole_options=self.multipole_options, max_memory_ints3c2e=self.max_memory_ints3c2e,
                    verbose=self.verbose)

    def _dense_metric_fits(self):
        """(bytes of the dense metric, bytes that are free, whether it fits) on the host or the device."""
        naux = int(self.auxbasis.bfs_nao)
        need = 8.0 * naux * naux
        if self.use_gpu:
            import cupy as cp
            available = cp.cuda.Device().mem_info[0] + cp.get_default_memory_pool().free_bytes()
        else:
            import psutil
            available = psutil.virtual_memory().available
        return need, available, need <= 0.6 * available

    def _dense_fit_instead(self, df, direct_class, error):
        """`fit_solver = 'auto'`: the iterative fit `df` did not converge (`error`), or (`error` None) the
        metric is too ill-conditioned for it; the dense fit takes over when its metric fits into the memory.
        With `fit_solver = 'iterative'` the error is passed on."""
        if str(self.fit_solver).lower() != 'auto':
            raise error
        need, available, fits = self._dense_metric_fits()
        if not fits:
            if error is None:
                return df
            raise type(error)(str(error) + ' The dense fit would need ' + format(need / 1e9, '.1f') + ' GB for the '
                              'metric (' + format(available / 1e9, '.1f') + ' GB are free).') from error
        if error is None:
            self._print('The Coulomb metric of the auxiliary basis is ill-conditioned (condition number of a '
                        'subsystem block ' + format(df.block_condition, '.1e') + '): the dense metric and its '
                        'Cholesky factorization are used (fit_solver = "direct"). Spherical auxiliary functions '
                        '(sao = True) are far better conditioned.')
        else:
            self._print('The iterative fit did not converge (' + str(error).split('.')[0] + '): continuing with '
                        'the dense metric and its Cholesky factorization (fit_solver = "direct").')
        spent = dict(df.timings)
        if hasattr(df, 'release'):
            df.release()
        dense = direct_class(self.auxbasis, **self._fit_arguments())
        for key, value in spent.items():
            dense.timings[key] = dense.timings.get(key, 0.0) + value
        self._df = dense
        return dense

    def _density_fit(self, direct_class, iterative_class):
        """The density-fitting object of the monomolecular expansion (`fit_solver`)."""
        solver = str(self.fit_solver).lower()
        common = self._fit_arguments()
        if solver not in ('auto', 'iterative', 'direct'):
            raise ValueError("fit_solver must be 'auto', 'iterative' or 'direct'.")
        if solver == 'auto':
            solver = 'direct' if int(self.auxbasis.bfs_nao) <= int(self.fit_direct_max) else 'iterative'
        if solver == 'direct':
            return direct_class(self.auxbasis, **common)
        unknown = set(self.fit_options) - {'precision', 'overlap_radius', 'overlap_lmax', 'tol', 'max_directions',
                                           'direct_below', 'coarse', 'coarse_memory', 'max_iterations'}
        if unknown:
            raise ValueError('unknown fit_options ' + str(sorted(unknown)))
        # the subsystem of every atom of the molecule: the blocks of the preconditioner
        atom_groups = np.empty(int(self.mol.natoms), dtype=np.int64)
        for I, atoms in enumerate(self.subsystems):
            atom_groups[np.asarray(atoms, dtype=np.int64)] = I
        df = iterative_class(self.auxbasis, atom_groups, **common, **self.fit_options)
        condition = getattr(df, 'block_condition', None)
        if str(self.fit_solver).lower() == 'auto' and condition is not None and condition > ILL_CONDITIONED:
            # beyond what the iterative fit handles reliably (Cartesian functions with a large fitting set)
            df = self._dense_fit_instead(df, direct_class, None)
        return df

    # ------------------------------------------------------------------------------------
    def _make_grid(self, mol):
        t0 = timer()
        grids = self.grids
        generated = grids is None
        if generated:
            options = dict(self.grids_options)
            options.setdefault('sort', False)      # the grid partition orders the points itself
            if self.use_gpu:
                # the screened Becke partitioning on the device where double precision is fast (on a GeForce
                # card the threaded CPU kernel is faster)
                options.setdefault('use_gpu', _gpu_double_precision_is_fast())
            grids = Grids(mol, level=self.gridsLevel, ncores=int(self.ncores), scheme=self.grids_scheme,
                          verbose=self.verbose, **options)
        self.timings['grids'] = timer() - t0
        return grids, generated

    def _prune(self, grids, plan, rho, build):
        """Drop the points with a negligible starting density and partition the remaining grid again."""
        keep = np.empty(plan.ngrids, dtype=np.bool_)
        pruning_mask(np.ascontiguousarray(rho, dtype=np.float64), plan.weights, plan.perm, 1e-11, keep)
        ndel = int(keep.shape[0] - np.count_nonzero(keep))
        if ndel > 0:
            if hasattr(grids, 'prune_by_mask'):
                grids.prune_by_mask(keep)
            else:
                grids.coords = np.ascontiguousarray(np.asarray(grids.coords)[keep])
                grids.weights = np.ascontiguousarray(np.asarray(grids.weights)[keep])
            plan = build(grids)
        self._print('Grid: ' + str(plan.ngrids) + ' points (' + str(ndel)
                    + ' dropped where the starting density is negligible).')
        return plan

    # ------------------------------------------------------------------------------------
    def _scf_monomolecular(self):
        tm = self.timings
        ncores = int(self.ncores)
        funcs = self.funcs
        nsub = self.nsub
        t0 = timer()
        mol, basis, perm_to_given = self._ordered_system()
        nel = self._electrons(mol)
        nao = int(basis.bfs_nao)
        bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
        atom_sub = np.repeat(np.arange(nsub), [len(a) for a in self.subsystems])
        bf_sub = atom_sub[bf_atoms]
        sh_bf0 = np.asarray(basis.shell_bfs_offset, dtype=np.int64)
        sh_sub = np.ascontiguousarray(bf_sub[sh_bf0])
        sub_n = np.bincount(bf_sub, minlength=nsub).astype(np.int64)
        b0 = np.zeros(nsub + 1, dtype=np.int64)
        b0[1:] = np.cumsum(sub_n)
        self.bfs_of_subsystem = [perm_to_given[b0[I]:b0[I + 1]] for I in range(nsub)]
        self._print('\n' + str(mol.natoms) + ' atoms, ' + str(int(mol.nelectrons)) + ' electrons, ' + str(nao)
                    + ' basis functions; subsystems with ' + str(int(sub_n.min())) + ' to ' + str(int(sub_n.max()))
                    + ' basis functions; ' + ('spherical' if self.sao else 'Cartesian') + ' basis functions.')
        tm['subsystems'] = timer() - t0

        # ---- one-electron integrals of every subsystem block (all nuclei) and the Schwarz factors of the
        # pairs within the subsystems, all blocks in one parallel pass; the blocks are stored one after the
        # other, which is the layout of SubsystemGrid.pack
        t0 = timer()
        S_1e, T_1e, V_1e, Q_1e = block_one_electron(basis, mol, b0, schwarz_screening=self.strict_schwarz,
                                                    ncores=ncores)
        blk = np.zeros(nsub + 1, dtype=np.int64)
        blk[1:] = np.cumsum(sub_n ** 2)
        S_blk = [S_1e[blk[I]:blk[I + 1]].reshape(int(sub_n[I]), int(sub_n[I])) for I in range(nsub)]
        H_1e = T_1e + V_1e
        if getattr(basis, 'has_ecp', False):
            Vecp = Integrals.ecp_mat_symm(basis)
            for I in range(nsub):
                a, b = int(b0[I]), int(b0[I + 1])
                H_1e[blk[I]:blk[I + 1]] += Vecp[a:b, a:b].ravel()
            del Vecp
        Enn = EH.nuclear_repulsion(mol)
        tm['one_electron'] = timer() - t0

        # ---- Coulomb: the fit of the total density; all matrices as the blocks of the subsystems (Q_1e, the
        # density and the Coulomb matrices: nothing of the size of the whole basis squared)
        t0 = timer()
        if self.isDF:
            if self.auxbasis is None:
                self.auxbasis = Basis(self.mol, {'all': Basis.load(mol=self.mol, basis_name='def2-universal-jfit')})
            df = self._density_fit(EH.DensityFit, EH.DensityFitSparse)
            dfplan = df.make_plan(basis, Q_1e, shell_groups=sh_sub, verbose=self.verbose, blocks=True)
            self._df = df
        else:
            fc = EH.FourCenterCoulomb(basis, sh_sub, threshold=self.threshold_4c2e, rys=self.rys, verbose=self.verbose)
        tm['coulomb_setup'] = timer() - t0

        # ---- exact exchange of every subsystem (hybrid functionals): density fitting with the orbital pairs
        # and the auxiliary functions of the subsystem alone; with four-center integrals it comes from the
        # Coulomb pass (the shell pairs there are pairs within a subsystem)
        exx = funcs.exx
        xk = None
        if exx != 0.0 and self.isDF:
            t0 = timer()
            species_all = {str(sp) for sp in mol.basisSpecies}
            text = EH.basis_blocks(basis.basisSet, species_all)
            aux_text = EH.basis_text(species_all, str(self.auxbasis_exchange))
            atom0 = np.concatenate(([0], np.cumsum([len(a) for a in self.subsystems]))).astype(np.int64)
            xk = []
            for I in range(nsub):
                atoms_I = list(range(int(atom0[I]), int(atom0[I + 1])))
                species = {str(mol.basisSpecies[i]) for i in atoms_I}
                basis_I = EH.submolecule(mol, atoms_I, 0, EH.basis_blocks(text, species)).basis
                aux_I = EH.submolecule(mol, atoms_I, 0, EH.basis_blocks(aux_text, species)).basis
                a, b = int(b0[I]), int(b0[I + 1])
                if int(basis_I.bfs_nao) != b - a:
                    raise RuntimeError('The basis of subsystem ' + str(I) + ' does not match its block.')
                Qb = np.ascontiguousarray(Q_1e[blk[I]:blk[I + 1]].reshape(b - a, b - a))
                xk.append(EH.FittedExchange(basis_I, aux_I, Qb, sao=self.sao,
                                            threshold_schwarz=self.threshold_schwarz,
                                            strict_schwarz=self.strict_schwarz, verbose=False))
            tm['exchange_setup'] = timer() - t0
            self._print('Exact exchange (RI-K, ' + str(self.auxbasis_exchange) + '): ' + str(sum(x.naux for x in xk))
                        + ' auxiliary functions in ' + str(nsub) + ' subsystems, '
                        + format(sum(float(x.exchange.memory_gb) for x in xk), '.2f') + ' GB of three-center rows, '
                        + format(tm['exchange_setup'], '.2f') + ' s.')

        # ---- starting density
        t0 = timer()
        if self.dmats_guess is not None:
            D_blk = [np.array(D, dtype=np.float64) for D in self.dmats_guess]
        else:
            D_blk = EH.atomic_guess_blocks(mol, basis, b0)
        tm['guess'] = timer() - t0

        # ---- grid, partition, subsystem layout
        grids, generated = self._make_grid(self.mol)
        t0 = timer()
        basis_grid = _basis_with_cutoff(basis, self.ao_cutoff)

        def build(g):
            return build_xc_plan(basis_grid, np.ascontiguousarray(g.coords, dtype=np.float64),
                                 np.ascontiguousarray(g.weights, dtype=np.float64), ncores=ncores)
        plan = build(grids)
        if generated and self.prune_grids:
            sg0 = emb.SubsystemGrid(plan, sh_sub, potential=False)
            plan = self._prune(grids, plan, emb.subsystem_density(sg0, sg0.pack(D_blk), ncores), build)
        else:
            self._print('Grid: ' + str(plan.ngrids) + ' points.')
        self.grids = grids
        sgrid = emb.SubsystemGrid(plan, sh_sub)
        self._print(sgrid.describe())
        tm['xc_plan'] = timer() - t0

        # ---- linear algebra of the blocks, batched over subsystems of the same size
        t0 = timer()
        spaces = _BlockSpaces(basis, b0, S_blk, [n // 2 for n in nel], self.sao)
        ptr = sgrid.sub_ptr
        H_flat = H_1e
        D_flat = sgrid.pack(D_blk)
        Dw = spaces.density_to_work(spaces.gather(D_flat, ptr))
        if self.isDF:
            J_buf = np.zeros(int(D_flat.shape[0]))
        else:
            # four-center integrals work on matrices of the whole basis: the position of every element of the
            # flat blocks in such a matrix (row-major)
            flat_idx = np.concatenate([(np.arange(b0[I], b0[I + 1])[:, None] * nao
                                        + np.arange(b0[I], b0[I + 1])[None, :]).ravel() for I in range(nsub)])
            D_full = np.zeros((nao, nao))
        tm['setup_linear_algebra'] = timer() - t0

        rho_xc = float(self.rho_cutoff if self.rho_cutoff_xc is None else self.rho_cutoff_xc)
        diis = EH.DIIS(self.diis_space)
        E_old = None
        self.converged = False
        self.scf_energies = []
        J_flat = None
        K_flat = None
        D_last = None
        factors = None            # per subsystem: L with D = L L^T from the occupied orbitals (CAO)
        Ex = 0.0
        self._print('\n cycle        total energy / Ha          change      |FDS-SDF|      time / s')
        for it in range(1, int(self.max_cycles) + 1):
            t_it = timer()
            # ---- Coulomb matrices of all subsystems (potential of the total density)
            t0 = timer()
            if self.isDF:
                gamma = df.gamma(dfplan, D_flat)
                try:
                    coeff = df.solve(gamma)
                except FitNotConverged as error:
                    df = self._dense_fit_instead(df, EH.DensityFit, error)
                    coeff = df.solve(gamma)
                J_flat = df.J(dfplan, coeff, out=J_buf)
                EJ = df.energy(gamma, coeff)
            else:
                # the four-center matrices are updated with the change of the density; with a hybrid
                # functional the same pass gives the exchange within the subsystems
                np.put(D_full, flat_idx, D_flat if J_flat is None else D_flat - D_last)
                if exx != 0.0:
                    dJ, dK = fc.JK(D_full)
                    K_flat = np.take(dK, flat_idx) if K_flat is None else K_flat + np.take(dK, flat_idx)
                else:
                    dJ = fc.J(D_full)
                J_flat = np.take(dJ, flat_idx) if J_flat is None else J_flat + np.take(dJ, flat_idx)
                D_last = D_flat.copy()
                EJ = 0.5 * float(np.dot(D_flat, J_flat))
            tm['coulomb'] = tm.get('coulomb', 0.0) + timer() - t0
            if exx != 0.0:
                t0 = timer()
                if self.isDF:
                    if factors is None:
                        factors = [EH.density_factor(D) for D in sgrid.unpack(D_flat)]
                    K_flat = sgrid.pack([xk[I].K(factors[I]) for I in range(nsub)])
                Ex = -0.25 * exx * float(np.dot(D_flat, K_flat))
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            # ---- exchange-correlation and non-additive terms of all subsystems
            t0 = timer()
            en, V_flat = emb.eval_subsystems(sgrid, D_flat, funcs, ncores=ncores, rho_sub=self.rho_cutoff,
                                             rho_xc=rho_xc)
            tm['xc'] = tm.get('xc', 0.0) + timer() - t0
            t0 = timer()
            E1 = float(np.dot(D_flat, H_flat))
            E = E1 + Enn + EJ + en['Exc'] + Ex + en['T_nadd']
            self.scf_energies.append(E)
            G_flat = H_flat + J_flat + V_flat
            if exx != 0.0:
                G_flat -= 0.5 * exx * K_flat
            F = spaces.work(spaces.gather(G_flat, ptr))
            err = spaces.diis_error(F, Dw)
            enorm = float(np.sqrt(sum(float(np.vdot(e, e)) for e in err)))
            dE = 0.0 if E_old is None else E - E_old
            self.niter = it
            if E_old is not None and abs(dE) < self.conv_crit and enorm < np.sqrt(10.0 * self.conv_crit):
                self.converged = True
            if not self.converged and it < int(self.max_cycles):
                Fx = diis.extrapolate(spaces.flatten(F), spaces.flatten(err))
                eps, C, Dw = spaces.diagonalize(spaces.unflatten(Fx))
                D_flat = spaces.scatter(spaces.density_to_cao(Dw), ptr, D_flat.shape[0])
                if exx != 0.0 and self.isDF:
                    factors = spaces.density_factors(C)
            tm['diag'] = tm.get('diag', 0.0) + timer() - t0
            self._print(' %4d   %24.12f   %12.3e   %10.3e   %10.2f' % (it, E, dE, enorm, timer() - t_it))
            E_old = E
            if self.converged:
                break
        if self.converged:
            self._print(' converged after ' + str(self.niter) + ' cycles.')
        else:
            self._print(' NOT converged after ' + str(self.niter) + ' cycles.')
        eps, C, _ = spaces.diagonalize(F)
        self.Total_energy = E
        self.dmats = [np.array(D) for D in sgrid.unpack(D_flat)]
        self.mo_energies = spaces.per_subsystem(eps)
        self.mo_coefficients = spaces.per_subsystem(C)
        Ekin = float(np.dot(D_flat, T_1e))
        self.energies = {'total': E, 'kinetic': Ekin, 'nuclear_attraction_and_ecp': E1 - Ekin,
                         'nuclear_repulsion': Enn, 'coulomb': EJ, 'xc': en['Exc'],
                         'kinetic_nonadditive': en['T_nadd'], 'electrons': en['nelec'],
                         'electrons_of_subsystems': en['subsystems'][:, 0].copy()}
        if 'Exc_nadd' in en:
            self.energies['xc_nonadditive'] = en['Exc_nadd']
            self.energies['xc_subsystems'] = en['E_sub']
        if exx != 0.0:
            # 'xc' and 'xc_subsystems' are the semilocal parts
            self.energies['exact_exchange'] = Ex
            self.energies['exact_exchange_of_subsystems'] = -0.25 * exx * np.array(
                [float(np.sum(D * K)) for D, K in zip(sgrid.unpack(D_flat), sgrid.unpack(K_flat))])
        if self.harris_step and self.harris_direct and self.isDF:
            self._converged_state = {
                'mol': mol, 'basis': basis, 'b0': b0, 'shell_groups': sh_sub, 'sgrid': sgrid, 'D_flat': D_flat,
                'S_flat': S_1e, 'H_flat': H_flat, 'J_flat': J_flat, 'coeff': coeff, 'E_fixed': E1 + Enn + EJ,
                'coefficients': self.mo_coefficients, 'nocc': np.array(nel, dtype=np.int64) // 2}
        return E

    # ------------------------------------------------------------------------------------
    def _scf_supermolecular(self):
        """Every subsystem expanded in the basis of the whole system (for testing: the cost per
        cycle is that of one Kohn-Sham iteration of the whole system per subsystem)."""
        tm = self.timings
        ncores = int(self.ncores)
        funcs = self.funcs
        nsub = self.nsub
        mol, basis = self.mol, self.basis
        if getattr(basis, 'has_ecp', False):
            raise NotImplementedError('Effective core potentials are not supported with the supermolecular '
                                      'basis expansion.')
        nao = int(basis.bfs_nao)
        Zall = np.asarray(mol.Zcharges, dtype=np.int64)
        nel = []
        for I, atoms in enumerate(self.subsystems):
            n = int(Zall[atoms].sum()) - self.charges[I]
            if n <= 0 or n % 2 != 0:
                raise ValueError('Subsystem ' + str(I) + ' has ' + str(n) + ' electrons: only closed-shell '
                                 'subsystems are supported (see the charges argument).')
            nel.append(n)
        if sum(nel) != int(mol.nelectrons):
            raise ValueError('The subsystem charges give ' + str(sum(nel)) + ' electrons, but the molecule has '
                             + str(int(mol.nelectrons)) + '.')
        self._print('\n' + str(mol.natoms) + ' atoms, ' + str(int(mol.nelectrons)) + ' electrons, ' + str(nao)
                    + ' basis functions for every subsystem.')
        t0 = timer()
        S = Integrals.overlap_mat_symm(basis)
        T = Integrals.kin_mat_symm(basis)
        sqrt_diag = EH.schwarz_factors(basis) if (self.isDF or self.strict_schwarz) else None
        V = Integrals.nuc_mat_symm(basis, mol, None, sqrt_diag if self.strict_schwarz else None)
        H = T + V
        space = EH.OrbitalSpace(basis, S, sao=self.sao)
        Enn = EH.nuclear_repulsion(mol)
        tm['one_electron'] = timer() - t0
        t0 = timer()
        if self.isDF:
            if self.auxbasis is None:
                self.auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
            df = EH.DensityFit(self.auxbasis, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                               strict_schwarz=self.strict_schwarz, multipole_options=self.multipole_options,
                               max_memory_ints3c2e=self.max_memory_ints3c2e, verbose=self.verbose)
            dfplan = df.make_plan(basis, sqrt_diag, verbose=self.verbose)
            self._df = df
            self._dfplan_all = dfplan         # all pairs of functions: what the Harris step needs
        else:
            fc = EH.FourCenterCoulomb(basis, None, threshold=self.threshold_4c2e, rys=self.rys, verbose=self.verbose)
        tm['coulomb_setup'] = timer() - t0
        exx = funcs.exx
        xk = None
        if exx != 0.0 and self.isDF:
            # one fit for all subsystems: they share the basis and the auxiliary functions
            t0 = timer()
            species_all = {str(sp) for sp in mol.basisSpecies}
            aux_k = EH.submolecule(mol, range(int(mol.natoms)), 0,
                                   EH.basis_text(species_all, str(self.auxbasis_exchange))).basis
            self._print('Exact exchange of the subsystems: ' + str(self.auxbasis_exchange) + '.')
            xk = EH.FittedExchange(basis, aux_k, sqrt_diag, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                                   strict_schwarz=self.strict_schwarz, verbose=self.verbose)
            tm['exchange_setup'] = timer() - t0
        t0 = timer()
        if self.dmats_guess is not None:
            D = [np.array(Dg, dtype=np.float64) for Dg in self.dmats_guess]
        else:
            D0 = EH.atomic_guess(mol, basis)
            bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
            D = []
            for atoms in self.subsystems:
                mask = np.isin(bf_atoms, atoms)
                D.append(np.where(mask[:, None] & mask[None, :], D0, 0.0))
        Dw = [space.density_to_work(Di) for Di in D]
        tm['guess'] = timer() - t0
        grids, generated = self._make_grid(mol)
        t0 = timer()

        def build(g):
            return build_xc_plan(basis, np.ascontiguousarray(g.coords, dtype=np.float64),
                                 np.ascontiguousarray(g.weights, dtype=np.float64), ncores=ncores)
        plan = build(grids)
        if generated and self.prune_grids:
            rho0 = emb.density_on_grid(plan, sum(D), 1, ncores)[0]
            plan = self._prune(grids, plan, rho0, build)
        else:
            self._print('Grid: ' + str(plan.ngrids) + ' points.')
        self.grids = grids
        self._print(plan.describe())
        tm['xc_plan'] = timer() - t0

        diis = EH.DIIS(self.diis_space)
        E_old = None
        self.converged = False
        self.scf_energies = []
        J = None
        K = [None] * nsub         # exchange matrix of every subsystem's own density (hybrid functionals)
        factors = [None] * nsub
        D_last = None
        Ex = 0.0
        self._print('\n cycle        total energy / Ha          change      |FDS-SDF|      time / s')
        for it in range(1, int(self.max_cycles) + 1):
            t_it = timer()
            t0 = timer()
            Dtot = sum(D)
            if self.isDF:
                gamma = df.gamma(dfplan, Dtot)
                coeff = df.solve(gamma)
                J = df.J(dfplan, coeff)
                EJ = 0.5 * float(np.dot(gamma, coeff))
            elif exx != 0.0:
                # one four-center pass per subsystem: its exchange matrix, and the Coulomb matrices add up
                dJ = 0.0
                for I in range(nsub):
                    dJ_I, dK_I = fc.JK(D[I] if D_last is None else D[I] - D_last[I])
                    K[I] = dK_I if K[I] is None else K[I] + dK_I
                    dJ = dJ + dJ_I
                J = dJ if J is None else J + dJ
                D_last = [Di.copy() for Di in D]
                EJ = 0.5 * float(np.sum(Dtot * J))
            else:
                J = fc.J(Dtot) if J is None else J + fc.J(Dtot - D_last)
                D_last = Dtot
                EJ = 0.5 * float(np.sum(Dtot * J))
            tm['coulomb'] = tm.get('coulomb', 0.0) + timer() - t0
            if exx != 0.0:
                t0 = timer()
                if self.isDF:
                    K = [xk.K(factors[I] if factors[I] is not None else EH.density_factor(D[I])) for I in range(nsub)]
                Ex_sub = [-0.25 * exx * float(np.sum(D[I] * K[I])) for I in range(nsub)]
                Ex = float(sum(Ex_sub))
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            t0 = timer()
            dens = [emb.density_on_grid(plan, Di, funcs.nd, ncores) for Di in D]
            rho_t = sum(d[0] for d in dens)
            grad_t = sum(d[1] for d in dens)
            Exc = 0.0
            T_act = 0.0
            F = []
            for I in range(nsub):
                bg = emb.make_background(funcs, rho_t - dens[I][0], grad_t - dens[I][1], ncores=ncores)
                en, Vxc = emb.eval_embedded(plan, D[I], funcs, bg, ncores=ncores)
                if exx != 0.0:
                    Vxc = Vxc - 0.5 * exx * K[I]
                F.append(space.work(H + J + Vxc))
                T_act += en['T_act']
                if funcs.same_xc:
                    Exc = en['Exc_tot']
                else:
                    Exc += en['E_sub'] - en['Exc_act']
                    Exc_tot = en['Exc_tot']
            if not funcs.same_xc:
                Exc += Exc_tot
            T_nadd = (en['T_tot'] - T_act) if funcs.nk > 0 else 0.0
            tm['xc'] = tm.get('xc', 0.0) + timer() - t0
            t0 = timer()
            E1 = float(np.sum(Dtot * H))
            E = E1 + Enn + EJ + Exc + Ex + T_nadd
            self.scf_energies.append(E)
            err = [space.diis_error(F[I], Dw[I]) for I in range(nsub)]
            enorm = float(np.sqrt(sum(float(np.vdot(e, e)) for e in err)))
            dE = 0.0 if E_old is None else E - E_old
            self.niter = it
            if E_old is not None and abs(dE) < self.conv_crit and enorm < np.sqrt(10.0 * self.conv_crit):
                self.converged = True
            if not self.converged and it < int(self.max_cycles):
                Fx = diis.extrapolate(np.array(F), np.array(err)).reshape(nsub, space.n, space.n)
                eps, C = [], []
                for I in range(nsub):
                    e_I, C_I, Dw[I] = space.diagonalize(Fx[I], nel[I] // 2)
                    D[I] = space.density_to_cao(Dw[I])
                    if exx != 0.0 and self.isDF:
                        factors[I] = space.density_factor(C_I, nel[I] // 2)
                    eps.append(e_I)
                    C.append(C_I)
            tm['diag'] = tm.get('diag', 0.0) + timer() - t0
            self._print(' %4d   %24.12f   %12.3e   %10.3e   %10.2f' % (it, E, dE, enorm, timer() - t_it))
            E_old = E
            if self.converged:
                break
        if self.converged:
            self._print(' converged after ' + str(self.niter) + ' cycles.')
        else:
            self._print(' NOT converged after ' + str(self.niter) + ' cycles.')
        eps, C = [], []
        for I in range(nsub):
            e_I, C_I, _ = space.diagonalize(F[I], nel[I] // 2)
            eps.append(e_I)
            C.append(C_I)
        self.Total_energy = E
        self.dmats = D
        self.mo_energies = eps
        self.mo_coefficients = C
        Ekin = float(np.sum(Dtot * T))
        self.energies = {'total': E, 'kinetic': Ekin, 'nuclear_attraction_and_ecp': E1 - Ekin,
                         'nuclear_repulsion': Enn, 'coulomb': EJ, 'xc': Exc, 'kinetic_nonadditive': T_nadd}
        if exx != 0.0:
            self.energies['exact_exchange'] = Ex
            self.energies['exact_exchange_of_subsystems'] = np.array(Ex_sub)
        return E

    # ------------------------------------------------------------------------------------
    def _scf_monomolecular_gpu(self):
        """:meth:`_scf_monomolecular` on the GPU: the same layout, starting density, grid and plans, with
        the grid terms, the Coulomb term, the block linear algebra and DIIS on the device (the density
        matrices, Kohn-Sham matrices and DIIS history stay there across the cycles)."""
        import cupy as cp
        from . import Embedding_Helper_cupy as EHG
        from .Integrals import eval_xc_emb_cupy as embg
        tm = self.timings
        ncores = int(self.ncores)
        funcs = self.funcs
        nsub = self.nsub
        stream = cp.cuda.get_current_stream()

        def sync():
            stream.synchronize()

        t0 = timer()
        mol, basis, perm_to_given = self._ordered_system()
        nel = self._electrons(mol)
        nao = int(basis.bfs_nao)
        bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
        atom_sub = np.repeat(np.arange(nsub), [len(a) for a in self.subsystems])
        bf_sub = atom_sub[bf_atoms]
        sh_bf0 = np.asarray(basis.shell_bfs_offset, dtype=np.int64)
        sh_sub = np.ascontiguousarray(bf_sub[sh_bf0])
        sub_n = np.bincount(bf_sub, minlength=nsub).astype(np.int64)
        b0 = np.zeros(nsub + 1, dtype=np.int64)
        b0[1:] = np.cumsum(sub_n)
        self.bfs_of_subsystem = [perm_to_given[b0[I]:b0[I + 1]] for I in range(nsub)]
        self._print('\n' + str(mol.natoms) + ' atoms, ' + str(int(mol.nelectrons)) + ' electrons, ' + str(nao)
                    + ' basis functions; subsystems with ' + str(int(sub_n.min())) + ' to ' + str(int(sub_n.max()))
                    + ' basis functions; ' + ('spherical' if self.sao else 'Cartesian') + ' basis functions.')
        tm['subsystems'] = timer() - t0

        # ---- one-electron integrals of every subsystem block: overlap, kinetic energy and Schwarz factors on the
        # host, the attraction by all nuclei (most of the work) on the device
        t0 = timer()
        S_1e, T_1e, V_flat_1e, Q_1e = EHG.block_one_electron_cupy(basis, mol, b0, schwarz_screening=self.strict_schwarz,
                                                                  ncores=ncores)
        blk = np.zeros(nsub + 1, dtype=np.int64)
        blk[1:] = np.cumsum(sub_n ** 2)
        S_blk = [S_1e[blk[I]:blk[I + 1]].reshape(int(sub_n[I]), int(sub_n[I])) for I in range(nsub)]
        T_flat = cp.asarray(T_1e)
        H_flat = T_flat + V_flat_1e
        del V_flat_1e
        if getattr(basis, 'has_ecp', False):
            Vecp = Integrals.ecp_mat_symm(basis)
            Vecp_flat = np.concatenate([Vecp[int(b0[I]):int(b0[I + 1]), int(b0[I]):int(b0[I + 1])].ravel()
                                        for I in range(nsub)])
            H_flat += cp.asarray(Vecp_flat)
            del Vecp
        Enn = EH.nuclear_repulsion(mol)
        sync()
        tm['one_electron'] = timer() - t0

        # ---- Coulomb: the fit on the device (all matrices as the blocks of the subsystems); four-center
        # integrals on the host
        t0 = timer()
        if self.isDF:
            if self.auxbasis is None:
                self.auxbasis = Basis(self.mol, {'all': Basis.load(mol=self.mol, basis_name='def2-universal-jfit')})
            df = self._density_fit(EHG.DensityFitGPU, EHG.DensityFitSparseGPU)
            dfplan = df.make_plan(basis, Q_1e, shell_groups=sh_sub, verbose=self.verbose, blocks=True)
            self._df = df
        else:
            fc = EH.FourCenterCoulomb(basis, sh_sub, threshold=self.threshold_4c2e, rys=self.rys, verbose=self.verbose)
        sync()
        tm['coulomb_setup'] = timer() - t0

        # ---- exact exchange of every subsystem (hybrid functionals): on the host, as on the CPU
        exx = funcs.exx
        xk = None
        if exx != 0.0 and self.isDF:
            t0 = timer()
            species_all = {str(sp) for sp in mol.basisSpecies}
            text = EH.basis_blocks(basis.basisSet, species_all)
            aux_text = EH.basis_text(species_all, str(self.auxbasis_exchange))
            atom0 = np.concatenate(([0], np.cumsum([len(a) for a in self.subsystems]))).astype(np.int64)
            xk = []
            for I in range(nsub):
                atoms_I = list(range(int(atom0[I]), int(atom0[I + 1])))
                species = {str(mol.basisSpecies[i]) for i in atoms_I}
                basis_I = EH.submolecule(mol, atoms_I, 0, EH.basis_blocks(text, species)).basis
                aux_I = EH.submolecule(mol, atoms_I, 0, EH.basis_blocks(aux_text, species)).basis
                a, b = int(b0[I]), int(b0[I + 1])
                if int(basis_I.bfs_nao) != b - a:
                    raise RuntimeError('The basis of subsystem ' + str(I) + ' does not match its block.')
                Qb = Q_1e[blk[I]:blk[I + 1]].reshape(b - a, b - a)
                xk.append(EH.FittedExchange(basis_I, aux_I, np.ascontiguousarray(Qb), sao=self.sao,
                                            threshold_schwarz=self.threshold_schwarz,
                                            strict_schwarz=self.strict_schwarz, verbose=False))
            tm['exchange_setup'] = timer() - t0
            self._print('Exact exchange (RI-K, ' + str(self.auxbasis_exchange) + ', host): '
                        + str(sum(x.naux for x in xk)) + ' auxiliary functions in ' + str(nsub) + ' subsystems, '
                        + format(sum(float(x.exchange.memory_gb) for x in xk), '.2f') + ' GB of three-center rows, '
                        + format(tm['exchange_setup'], '.2f') + ' s.')

        # ---- starting density (host, as on the CPU)
        t0 = timer()
        if self.dmats_guess is not None:
            D_blk = [np.array(D, dtype=np.float64) for D in self.dmats_guess]
        else:
            D_blk = EH.atomic_guess_blocks(mol, basis, b0)
        tm['guess'] = timer() - t0

        # ---- grid (on the device), partition (host), pruning with the starting density (device)
        grids, generated = self._make_grid(self.mol)
        t0 = timer()
        basis_grid = _basis_with_cutoff(basis, self.ao_cutoff)

        def build(g):
            return build_xc_plan(basis_grid, np.ascontiguousarray(g.coords, dtype=np.float64),
                                 np.ascontiguousarray(g.weights, dtype=np.float64), ncores=ncores)
        plan = build(grids)
        sgrid = embg.SubsystemGridGPU(plan, sh_sub)
        if generated and self.prune_grids:
            # the points where the starting density times the weight is below 1e-11 are dropped from the plan
            # as it is (no second partition of the grid; see eval_xc_emb_cupy.compact_plan)
            rho = cp.asnumpy(embg.subsystem_density_cupy(sgrid, sgrid.pack(D_blk)))
            keep_plan = np.abs(rho * plan.weights) >= 1e-11
            ndel = int(keep_plan.shape[0] - np.count_nonzero(keep_plan))
            if ndel > 0:
                keep = sgrid.compact(keep_plan)
                if hasattr(grids, 'prune_by_mask'):
                    grids.prune_by_mask(keep)
                else:
                    grids.coords = np.ascontiguousarray(np.asarray(grids.coords)[keep])
                    grids.weights = np.ascontiguousarray(np.asarray(grids.weights)[keep])
            del rho
            self._print('Grid: ' + str(plan.ngrids) + ' points (' + str(ndel)
                        + ' dropped where the starting density is negligible).')
        else:
            self._print('Grid: ' + str(plan.ngrids) + ' points.')
        self.grids = grids
        self._print(sgrid.describe())
        sync()
        tm['xc_plan'] = timer() - t0

        # ---- linear algebra of the blocks on the device, batched over subsystems of the same size
        t0 = timer()
        spaces = EHG.BlockSpacesGPU(_BlockSpaces(basis, b0, S_blk, [n // 2 for n in nel], self.sao), sgrid.sub_ptr)
        size = int(sgrid.size)
        D_flat = cp.asarray(sgrid.pack(D_blk))
        Dw = spaces.density_to_work(spaces.gather(D_flat))
        if not self.isDF:
            # four-center integrals (host) work on matrices of the whole basis
            flat_idx_h = np.concatenate(
                [(np.arange(b0[I], b0[I + 1])[:, None] * nao + np.arange(b0[I], b0[I + 1])[None, :]).ravel()
                 for I in range(nsub)])
        sync()
        tm['setup_linear_algebra'] = timer() - t0
        EHG.release_reserved_memory()              # the stacks of the kernels of the setup

        rho_xc = float(self.rho_cutoff if self.rho_cutoff_xc is None else self.rho_cutoff_xc)
        diis = EHG.DIISGPU(self.diis_space)
        E_old = None
        self.converged = False
        self.scf_energies = []
        J_flat = None
        K_flat = None
        D_last = None
        factors = None
        Ex = 0.0
        self.xc_timings = {}
        self._print('\n cycle        total energy / Ha          change      |FDS-SDF|      time / s')
        for it in range(1, int(self.max_cycles) + 1):
            t_it = timer()
            # ---- Coulomb matrices of all subsystems (potential of the total density)
            t0 = timer()
            if self.isDF:
                gamma = df.gamma(dfplan, D_flat)
                try:
                    coeff = df.solve(gamma)
                except FitNotConverged as error:
                    df = self._dense_fit_instead(df, EHG.DensityFitGPU, error)
                    coeff = df.solve(gamma)
                J_flat = df.J(dfplan, coeff)
                EJ = df.energy(gamma, coeff)
            else:
                # four-center integrals on the host, updated with the change of the density; with a hybrid
                # functional the same pass gives the exchange within the subsystems
                Dh = cp.asnumpy(D_flat)
                D_host = np.zeros((nao, nao))
                np.put(D_host, flat_idx_h, Dh if J_flat is None else Dh - D_last)
                if exx != 0.0:
                    dJ, dK = fc.JK(D_host)
                    dKf = cp.asarray(np.take(dK, flat_idx_h))
                    K_flat = dKf if K_flat is None else K_flat + dKf
                else:
                    dJ = fc.J(D_host)
                dJf = cp.asarray(np.take(dJ, flat_idx_h))
                J_flat = dJf if J_flat is None else J_flat + dJf
                D_last = Dh
                EJ = 0.5 * EHG.inner_product(D_flat, J_flat)
            sync()
            tm['coulomb'] = tm.get('coulomb', 0.0) + timer() - t0
            if exx != 0.0:
                t0 = timer()
                if self.isDF:
                    if factors is None:
                        factors = [EH.density_factor(D) for D in sgrid.unpack(cp.asnumpy(D_flat))]
                    K_flat = cp.asarray(sgrid.pack([xk[I].K(factors[I]) for I in range(nsub)]))
                Ex = -0.25 * exx * EHG.inner_product(D_flat, K_flat)
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            # ---- exchange-correlation and non-additive terms of all subsystems
            t0 = timer()
            en, V_flat = embg.eval_subsystems_cupy(sgrid, D_flat, funcs, rho_sub=self.rho_cutoff, rho_xc=rho_xc,
                                                   timings=self.xc_timings)
            sync()
            tm['xc'] = tm.get('xc', 0.0) + timer() - t0
            t0 = timer()
            E1 = EHG.inner_product(D_flat, H_flat)
            E = E1 + Enn + EJ + en['Exc'] + Ex + en['T_nadd']
            self.scf_energies.append(E)
            G_flat = H_flat + J_flat + V_flat
            if exx != 0.0:
                G_flat -= 0.5 * exx * K_flat
            F = spaces.work(spaces.gather(G_flat))
            err = spaces.diis_error(F, Dw)
            enorm = float(np.sqrt(sum(EHG.inner_product(e, e) for e in err)))
            dE = 0.0 if E_old is None else E - E_old
            self.niter = it
            if E_old is not None and abs(dE) < self.conv_crit and enorm < np.sqrt(10.0 * self.conv_crit):
                self.converged = True
            if not self.converged and it < int(self.max_cycles):
                Fx = diis.extrapolate(spaces.flatten(F), spaces.flatten(err))
                eps, C, Dw = spaces.diagonalize(spaces.unflatten(Fx))
                D_flat = spaces.scatter(spaces.density_to_cao(Dw), size)
                if exx != 0.0 and self.isDF:
                    factors = spaces.density_factors(C)
            sync()
            tm['diag'] = tm.get('diag', 0.0) + timer() - t0
            self._print(' %4d   %24.12f   %12.3e   %10.3e   %10.2f' % (it, E, dE, enorm, timer() - t_it))
            E_old = E
            if self.converged:
                break
        if self.converged:
            self._print(' converged after ' + str(self.niter) + ' cycles.')
        else:
            self._print(' NOT converged after ' + str(self.niter) + ' cycles.')
        eps, C, _ = spaces.diagonalize(F)
        self.Total_energy = E
        D_host = cp.asnumpy(D_flat)
        self.dmats = [np.array(D) for D in sgrid.unpack(D_host)]
        self.mo_energies = spaces.per_subsystem(eps)
        self.mo_coefficients = spaces.per_subsystem(C)
        Ekin = EHG.inner_product(D_flat, T_flat)
        self.energies = {'total': E, 'kinetic': Ekin, 'nuclear_attraction_and_ecp': E1 - Ekin,
                         'nuclear_repulsion': Enn, 'coulomb': EJ, 'xc': en['Exc'],
                         'kinetic_nonadditive': en['T_nadd'], 'electrons': en['nelec'],
                         'electrons_of_subsystems': en['subsystems'][:, 0].copy()}
        if 'Exc_nadd' in en:
            self.energies['xc_nonadditive'] = en['Exc_nadd']
            self.energies['xc_subsystems'] = en['E_sub']
        if exx != 0.0:
            K_host = cp.asnumpy(K_flat)
            self.energies['exact_exchange'] = Ex
            self.energies['exact_exchange_of_subsystems'] = -0.25 * exx * np.array(
                [float(np.sum(D * K)) for D, K in zip(sgrid.unpack(D_host), sgrid.unpack(K_host))])
        # the device memory of the run (chunk tables, stored three-center integrals, factor of the metric)
        # is not kept; the Harris step needs the fit when it evaluates everything anew
        sgrid.release()
        direct = self.harris_step and self.harris_direct and self.isDF
        if self.isDF and (direct or not self.harris_step):
            df.release()
        if direct:
            self._converged_state = {
                'mol': mol, 'basis': basis, 'b0': b0, 'shell_groups': sh_sub, 'sgrid': sgrid, 'D_flat': D_flat,
                'S_flat': S_1e, 'H_flat': H_flat, 'J_flat': J_flat, 'coeff': coeff, 'E_fixed': E1 + Enn + EJ,
                'coefficients': spaces.per_subsystem(spaces.orbitals_to_cao(C)),
                'nocc': np.array(nel, dtype=np.int64) // 2}
        return E

    # ------------------------------------------------------------------------------------
    def _scf_supermolecular_gpu(self):
        """:meth:`_scf_supermolecular` on the GPU: the one-electron matrices (host, as on the CPU) and the
        orthogonalizer are uploaded once; the Coulomb fit, the grid terms of every subsystem (one active
        density in the background of the others, :func:`pyfock.Integrals.eval_xc_emb_cupy.eval_embedded_cupy`),
        DIIS and the diagonalizations run on the device."""
        import cupy as cp
        from . import Embedding_Helper_cupy as EHG
        from .Integrals import eval_xc_emb_cupy as embg
        tm = self.timings
        ncores = int(self.ncores)
        funcs = self.funcs
        nsub = self.nsub
        mol, basis = self.mol, self.basis
        stream = cp.cuda.get_current_stream()
        if getattr(basis, 'has_ecp', False):
            raise NotImplementedError('Effective core potentials are not supported with the supermolecular '
                                      'basis expansion.')
        nao = int(basis.bfs_nao)
        Zall = np.asarray(mol.Zcharges, dtype=np.int64)
        nel = []
        for I, atoms in enumerate(self.subsystems):
            n = int(Zall[atoms].sum()) - self.charges[I]
            if n <= 0 or n % 2 != 0:
                raise ValueError('Subsystem ' + str(I) + ' has ' + str(n) + ' electrons: only closed-shell '
                                 'subsystems are supported (see the charges argument).')
            nel.append(n)
        if sum(nel) != int(mol.nelectrons):
            raise ValueError('The subsystem charges give ' + str(sum(nel)) + ' electrons, but the molecule has '
                             + str(int(mol.nelectrons)) + '.')
        self._print('\n' + str(mol.natoms) + ' atoms, ' + str(int(mol.nelectrons)) + ' electrons, ' + str(nao)
                    + ' basis functions for every subsystem.')
        t0 = timer()
        S_h = Integrals.overlap_mat_symm(basis)
        T_h = Integrals.kin_mat_symm(basis)
        sqrt_diag = EH.schwarz_factors(basis) if (self.isDF or self.strict_schwarz) else None
        V_h = Integrals.nuc_mat_symm(basis, mol, None, sqrt_diag if self.strict_schwarz else None)
        H = cp.asarray(T_h + V_h)
        T = cp.asarray(T_h)
        space = EHG.OrbitalSpaceGPU(basis, S_h, sao=self.sao)
        Enn = EH.nuclear_repulsion(mol)
        stream.synchronize()
        tm['one_electron'] = timer() - t0
        t0 = timer()
        if self.isDF:
            if self.auxbasis is None:
                self.auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
            df = EHG.DensityFitGPU(self.auxbasis, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                                   strict_schwarz=self.strict_schwarz, multipole_options=self.multipole_options,
                                   max_memory_ints3c2e=self.max_memory_ints3c2e, verbose=self.verbose)
            dfplan = df.make_plan(basis, sqrt_diag, verbose=self.verbose)
            self._df = df
            self._dfplan_all = dfplan         # all pairs of functions: what the Harris step needs
        else:
            fc = EH.FourCenterCoulomb(basis, None, threshold=self.threshold_4c2e, rys=self.rys, verbose=self.verbose)
        stream.synchronize()
        tm['coulomb_setup'] = timer() - t0
        exx = funcs.exx
        xk = None
        if exx != 0.0 and self.isDF:
            t0 = timer()
            species_all = {str(sp) for sp in mol.basisSpecies}
            aux_k = EH.submolecule(mol, range(int(mol.natoms)), 0,
                                   EH.basis_text(species_all, str(self.auxbasis_exchange))).basis
            self._print('Exact exchange of the subsystems (host): ' + str(self.auxbasis_exchange) + '.')
            xk = EH.FittedExchange(basis, aux_k, sqrt_diag, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                                   strict_schwarz=self.strict_schwarz, verbose=self.verbose)
            tm['exchange_setup'] = timer() - t0
        t0 = timer()
        if self.dmats_guess is not None:
            D_h = [np.array(Dg, dtype=np.float64) for Dg in self.dmats_guess]
        else:
            D0 = EH.atomic_guess(mol, basis)
            bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
            D_h = []
            for atoms in self.subsystems:
                mask = np.isin(bf_atoms, atoms)
                D_h.append(np.where(mask[:, None] & mask[None, :], D0, 0.0))
        D = [cp.asarray(Di) for Di in D_h]
        Dw = [space.density_to_work(Di) for Di in D]
        tm['guess'] = timer() - t0
        grids, generated = self._make_grid(mol)
        t0 = timer()

        def build(g):
            return build_xc_plan(basis, np.ascontiguousarray(g.coords, dtype=np.float64),
                                 np.ascontiguousarray(g.weights, dtype=np.float64), ncores=ncores)
        plan = build(grids)
        if generated and self.prune_grids:
            rho0 = cp.asnumpy(embg.density_on_grid_cupy(plan, sum(D), 1)[0])
            plan = self._prune(grids, plan, rho0, build)
        else:
            self._print('Grid: ' + str(plan.ngrids) + ' points.')
        self.grids = grids
        self._print(plan.describe())
        stream.synchronize()
        tm['xc_plan'] = timer() - t0

        diis = EHG.DIISGPU(self.diis_space)
        E_old = None
        self.converged = False
        self.scf_energies = []
        J = None
        K = [None] * nsub
        factors = [None] * nsub
        D_last = None
        Ex = 0.0
        self._print('\n cycle        total energy / Ha          change      |FDS-SDF|      time / s')
        for it in range(1, int(self.max_cycles) + 1):
            t_it = timer()
            t0 = timer()
            Dtot = sum(D)
            if self.isDF:
                gamma = df.gamma(dfplan, Dtot)
                coeff = df.solve(gamma)
                J = df.J(dfplan, coeff)
                EJ = 0.5 * EHG.inner_product(gamma, coeff)
            elif exx != 0.0:
                # one four-center pass per subsystem (host): its exchange matrix, and the Coulomb matrices add up
                dJ = 0.0
                for I in range(nsub):
                    dD = cp.asnumpy(D[I] if D_last is None else D[I] - D_last[I])
                    dJ_I, dK_I = fc.JK(dD)
                    K[I] = cp.asarray(dK_I) if K[I] is None else K[I] + cp.asarray(dK_I)
                    dJ = dJ + dJ_I
                J = cp.asarray(dJ) if J is None else J + cp.asarray(dJ)
                D_last = [Di.copy() for Di in D]
                EJ = 0.5 * EHG.inner_product(Dtot, J)
            else:
                J = cp.asarray(fc.J(cp.asnumpy(Dtot))) if J is None else J + cp.asarray(fc.J(cp.asnumpy(Dtot - D_last)))
                D_last = Dtot
                EJ = 0.5 * EHG.inner_product(Dtot, J)
            stream.synchronize()
            tm['coulomb'] = tm.get('coulomb', 0.0) + timer() - t0
            if exx != 0.0:
                t0 = timer()
                if self.isDF:
                    K = [cp.asarray(xk.K(factors[I] if factors[I] is not None else EH.density_factor(cp.asnumpy(D[I]))))
                         for I in range(nsub)]
                Ex_sub = [-0.25 * exx * EHG.inner_product(D[I], K[I]) for I in range(nsub)]
                Ex = float(sum(Ex_sub))
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            t0 = timer()
            dens = [embg.density_on_grid_cupy(plan, Di, funcs.nd) for Di in D]
            rho_t = sum(d[0] for d in dens)
            grad_t = sum(d[1] for d in dens)
            Exc = 0.0
            T_act = 0.0
            F = []
            for I in range(nsub):
                bg = embg.make_background_cupy(funcs, rho_t - dens[I][0], grad_t - dens[I][1])
                en, Vxc = embg.eval_embedded_cupy(plan, D[I], funcs, bg)
                if exx != 0.0:
                    Vxc = Vxc - 0.5 * exx * K[I]
                F.append(space.work(H + J + Vxc))
                T_act += en['T_act']
                if funcs.same_xc:
                    Exc = en['Exc_tot']
                else:
                    Exc += en['E_sub'] - en['Exc_act']
                    Exc_tot = en['Exc_tot']
            if not funcs.same_xc:
                Exc += Exc_tot
            T_nadd = (en['T_tot'] - T_act) if funcs.nk > 0 else 0.0
            del dens, rho_t, grad_t
            stream.synchronize()
            tm['xc'] = tm.get('xc', 0.0) + timer() - t0
            t0 = timer()
            E1 = EHG.inner_product(Dtot, H)
            E = E1 + Enn + EJ + Exc + Ex + T_nadd
            self.scf_energies.append(E)
            err = [space.diis_error(F[I], Dw[I]) for I in range(nsub)]
            enorm = float(np.sqrt(sum(EHG.inner_product(e, e) for e in err)))
            dE = 0.0 if E_old is None else E - E_old
            self.niter = it
            if E_old is not None and abs(dE) < self.conv_crit and enorm < np.sqrt(10.0 * self.conv_crit):
                self.converged = True
            if not self.converged and it < int(self.max_cycles):
                Fx = diis.extrapolate(cp.stack(F), cp.stack(err)).reshape(nsub, space.n, space.n)
                for I in range(nsub):
                    e_I, C_I, Dw[I] = space.diagonalize(Fx[I], nel[I] // 2)
                    D[I] = space.density_to_cao(Dw[I])
                    if exx != 0.0 and self.isDF:
                        factors[I] = cp.asnumpy(space.density_factor(C_I, nel[I] // 2))
            stream.synchronize()
            tm['diag'] = tm.get('diag', 0.0) + timer() - t0
            self._print(' %4d   %24.12f   %12.3e   %10.3e   %10.2f' % (it, E, dE, enorm, timer() - t_it))
            E_old = E
            if self.converged:
                break
        if self.converged:
            self._print(' converged after ' + str(self.niter) + ' cycles.')
        else:
            self._print(' NOT converged after ' + str(self.niter) + ' cycles.')
        eps, C = [], []
        for I in range(nsub):
            e_I, C_I, _ = space.diagonalize(F[I], nel[I] // 2)
            eps.append(cp.asnumpy(e_I))
            C.append(cp.asnumpy(C_I))
        self.Total_energy = E
        self.dmats = [cp.asnumpy(Di) for Di in D]
        self.mo_energies = eps
        self.mo_coefficients = C
        Ekin = EHG.inner_product(Dtot, T)
        self.energies = {'total': E, 'kinetic': Ekin, 'nuclear_attraction_and_ecp': E1 - Ekin,
                         'nuclear_repulsion': Enn, 'coulomb': EJ, 'xc': Exc, 'kinetic_nonadditive': T_nadd}
        if exx != 0.0:
            self.energies['exact_exchange'] = Ex
            self.energies['exact_exchange_of_subsystems'] = np.array(Ex_sub)
        if self.isDF and not self.harris_step:
            df.release()
            self._dfplan_all = None
        return E

    # ------------------------------------------------------------------------------------
    def total_density_matrix(self):
        """
        Density matrix of the whole system in the basis of the whole system (``basis``), i.e. the
        sum of the subsystem density matrices (block-diagonal in the monomolecular expansion). It
        can be used like the density matrix of a Kohn-Sham calculation, e.g. as the frozen density
        of the environment in :class:`pyfock.FDE` (``env_dmat``).
        """
        if self.dmats is None:
            raise RuntimeError('Run scf() first.')
        nao = int(self.basis.bfs_nao)
        if self.basis_expansion == 'supermolecular':
            return sum(self.dmats)
        D = np.zeros((nao, nao))
        for idx, Di in zip(self.bfs_of_subsystem, self.dmats):
            D[np.ix_(idx, idx)] = Di
        return D

    def _print_summary(self):
        en = self.energies
        label_w = 44
        self._print('\n' + '-' * 70)
        self._print('Energies (Hartree)')
        self._print('-' * 70)
        rows = [('Kinetic energy (all subsystems)', en['kinetic']),
                ('Electron-nuclear attraction', en['nuclear_attraction_and_ecp']),
                ('Nuclear repulsion', en['nuclear_repulsion']), ('Coulomb energy', en['coulomb'])]
        if 'xc_nonadditive' in en:
            rows += [('Exchange-correlation, subsystems', en['xc_subsystems']),
                     ('Non-additive exchange-correlation', en['xc_nonadditive'])]
        else:
            rows.append(('Exchange-correlation (total density)', en['xc']))
        if 'exact_exchange' in en:
            rows.append(('Exact exchange, subsystems', en['exact_exchange']))
        rows.append(('Non-additive kinetic energy', en['kinetic_nonadditive']))
        for name, value in rows:
            self._print(f'{name:<{label_w}}{value:>22.10f}')
        self._print('-' * 70)
        self._print(f"{'Total energy':<{label_w}}{en['total']:>22.10f}")
        self._print('-' * 70)
        if 'harris' in en:
            self._print(f"{'Harris energy of the converged densities':<{label_w}}{en['harris']:>22.10f}")
            self._print(f"{'  minus the total energy above':<{label_w}}{en['harris'] - en['total']:>22.10f}")
            self._print('-' * 70)
        tm = self.timings
        self._print('\n' + '-' * 61)
        self._print('Profiling (wall times in seconds)')
        self._print('-' * 61)
        rows = [('Subsystem layout', 'subsystems'), ('One-electron integrals', 'one_electron'),
                ('Coulomb setup (two-center, plan / shell pairs)', 'coulomb_setup'),
                ('Exact-exchange setup (three-center rows)', 'exchange_setup'), ('Starting densities', 'guess'),
                ('Grid construction', 'grids'), ('Grid partition (XC plan, pruning)', 'xc_plan'),
                ('Coulomb matrices (all cycles)', 'coulomb'), ('XC and non-additive terms (all cycles)', 'xc'),
                ('Exact exchange (all cycles)', 'exchange'),
                ('DIIS and diagonalization (all cycles)', 'diag'),
                ('Harris energy (whole-system Kohn-Sham matrix)', 'harris'), ('Complete calculation', 'total')]
        for name, key in rows:
            if key in tm:
                self._print(f'{name:<48}{tm[key]:>12.2f}')
        if self.isDF and hasattr(self, '_df'):
            d = self._df.timings
            iterative = hasattr(self._df, 'solver_summary')
            self._print('Density fitting: two-center %.2f, %s %.2f, plan %.2f, gamma %.2f, solve %.2f, J %.2f'
                        % (d['metric'], 'preconditioner' if iterative else 'Cholesky', d['cholesky'], d['plans'],
                           d['gamma'], d['solve'], d['J']))
            if iterative:
                self._print(self._df.solver_summary())


@numba.njit(parallel=True, cache=True)
def _eigh_batch(X, F, nocc, eps, C, D):
    """Member ``k`` of a batch: the eigenvalues ``eps[k]`` and orbitals ``C[k] = X_k c`` of
    ``X_k^T F_k X_k`` (``c`` its eigenvectors) and the closed-shell density matrix
    ``D[k] = 2 C_k[:, :nocc] C_k[:, :nocc]^T``; the members in parallel."""
    nmem, nw, m = X.shape
    for k in numba.prange(nmem):
        Xk = X[k]
        Fk = F[k]
        FX = np.zeros((nw, m))
        for i in range(nw):
            for l in range(nw):
                f = Fk[i, l]
                for j in range(m):
                    FX[i, j] += f * Xk[l, j]
        Fo = np.zeros((m, m))
        for l in range(nw):
            for i in range(m):
                x = Xk[l, i]
                for j in range(m):
                    Fo[i, j] += x * FX[l, j]
        e, c = np.linalg.eigh(Fo)
        Ck = C[k]
        for j in range(m):
            eps[k, j] = e[j]
        for i in range(nw):
            for j in range(m):
                Ck[i, j] = 0.0
            for l in range(m):
                x = Xk[i, l]
                for j in range(m):
                    Ck[i, j] += x * c[l, j]
        Dk = D[k]
        for i in range(nw):
            for j in range(nw):
                s = 0.0
                for o in range(nocc):
                    s += Ck[i, o] * Ck[j, o]
                Dk[i, j] = 2.0 * s


class _BlockSpaces:
    """
    Linear algebra of many small subsystem blocks, batched over the subsystems that have the same
    numbers of basis functions and of occupied orbitals (all molecules of a water cluster form one
    batch, so one cycle costs a handful of stacked LAPACK/BLAS calls).

    The matrices of a batch are stacked ``(members, n, n)``; lists over the batches are passed
    around. ``gather``/``scatter`` convert between these stacks and the flat block layout of
    :class:`pyfock.Integrals.eval_xc_emb.SubsystemGrid`.
    """

    def __init__(self, basis, b0, S_blocks, nocc, sao, lindep=1e-7):
        self.sao = bool(sao)
        nsub = len(S_blocks)
        self.nsub = nsub
        if self.sao:
            import scipy.linalg
            l = np.asarray(basis.shells, dtype=np.int64) - 1
            sh_first = np.asarray(basis.shell_bfs_offset, dtype=np.int64)
            T_l = {}
            T_blocks = {}                      # C and C^+ of a block, by the angular momenta of its shells
        keys = {}
        data = []
        for I in range(nsub):
            S = np.asarray(S_blocks[I])
            if self.sao:
                a, b = int(b0[I]), int(b0[I + 1])
                k0 = int(np.searchsorted(sh_first, a))
                k1 = int(np.searchsorted(sh_first, b))
                # C of the block: the T_l of its shells on the diagonal (the rows and columns of
                # basis.cart2sph_basis() of the block, without that matrix of the whole basis)
                ls_blk = tuple(int(x) for x in l[k0:k1])
                if ls_blk not in T_blocks:
                    for lk in set(ls_blk):
                        if lk not in T_l:
                            T_l[lk] = np.asarray(Basis.cart2sph(lk), dtype=np.float64)
                    Tb = np.ascontiguousarray(scipy.linalg.block_diag(*[T_l[lk] for lk in ls_blk]))
                    T_blocks[ls_blk] = (Tb, np.linalg.pinv(Tb))
                T, P = T_blocks[ls_blk]        # P: C^+ of the block (not the projector C^+ C of Basis)
                Sw = T @ S @ T.T
            else:
                T = None
                P = None
                Sw = S
            w, v = np.linalg.eigh(Sw)
            keep = w > lindep
            X = v[:, keep] / np.sqrt(w[keep])
            data.append((S, Sw, X, T, P))
            keys.setdefault((S.shape[0], Sw.shape[0], X.shape[1], int(nocc[I])), []).append(I)
        self.groups = []
        for (nc, nw, m, no), members in keys.items():
            g = {'members': np.asarray(members, dtype=np.int64), 'nc': nc, 'nw': nw, 'm': m, 'nocc': no,
                 'S': np.stack([data[I][1] for I in members]), 'X': np.stack([data[I][2] for I in members])}
            if self.sao:
                g['T'] = np.stack([data[I][3] for I in members])
                g['P'] = np.stack([data[I][4] for I in members])
            self.groups.append(g)
        self._idx = None

    def _indices(self, ptr):
        if self._idx is None:
            self._idx = [(ptr[g['members']][:, None] + np.arange(g['nc'] * g['nc'])[None, :]) for g in self.groups]
        return self._idx

    def gather(self, flat, ptr):
        """Flat CAO blocks -> list of stacks ``(members, nc, nc)``."""
        return [flat[idx].reshape(-1, g['nc'], g['nc']) for g, idx in zip(self.groups, self._indices(ptr))]

    def scatter(self, stacks, ptr, size):
        flat = np.empty(size)
        for g, idx, A in zip(self.groups, self._indices(ptr), stacks):
            flat[idx] = A.reshape(-1, g['nc'] * g['nc'])
        return flat

    def work(self, stacks):
        """Operator matrices, CAO -> working representation: ``T A T^T`` per block in SAO mode (``T``: the
        rows of ``basis.cart2sph_basis()`` of the block)."""
        if not self.sao:
            return stacks
        return [np.matmul(np.matmul(g['T'], A), g['T'].transpose(0, 2, 1)) for g, A in zip(self.groups, stacks)]

    def density_to_work(self, stacks):
        """Density matrices, CAO -> working representation: ``P^T D P`` per block in SAO mode (``P =
        pinv(T)``), the inverse of :meth:`density_to_cao`."""
        if not self.sao:
            return stacks
        return [np.matmul(np.matmul(g['P'].transpose(0, 2, 1), A), g['P']) for g, A in zip(self.groups, stacks)]

    def density_to_cao(self, stacks):
        """Density matrices, working -> CAO representation: ``T^T D T`` per block in SAO mode (keeps ``tr(D A)``
        with the operators of :meth:`work`; not the inverse of :meth:`work`)."""
        if not self.sao:
            return stacks
        return [np.matmul(np.matmul(g['T'].transpose(0, 2, 1), A), g['T']) for g, A in zip(self.groups, stacks)]

    def diis_error(self, F, D):
        out = []
        for g, Fg, Dg in zip(self.groups, F, D):
            FDS = np.matmul(np.matmul(Fg, Dg), g['S'])
            Xt = g['X'].transpose(0, 2, 1)
            out.append(np.matmul(np.matmul(Xt, FDS - FDS.transpose(0, 2, 1)), g['X']))
        return out

    def diagonalize(self, F):
        """Orbital energies, coefficients and closed-shell density matrices (working representation);
        with several threads the members of a batch are diagonalized in parallel."""
        eps, C, D = [], [], []
        for g, Fg in zip(self.groups, F):
            if numba.get_num_threads() == 1:
                Fo = np.matmul(np.matmul(g['X'].transpose(0, 2, 1), Fg), g['X'])
                e, c = np.linalg.eigh(Fo)
                Cg = np.matmul(g['X'], c)
                Co = Cg[:, :, :g['nocc']]
                eps.append(e)
                C.append(Cg)
                D.append(2.0 * np.matmul(Co, Co.transpose(0, 2, 1)))
                continue
            X = np.ascontiguousarray(g['X'])
            nmem, nw, m = X.shape
            e = np.empty((nmem, m))
            Cg = np.empty((nmem, nw, m))
            Dg = np.empty((nmem, nw, nw))
            _eigh_batch(X, np.ascontiguousarray(Fg, dtype=np.float64), int(g['nocc']), e, Cg, Dg)
            eps.append(e)
            C.append(Cg)
            D.append(Dg)
        return eps, C, D

    def density_factors(self, C):
        """Per subsystem: ``L`` (CAO, one column per occupied orbital) with ``L L^T`` the closed-shell
        density matrix of the orbitals ``C`` (list over the batches, working representation)."""
        out = [None] * self.nsub
        for g, Cg in zip(self.groups, C):
            L = np.sqrt(2.0) * Cg[:, :, :g['nocc']]
            if self.sao:
                L = np.matmul(g['T'].transpose(0, 2, 1), L)
            for k, I in enumerate(g['members']):
                out[int(I)] = np.ascontiguousarray(L[k])
        return out

    def flatten(self, stacks):
        return np.concatenate([A.ravel() for A in stacks])

    def unflatten(self, flat):
        out = []
        o = 0
        for g, shape in zip(self.groups, self._shapes(flat)):
            n = int(np.prod(shape))
            out.append(flat[o:o + n].reshape(shape))
            o += n
        return out

    def _shapes(self, flat):
        return [(len(g['members']), g['nw'], g['nw']) for g in self.groups]

    def per_subsystem(self, stacks):
        """List over the batches -> list over the subsystems."""
        out = [None] * self.nsub
        for g, A in zip(self.groups, stacks):
            for k, I in enumerate(g['members']):
                out[int(I)] = np.array(A[k])
        return out
