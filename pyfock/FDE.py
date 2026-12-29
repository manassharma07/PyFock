# FDE.py
# Author: Manas Sharma (manassharma07@live.com)
# This is a part of CrysX (https://bragitoff.com/crysx)
"""
Frozen-density embedding (FDE) with optional freeze-and-thaw cycles.

The system is split into an *active* subsystem A and an *environment* B whose densities add up
to the total density, ``rho = rho_A + rho_B``. The energy is

    E[rho_A, rho_B] = T_s[rho_A] + T_s[rho_B] + V_ne[rho] + E_nn + J[rho]
                      + E_xc[rho_A] + E_xc[rho_B] + E_xc^nadd[rho_A, rho_B] + T_s^nadd[rho_A, rho_B],

with the non-additive terms ``F^nadd = F[rho_A + rho_B] - F[rho_A] - F[rho_B]`` evaluated with an
LDA/GGA exchange-correlation functional and an approximate kinetic-energy functional
(:mod:`pyfock.XC.kinetic`). ``E_xc[rho_A]`` and ``E_xc[rho_B]`` may be meta-GGAs or global hybrids;
the exact exchange of a hybrid is that of the subsystem's own orbitals. Minimizing the energy with
respect to the orbitals of A at fixed ``rho_B``
gives Kohn-Sham equations with a constrained electron density, i.e. the Kohn-Sham matrix of the
isolated subsystem plus the matrix of the embedding potential

    v_emb^A = v_nuc^B + v_J[rho_B] + (v_xc[rho] - v_xc[rho_A]) + (v_T[rho] - v_T[rho_A]).

:class:`FDE` solves them for the active subsystem in the frozen density of the environment and,
with ``fat_cycles > 0``, alternates the roles of the two subsystems until the energy is stationary
(freeze-and-thaw). The embedding potential of the active subsystem is stored at the end as a
matrix in its basis, for wave-function-in-DFT calculations with other programs.

How the terms are computed (see docs/developers/fde_sdft.md):

* Coulomb: density fitting with DF_algo=12 (:class:`pyfock.Embedding_Helper.DensityFit`): the
  total density is fitted in the auxiliary basis of the whole system, the three-center integrals
  of every subsystem's orbital pairs with all auxiliary functions are shell-blocked in the near
  field and multipole-expanded in the far field. With ``isDF = False`` the Coulomb matrices come
  from four-center integrals evaluated on the fly.
* Exchange-correlation and non-additive terms: one grid for the whole system; the density of the
  frozen subsystem is kept on the grid, and every SCF iteration of the active subsystem is a
  single pass of the XC_algo=3 kernel over the leaves its basis functions reach
  (:func:`pyfock.Integrals.eval_xc_emb.eval_embedded`).
* Exact exchange of a hybrid subsystem: density fitting with the orbital pairs and the auxiliary
  functions of that subsystem (:class:`pyfock.Embedding_Helper.FittedExchange`), or from the
  four-center integrals of the Coulomb term with ``isDF = False``.
* Basis: the *monomolecular* expansion (default) gives every subsystem the basis functions of its
  own atoms; the *supermolecular* expansion gives both subsystems the basis of the whole system.
* Harris step (``harris_step``, off by default): at the end the Kohn-Sham energy functional of the
  whole system is evaluated once on the sum of the two densities, without self-consistency
  (:func:`pyfock.Embedding_Helper.harris_energy`); the result, ``Harris_energy``, is much closer to
  a Kohn-Sham calculation of the whole system than the embedding energy. The densities and the
  embedding potential are not changed.

Only closed-shell subsystems are supported. With ``use_gpu=True`` the grid terms, the density-fitted
Coulomb term, the diagonalizations and DIIS run on the GPU (CuPy and Numba CUDA,
:mod:`pyfock.Integrals.eval_xc_emb_cupy`, :mod:`pyfock.Embedding_Helper_cupy`), with the densities and
Kohn-Sham matrices kept on the device across the freeze-and-thaw cycles; the one-electron integrals, the
exact exchange of a hybrid subsystem and the four-center Coulomb term (``isDF = False``) stay on the host.
"""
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
from . import Embedding_Helper as EH

__all__ = ['FDE']


class _Subsystem:
    """Data of one subsystem during an embedding calculation."""

    def __init__(self, name, atoms):
        self.name = name
        self.atoms = [int(i) for i in atoms]
        self.D = None            # density matrix, CAO
        self.Dw = None           # density matrix, working representation
        self.gamma = None        # (rho|P) of the density on the auxiliary basis
        self.J_own = None        # four-center mode: Coulomb matrix of the own density
        self.K_own = None        # four-center mode: exchange matrix of the own density (hybrids)
        self.factor = None       # L with D = L L^T from the occupied orbitals (CAO), for RI-K
        self.xk = None           # density-fitted exact exchange (hybrids)
        self.Ex = None           # exact-exchange energy of the current density
        self.eps = None
        self.C = None
        self.niter = 0
        self.converged = False


class FDE:
    """
    Frozen-density embedding of an active subsystem in an environment, with optional
    freeze-and-thaw cycles.

    Parameters
    ----------
    mol : Mol
        The whole system (active subsystem and environment).
    basis : Basis
        Orbital basis of the whole system.
    active_atoms : sequence of int
        Indices (starting at 0) of the atoms of ``mol`` that form the active subsystem; all
        other atoms form the environment.
    auxbasis : Basis, optional
        Auxiliary basis of the whole system for density fitting (default: def2-universal-jfit).
    xc : str, int or list, optional
        Exchange-correlation functional of the subsystems (default ``'PBE'``): LDA, GGA,
        meta-GGA or global hybrid (``'B3LYP'``, ``'B3LYP5'``, ``'PBE0'``), natively implemented.
    kedf : str, int, list or None, optional
        Kinetic-energy functional of the non-additive kinetic term (default ``'LC94'``, also
        known as PW91k; see :mod:`pyfock.XC.kinetic` for the list). ``None`` switches the term
        off (purely electrostatic plus exchange-correlation embedding).
    xc_nadd : str, int or list, optional
        Functional of the non-additive exchange-correlation term (LDA or GGA). Default: ``xc``
        itself; PBE when ``xc`` is a meta-GGA; the GGA a hybrid is built on (BLYP for B3LYP, PBE
        for PBE0).
    conv_crit : float, optional
        Convergence criterion of every SCF in Hartree (energy change between two iterations).
    gridsLevel : int, optional
        Level of the integration grid (as in :class:`pyfock.DFT`).
    ncores : int, optional
        Number of threads.
    charge_active : int, optional
        Charge of the active subsystem; the environment carries the rest of ``mol.charge``.
    basis_expansion : {'monomolecular', 'supermolecular'}, optional
        Basis functions of each subsystem: those of its own atoms (default) or those of all atoms.
    xc_env : str, int or list, optional
        Exchange-correlation functional of the environment when it is to differ from ``xc``, which
        is then the functional of the active subsystem (e.g. ``xc='PBE0', xc_env='PBE'``).
    use_gpu : bool, optional
        Run on the GPU (see the attribute ``use_gpu`` and docs/developers/fde_sdft.md, section 8).

    Examples
    --------
    >>> mol = Mol(coordfile='solute_in_water.xyz')
    >>> basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    >>> fde = FDE(mol, basis, active_atoms=range(12), xc='PBE', kedf='LC94')
    >>> fde.fat_cycles = 2
    >>> energy, dmat_active = fde.scf()
    """

    def __init__(self, mol, basis, active_atoms, auxbasis=None, xc=None, kedf='LC94', xc_nadd=None,
                 conv_crit=1e-7, gridsLevel=3, ncores=1, charge_active=0, basis_expansion='monomolecular',
                 xc_env=None, use_gpu=False):
        self.mol = mol
        """ The whole system. """
        self.basis = basis
        """ Orbital basis of the whole system. """
        natoms = int(mol.natoms)
        active = sorted({int(i) for i in active_atoms})
        if not active or active[0] < 0 or active[-1] >= natoms:
            raise ValueError('active_atoms must be a non-empty list of atom indices between 0 and natoms - 1.')
        if len(active) == natoms:
            raise ValueError('The environment is empty: at least one atom must not be in active_atoms.')
        self.active_atoms = active
        """ Atom indices of the active subsystem. """
        self.env_atoms = [i for i in range(natoms) if i not in set(active)]
        """ Atom indices of the environment. """
        self.charge_active = int(charge_active)
        """ Charge of the active subsystem (positive: fewer electrons). The environment holds the remaining
        electrons of `mol` (`mol.nelectrons`); its charge is available as `charge_env` after `scf()`. """
        self.charge_env = None
        """ Charge of the environment, set by `scf()`. """
        self.auxbasis = auxbasis
        """ Auxiliary basis of the whole system (density fitting); default def2-universal-jfit. """
        self.xc = 'PBE' if xc is None else xc
        """ Exchange-correlation functional of the subsystems (of the active subsystem when `xc_env` is set):
        LDA, GGA, meta-GGA or a global hybrid (B3LYP, B3LYP5, PBE0). """
        self.xc_env = xc_env
        """ Exchange-correlation functional of the environment (None: `xc`). A hybrid for the active subsystem
        with a GGA for a large environment keeps the exact exchange, whose cost and memory grow steeply with
        the size of a subsystem, to the active subsystem. """
        self.kedf = kedf
        """ Kinetic-energy functional of the non-additive kinetic term (None: no such term). """
        self.xc_nadd = xc_nadd
        """ Functional of the non-additive exchange-correlation term, an LDA or GGA (None: `xc`; PBE for a
        meta-GGA `xc`; for a hybrid `xc` the GGA it is built on, BLYP for B3LYP and PBE for PBE0). """
        self.auxbasis_exchange = 'def2-universal-jkfit'
        """ Name of the auxiliary basis set for the density-fitted exact exchange of a hybrid subsystem
        (`isDF=True`): its functions on the atoms of that subsystem are used. The Coulomb term keeps
        `auxbasis`. """
        self.basis_expansion = str(basis_expansion).lower()
        """ 'monomolecular' (own basis functions) or 'supermolecular' (basis functions of the whole system). """
        if self.basis_expansion not in ('monomolecular', 'supermolecular'):
            raise ValueError("basis_expansion must be 'monomolecular' or 'supermolecular'.")

        self.conv_crit = conv_crit
        """ Convergence criterion of every SCF: the energy changes by less than this between two iterations
        (Hartree) and the norm of the commutator FDS - SDF is below sqrt(10 conv_crit), so that an
        accidentally small energy change does not end the SCF. """
        self.max_itr = 50
        """ Maximum number of iterations of every SCF. """
        self.fat_cycles = 0
        """ Maximum number of freeze-and-thaw cycles. 0 (default): the environment keeps the density of
        its isolated Kohn-Sham calculation and only the active subsystem is relaxed. In every cycle the
        environment is relaxed in the frozen density of the active subsystem and then the active
        subsystem in the new density of the environment. """
        self.fat_conv_crit = 1e-6
        """ Freeze-and-thaw cycles stop when the total energy changes by less than this between two cycles. """
        self.ncores = ncores
        """ Number of threads. """
        self.isDF = True
        """ Density fitting (DF_algo=12) for the Coulomb term. False: four-center integrals, evaluated in
        every iteration (direct). """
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
        """ Memory budget (GB) of the stored near-field three-center integrals of each subsystem
        (see `DFT.max_memory_ints3c2e`). """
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
        self.save_ao_values = False
        """ Keep the basis functions of both subsystems on the grid between the iterations (more memory). """
        self.env_dmat = None
        """ Density matrix of the environment (CAO, in the basis of the environment) to be used as the frozen
        density instead of the one from an isolated Kohn-Sham calculation of the environment. """
        self.active_dmat = None
        """ Starting density matrix of the active subsystem (CAO); default: superposition of atomic densities. """
        self.save_embedding_potential = True
        """ Write the embedding potential of the active subsystem to disk at the end. """
        self.embedding_potential_file = 'embdpot'
        """ Base name of the embedding-potential files: `<name>.npz` (NumPy archive with the matrix in the
        Cartesian and spherical conventions, see `embedding_potential_matrix`) and `<name>` (plain text, spherical
        basis functions in TURBOMOLE's order). """
        self.harris_step = False
        """ At the end, evaluate the Kohn-Sham energy functional of the whole system once on the sum of the two
        subsystem densities (the Harris functional): one Kohn-Sham matrix in the basis of the whole system and
        its occupied eigenvalues, without further self-consistency (`pyfock.Embedding_Helper.harris_energy`).
        The result is `Harris_energy`; `Total_energy`, the densities and the embedding potential are not
        changed. The approximate kinetic-energy functional then acts on this energy only through the
        densities, to second order, so the better these are (freeze-and-thaw cycles), the closer the result
        is to a Kohn-Sham calculation of the whole system. The step needs the integrals between the two
        subsystems once and requires one functional for the whole system (`xc_env` equal to `xc`). """
        self.use_gpu = bool(use_gpu)
        """ Run on the GPU: the grid terms, the density-fitted Coulomb term, the diagonalizations and DIIS on the
        device, the densities and Kohn-Sham matrices kept there across the freeze-and-thaw cycles (see
        docs/developers/fde_sdft.md, section 8). The one-electron integrals, the exact exchange of a hybrid subsystem and
        the four-center Coulomb term (`isDF=False`) are evaluated on the host. """
        self.verbose = True
        """ Print the progress of the calculation. """

        # results
        self.Total_energy = None
        """ Total energy of the embedded system (Hartree). """
        self.Harris_energy = None
        """ Harris energy of the final subsystem densities (Hartree), when `harris_step` is set. """
        self.harris = {}
        """ Details of the Harris step: 'functional' (Kohn-Sham energy expression at the sum density),
        'band' (twice the sum of the occupied eigenvalues), 'gap' and 'timings'. """
        self.energies = {}
        """ Energy terms of the last `scf()` call. """
        self.dmat_active = None
        """ Density matrix of the active subsystem (CAO, basis of the active subsystem). """
        self.dmat_env = None
        """ Density matrix of the environment (CAO, basis of the environment). """
        self.mo_energies_active = None
        """ Orbital energies of the active subsystem in the embedding potential (Hartree). """
        self.mo_coefficients_active = None
        """ Orbital coefficients of the active subsystem, one orbital per column (spherical functions when `sao`). """
        self.mol_active = None
        """ `Mol` of the active subsystem (with ghost atoms for the environment in the supermolecular expansion). """
        self.basis_active = None
        """ `Basis` of the active subsystem: the functions the embedding potential matrix refers to. """
        self.mol_env = None
        """ `Mol` of the environment (with ghost atoms for the active part in the supermolecular expansion). """
        self.basis_env = None
        """ `Basis` of the environment. """
        self.embedding_potential = None
        """ Embedding potential matrix of the active subsystem in its Cartesian basis functions. """
        self.embedding_potential_parts = {}
        """ The terms of the embedding potential: 'nuclear', 'coulomb', 'nonadditive' (xc + kinetic). """
        self.converged = False
        """ Whether the last SCF of the active subsystem converged. """
        self.fat_converged = None
        """ Whether the freeze-and-thaw cycles converged (None without cycles). """
        self.fat_energies = []
        """ Total energy after the initial embedding step and after every freeze-and-thaw cycle. """
        self.timings = {}
        """ Wall time in seconds of the parts of the calculation. """

    # ------------------------------------------------------------------------------------
    def _print(self, *args):
        if self.verbose:
            print(*args, flush=True)

    # ---- host/device helpers: the same code runs on NumPy arrays (CPU) or CuPy arrays (use_gpu)
    def _dev(self, a):
        """An array on the device of the run (CuPy with `use_gpu`, else unchanged)."""
        if not self.use_gpu or a is None or np.isscalar(a):
            return a
        import cupy as cp
        return cp.asarray(a)

    def _host(self, a):
        """A host (NumPy) copy of an array of the run."""
        if a is None or np.isscalar(a) or isinstance(a, np.ndarray):
            return a
        import cupy as cp
        return cp.asnumpy(a)

    def _tr(self, A, B):
        """``sum(A * B)`` as a Python float (the trace of ``A B`` for symmetric matrices)."""
        if self.use_gpu:
            from .Embedding_Helper_cupy import inner_product
            return inner_product(A, B)
        return float(np.sum(A * B))

    def _vdot(self, a, b):
        """``a . b`` of two vectors as a Python float (``np.dot`` on the CPU)."""
        if self.use_gpu:
            from .Embedding_Helper_cupy import inner_product
            return inner_product(a, b)
        return float(np.dot(a, b))

    def _norm(self, a):
        if self.use_gpu:
            return float(np.sqrt(self._tr(a, a)))
        return float(np.linalg.norm(a))

    def _density_on_grid(self, plan, D, nd):
        if self.use_gpu:
            from .Integrals import eval_xc_emb_cupy as embg
            return embg.density_on_grid_cupy(plan, D, nd)
        return emb.density_on_grid(plan, D, nd, int(self.ncores))

    def _make_background(self, funcs, rho, grad, weights=None):
        if self.use_gpu:
            from .Integrals import eval_xc_emb_cupy as embg
            return embg.make_background_cupy(funcs, rho, grad, weights)
        return emb.make_background(funcs, rho, grad, weights, int(self.ncores))

    def _eval_embedded(self, plan, D, funcs, bg, pot_sub=True):
        if self.use_gpu:
            from .Integrals import eval_xc_emb_cupy as embg
            return embg.eval_embedded_cupy(plan, D, funcs, bg, pot_sub=pot_sub)
        return emb.eval_embedded(plan, D, funcs, bg, ncores=int(self.ncores), pot_sub=pot_sub)

    def _sync(self):
        if self.use_gpu:
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()

    def _setup(self):
        mol, basis = self.mol, self.basis
        ncores = int(self.ncores)
        tm = self.timings
        # functionals: one for each subsystem, the same non-additive ones for both
        xc_env = self.xc if self.xc_env is None else self.xc_env
        funcs_A = emb.EmbeddingFunctionals(self.xc, self.xc_nadd, self.kedf, hybrid=True)
        nadd = funcs_A.xc_nadd_ids
        funcs_B = emb.EmbeddingFunctionals(xc_env, nadd, self.kedf, hybrid=True)
        funcs_A.nd = funcs_B.nd = max(funcs_A.nd, funcs_B.nd)
        self.funcs = funcs_A
        """ Functionals of the active subsystem (`pyfock.Integrals.eval_xc_emb.EmbeddingFunctionals`). """
        self.funcs_env = funcs_B
        same_functional = funcs_A.xc_ids == funcs_B.xc_ids
        self._print(funcs_A.describe('the subsystems' if same_functional else 'the active subsystem'))
        if not same_functional:
            self._print(funcs_B.describe('the environment').split('\nNon-additive')[0])
        supermolecular = self.basis_expansion == 'supermolecular'
        if getattr(basis, 'has_ecp', False) and supermolecular:
            raise NotImplementedError('Effective core potentials are not supported with the supermolecular '
                                      'basis expansion.')
        text = basis.basisSet
        A = _Subsystem('active', self.active_atoms)
        B = _Subsystem('environment', self.env_atoms)
        for X, f, xc in ((A, funcs_A, self.xc), (B, funcs_B, xc_env)):
            X.funcs = f
            X.funcs_iso = emb.EmbeddingFunctionals(xc, nadd, None, hybrid=True)       # the subsystem on its own
            X.exx = f.exx
        t0 = timer()
        for X, Y in ((A, B), (B, A)):
            species = {str(mol.basisSpecies[i]) for i in (X.atoms + (Y.atoms if supermolecular else []))}
            X.mol = EH.submolecule(mol, X.atoms, 0, EH.basis_blocks(text, species),
                                   ghost_atoms=Y.atoms if supermolecular else ())
            X.basis = basis if supermolecular else X.mol.basis
        # electrons: the active subsystem from its charge, the environment the rest of the whole system
        neutral_env = int(B.mol.nelectrons)
        A.mol.nelectrons = int(A.mol.nelectrons) - self.charge_active
        A.mol.charge = self.charge_active
        B.mol.nelectrons = int(mol.nelectrons) - int(A.mol.nelectrons)
        self.charge_env = neutral_env - int(B.mol.nelectrons)
        B.mol.charge = self.charge_env
        for X in (A, B):
            if X.mol.nelectrons % 2 != 0 or X.mol.nelectrons <= 0:
                raise ValueError('The ' + X.name + ' subsystem has ' + str(X.mol.nelectrons) + ' electrons: '
                                 'only closed-shell subsystems are supported (set charge_active).')
            X.nocc = X.mol.nelectrons // 2
        tm['subsystems'] = timer() - t0
        self._A, self._B = A, B
        self.mol_active, self.basis_active = A.mol, A.basis
        self.mol_env, self.basis_env = B.mol, B.basis
        self._print('\nActive subsystem: ' + str(len(A.atoms)) + ' atoms, ' + str(A.mol.nelectrons) + ' electrons, '
                    + str(A.basis.bfs_nao) + ' basis functions.')
        self._print('Environment:      ' + str(len(B.atoms)) + ' atoms, ' + str(B.mol.nelectrons) + ' electrons, '
                    + str(B.basis.bfs_nao) + ' basis functions.')
        self._print('Basis expansion: ' + self.basis_expansion + '; '
                    + ('spherical' if self.sao else 'Cartesian') + ' basis functions.')

        # ---- Coulomb metric (density fitting); counted with the Coulomb setup, like the Schwarz factors below
        t_coulomb = 0.0
        if self.isDF:
            t0 = timer()
            if self.auxbasis is None:
                self.auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
            if self.use_gpu:
                from . import Embedding_Helper_cupy as EHG
                self._df = EHG.DensityFitGPU(self.auxbasis, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                                             strict_schwarz=self.strict_schwarz,
                                             multipole_options=self.multipole_options,
                                             max_memory_ints3c2e=self.max_memory_ints3c2e, verbose=self.verbose)
            else:
                self._df = EH.DensityFit(self.auxbasis, sao=self.sao, threshold_schwarz=self.threshold_schwarz,
                                         strict_schwarz=self.strict_schwarz, multipole_options=self.multipole_options,
                                         max_memory_ints3c2e=self.max_memory_ints3c2e, verbose=self.verbose)
            t_coulomb += timer() - t0

        # ---- one-electron integrals
        t0 = timer()
        t_schwarz = 0.0
        for X, Y in ((A, B), (B, A)):
            if supermolecular and X is B:
                X.S, X.T, X.sqrt_diag, X.space = A.S, A.T, A.sqrt_diag, A.space
            else:
                X.S = Integrals.overlap_mat_symm(X.basis)
                X.T = Integrals.kin_mat_symm(X.basis)
                t1 = timer()
                X.sqrt_diag = EH.schwarz_factors(X.basis) if (self.isDF or self.strict_schwarz) else None
                t_schwarz += timer() - t1
                X.space = EH.OrbitalSpace(X.basis, X.S, sao=self.sao)
            screen = X.sqrt_diag if self.strict_schwarz else None
            X.Vnuc_own = Integrals.nuc_mat_symm(X.basis, X.mol, None, screen)
            X.Vnuc_other = Integrals.nuc_mat_symm(X.basis, Y.mol, None, screen)
            X.Vecp_own = 0.0
            X.Vecp_other = 0.0
        if getattr(basis, 'has_ecp', False):
            # the effective core potentials of all atoms act on the orbitals of both subsystems
            Vecp = Integrals.ecp_mat_symm(basis)
            bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
            for X in (A, B):
                idx = np.flatnonzero(np.isin(bf_atoms, X.atoms))
                full = Vecp[np.ix_(idx, idx)]
                X.Vecp_own = Integrals.ecp_mat_symm(X.basis) if getattr(X.basis, 'has_ecp', False) else np.zeros_like(full)
                X.Vecp_other = full - X.Vecp_own
        for X in (A, B):
            X.H_iso = X.T + X.Vnuc_own + X.Vecp_own
            X.H = X.H_iso + X.Vnuc_other + X.Vecp_other
        if self.use_gpu:
            # the matrices of the SCF go to the device once (the orthogonalizer is computed on the host from the
            # same overlap matrix, as on the CPU)
            from . import Embedding_Helper_cupy as EHG
            for X in (A, B):
                if supermolecular and X is B:
                    X.space = A.space
                else:
                    X.space = EHG.OrbitalSpaceGPU(X.basis, X.S, sao=self.sao)
                for name in ('T', 'Vnuc_own', 'Vnuc_other', 'Vecp_own', 'Vecp_other', 'H_iso', 'H'):
                    setattr(X, name, self._dev(getattr(X, name)))
        self._Enn = EH.nuclear_repulsion(mol)
        A.Enn = EH.nuclear_repulsion(A.mol)
        B.Enn = EH.nuclear_repulsion(B.mol)
        tm['one_electron'] = timer() - t0 - t_schwarz
        t_coulomb += t_schwarz

        # ---- Coulomb
        t0 = timer()
        if self.isDF:
            A.dfplan = self._df.make_plan(A.basis, A.sqrt_diag, verbose=self.verbose)
            B.dfplan = A.dfplan if supermolecular else self._df.make_plan(B.basis, B.sqrt_diag, verbose=self.verbose)
        else:
            sh_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)[np.asarray(basis.shell_bfs_offset, dtype=np.int64)]
            groups = None if supermolecular else np.isin(sh_atoms, B.atoms).astype(np.int64)
            self._fc = EH.FourCenterCoulomb(basis, groups, threshold=self.threshold_4c2e, rys=self.rys,
                                            verbose=self.verbose)
            bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
            for X in (A, B):
                X.idx = (np.arange(basis.bfs_nao) if supermolecular
                         else np.flatnonzero(np.isin(bf_atoms, X.atoms)))
        tm['coulomb_setup'] = timer() - t0 + t_coulomb

        # ---- exact exchange of the subsystems with a hybrid functional
        if self.isDF and (A.exx != 0.0 or B.exx != 0.0):
            t0 = timer()
            for X in (A, B):
                if X.exx == 0.0:
                    continue
                if supermolecular and X is B and A.xk is not None:
                    X.xk = A.xk                    # the same orbital and auxiliary functions
                    continue
                Y = B if X is A else A
                species = {str(mol.basisSpecies[i]) for i in (X.atoms + (Y.atoms if supermolecular else []))}
                aux = EH.submolecule(mol, X.atoms, 0, EH.basis_text(species, str(self.auxbasis_exchange)),
                                     ghost_atoms=Y.atoms if supermolecular else ()).basis
                self._print('Exact exchange of the ' + X.name + ' subsystem: ' + str(self.auxbasis_exchange) + '.')
                X.xk = EH.FittedExchange(X.basis, aux, X.sqrt_diag, sao=self.sao,
                                         threshold_schwarz=self.threshold_schwarz,
                                         strict_schwarz=self.strict_schwarz, verbose=self.verbose)
            tm['exchange_setup'] = timer() - t0

        # ---- starting densities
        t0 = timer()
        for X, user in ((A, self.active_dmat), (B, self.env_dmat)):
            if user is not None:
                D = self._dev(np.array(self._host(user), dtype=np.float64))
                if D.shape != (X.basis.bfs_nao, X.basis.bfs_nao):
                    D = X.space.density_to_cao(D)       # given in the spherical basis
                X.D = D
            else:
                X.D = self._dev(EH.atomic_guess(X.mol, X.basis, text))
            X.Dw = X.space.density_to_work(X.D)
        tm['guess'] = timer() - t0

        # ---- grid and its partition for both basis sets
        t0 = timer()
        grids = self.grids
        generated = grids is None
        if generated:
            options = dict(self.grids_options)
            options.setdefault('sort', False)      # the grid partition orders the points itself
            if self.use_gpu:
                from .sDFT import _gpu_double_precision_is_fast
                options.setdefault('use_gpu', _gpu_double_precision_is_fast())
            grids = Grids(mol, level=self.gridsLevel, ncores=ncores, scheme=self.grids_scheme,
                          verbose=self.verbose, **options)
        coords = np.ascontiguousarray(grids.coords, dtype=np.float64)
        weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
        tm['grids'] = timer() - t0
        t0 = timer()
        nd = self.funcs.nd
        A.xcplan = build_xc_plan(A.basis, coords, weights, ncores=ncores)
        B.xcplan = A.xcplan if supermolecular else build_xc_plan(B.basis, coords, weights, ncores=ncores)
        if generated and self.prune_grids:
            rho = (self._host(self._density_on_grid(A.xcplan, A.D, 1)[0])
                   + self._host(self._density_on_grid(B.xcplan, B.D, 1)[0]))
            keep_plan = np.abs(rho * A.xcplan.weights) >= 1e-11
            keep = np.zeros(coords.shape[0], dtype=bool)
            keep[A.xcplan.perm] = keep_plan
            ndel = int(keep.shape[0] - np.count_nonzero(keep))
            if ndel > 0:
                if hasattr(grids, 'prune_by_mask'):
                    grids.prune_by_mask(keep)
                    coords, weights = grids.coords, grids.weights
                else:
                    coords = np.ascontiguousarray(coords[keep])
                    weights = np.ascontiguousarray(weights[keep])
                A.xcplan = build_xc_plan(A.basis, coords, weights, ncores=ncores)
                B.xcplan = A.xcplan if supermolecular else build_xc_plan(B.basis, coords, weights, ncores=ncores)
            self._print('Grid: ' + str(coords.shape[0]) + ' points (' + str(ndel)
                        + ' dropped where the starting density is negligible).')
        else:
            self._print('Grid: ' + str(coords.shape[0]) + ' points.')
        if not np.array_equal(A.xcplan.perm, B.xcplan.perm):
            raise RuntimeError('The grid partitions of the two subsystems differ.')
        self.grids = grids
        self._weights = self._dev(A.xcplan.weights)
        if self.use_gpu:
            from .Integrals import eval_xc_emb_cupy as embg
            self._bg0 = embg.zero_background_cupy(A.xcplan.ngrids)
        else:
            self._bg0 = emb.zero_background(funcs_A, A.xcplan.ngrids)
        if self.save_ao_values and not self.use_gpu:
            for X in ((A,) if supermolecular else (A, B)):
                emb.build_ao_cache(X.xcplan, nd, ncores)
        self._print(A.xcplan.describe())
        if not supermolecular:
            self._print(B.xcplan.describe())
        tm['xc_plan'] = timer() - t0

    # ------------------------------------------------------------------------------------
    # Coulomb term of the active subsystem X in the presence of the frozen subsystem Y
    # ------------------------------------------------------------------------------------
    def _whole(self, X, D):
        """Density matrix of subsystem X placed in the basis of the whole system (four-center mode, host)."""
        D = self._host(D)
        if self.basis_expansion == 'supermolecular':
            return D
        Dw = np.zeros((self.basis.bfs_nao, self.basis.bfs_nao))
        Dw[np.ix_(X.idx, X.idx)] = D
        return Dw

    def _coulomb_freeze(self, X, Y):
        """Prepare the Coulomb terms that stay constant while X is relaxed and Y (may be None) is frozen."""
        if self.isDF:
            self._gamma_frozen = None if Y is None else self._gamma_of(Y)
            return
        self._J_frozen = None
        self._EJ_frozen = 0.0
        X.J_own = None
        X.K_own = None
        X._D_last = None
        if Y is None:
            return
        if self.basis_expansion == 'supermolecular':
            if Y.J_own is None:
                Y.J_own = self._dev(self._fc.J(self._host(Y.D)))
            self._J_frozen = Y.J_own
            self._EJ_frozen = 0.5 * self._tr(Y.D, Y.J_own)
        else:
            if Y.J_own is None:
                Y.J_own = self._dev(self._fc.J(self._whole(Y, Y.D), quartets='same')[np.ix_(Y.idx, Y.idx)])
            # Coulomb potential of the frozen density in the basis of the active subsystem
            self._J_frozen = self._dev(self._fc.J(self._whole(Y, Y.D), quartets='cross')[np.ix_(X.idx, X.idx)])
            self._EJ_frozen = 0.5 * self._tr(Y.D, Y.J_own)

    def _gamma_of(self, Y):
        if Y.gamma is None:
            Y.gamma = self._df.gamma(Y.dfplan, Y.D)
        return Y.gamma

    def _coulomb(self, X, Y):
        """Coulomb matrix of X (potential of the total density) and the Coulomb energy of the total density."""
        if self.isDF:
            g = self._df.gamma(X.dfplan, X.D)
            X.gamma = g
            gt = g if self._gamma_frozen is None else g + self._gamma_frozen
            c = self._df.solve(gt)
            return self._df.J(X.dfplan, c), 0.5 * self._vdot(gt, c)
        # four-center integrals: the own Coulomb matrix (and, for a hybrid functional, the own exchange
        # matrix from the same integrals) is updated with the change of the density
        t0 = timer()
        supermolecular = self.basis_expansion == 'supermolecular'
        same = 'all' if supermolecular else 'same'
        dD = X.D if X.J_own is None else X.D - X._D_last
        if X.exx != 0.0:
            dJ, dK = self._fc.JK(self._whole(X, dD), quartets=same)
            dK = self._dev(dK if supermolecular else dK[np.ix_(X.idx, X.idx)])
            X.K_own = dK if X.K_own is None else X.K_own + dK
        else:
            dJ = self._fc.J(self._whole(X, dD), quartets=same)
        dJ = self._dev(dJ if supermolecular else dJ[np.ix_(X.idx, X.idx)])
        X.J_own = dJ if X.J_own is None else X.J_own + dJ
        X._D_last = X.D
        self.timings['coulomb_4c'] = self.timings.get('coulomb_4c', 0.0) + timer() - t0
        EJ = 0.5 * self._tr(X.D, X.J_own) + self._EJ_frozen
        if self._J_frozen is None:
            return X.J_own, EJ
        return X.J_own + self._J_frozen, EJ + self._tr(X.D, self._J_frozen)

    def _exchange(self, X):
        """Exchange matrix of the density of X in its own basis functions (hybrid functionals): density
        fitting with the occupied orbitals, or the matrix the four-center pass of `_coulomb` has updated."""
        if self.isDF:
            factor = X.factor if X.factor is not None else EH.density_factor(self._host(X.D))
            return self._dev(X.xk.K(self._host(factor)))
        return X.K_own

    def _exchange_energy_of(self, Y):
        """Exact-exchange energy of the density of Y with the functional of Y (0 without exact exchange)."""
        if Y.exx == 0.0:
            return 0.0
        if self.isDF:
            K = self._exchange(Y)
        else:
            supermolecular = self.basis_expansion == 'supermolecular'
            K = self._fc.JK(self._whole(Y, Y.D), quartets='all' if supermolecular else 'same')[1]
            K = self._dev(K if supermolecular else K[np.ix_(Y.idx, Y.idx)])
        return -0.25 * Y.exx * self._tr(Y.D, K)

    def _coulomb_potential_of(self, Y, X):
        """Coulomb potential of the density of Y as a matrix in the basis of X."""
        if self.isDF:
            return self._df.J(X.dfplan, self._df.solve(self._gamma_of(Y)))
        if self.basis_expansion == 'supermolecular':
            return self._dev(self._fc.J(self._host(Y.D))) if Y.J_own is None else Y.J_own
        return self._dev(self._fc.J(self._whole(Y, Y.D), quartets='cross')[np.ix_(X.idx, X.idx)])

    # ------------------------------------------------------------------------------------
    def _scf(self, X, Y, label):
        """
        SCF of subsystem X in the frozen density of subsystem Y (Y = None: X alone).
        Returns the total energy (of both subsystems when Y is given).
        """
        funcs = X.funcs
        exx = X.exx
        ncores = int(self.ncores)
        tm = self.timings
        t_start = timer()
        if Y is not None:
            t0 = timer()
            rho, grad = self._density_on_grid(Y.xcplan, Y.D, funcs.nd)
            bg = self._make_background(funcs, rho, grad, self._weights)
            if Y.funcs.same_xc:
                Exc_Y = bg.Exc
            else:
                Exc_Y = self._eval_embedded(Y.xcplan, Y.D, Y.funcs_iso, self._bg0)[0]['Exc']
            Y.Exc = Exc_Y
            self._sync()
            tm['frozen_density'] = tm.get('frozen_density', 0.0) + timer() - t0
            if Y.Ex is None:
                # a density that did not come from an SCF here (env_dmat)
                t0 = timer()
                Y.Ex = self._exchange_energy_of(Y)
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            E_const = self._tr(Y.D, Y.H) + Exc_Y + Y.Ex + self._Enn
            H = X.H
        else:
            bg = None
            E_const = X.Enn
            H = X.H_iso
        self._bg = bg
        t0 = timer()
        self._coulomb_freeze(X, Y)
        self._sync()
        tm['coulomb_frozen'] = tm.get('coulomb_frozen', 0.0) + timer() - t0
        if self.use_gpu:
            from . import Embedding_Helper_cupy as EHG
            diis = EHG.DIISGPU()
        else:
            diis = EH.DIIS()
        E_old = None
        X.converged = False
        self._print('\n' + label)
        self._print('  iter        total energy / Ha          change      |FDS-SDF|')
        for it in range(1, int(self.max_itr) + 1):
            t0 = timer()
            J, EJ = self._coulomb(X, Y)
            self._sync()
            tm['coulomb'] = tm.get('coulomb', 0.0) + timer() - t0
            t0 = timer()
            if Y is None:
                # the same kernel without a background: the functionals are then never used at points
                # where the density of this subsystem vanishes (most of the grid of the whole system)
                en, Vxc = self._eval_embedded(X.xcplan, X.D, X.funcs_iso, self._bg0)
                Exc = en['Exc']
                Tnadd = 0.0
            else:
                en, Vxc = self._eval_embedded(X.xcplan, X.D, funcs, bg)
                Exc = en['Exc']
                Tnadd = en['T_nadd']
            self._sync()
            tm['xc'] = tm.get('xc', 0.0) + timer() - t0
            Ex = 0.0
            if exx != 0.0:
                # exact exchange of the subsystem's own density: F -= exx/2 K, E -= exx/4 tr(D K)
                t0 = timer()
                K = self._exchange(X)
                Ex = -0.25 * exx * self._tr(X.D, K)
                Vxc = Vxc - 0.5 * exx * K
                tm['exchange'] = tm.get('exchange', 0.0) + timer() - t0
            E1 = self._tr(X.D, H)
            E = E1 + EJ + Exc + Ex + Tnadd + E_const
            X.E1 = E1
            X.EJ = EJ
            X.Exc_emb = Exc
            X.Ex = Ex
            X.Tnadd = Tnadd
            t0 = timer()
            F = X.space.work(H + J + Vxc)
            err = X.space.diis_error(F, X.Dw)
            enorm = self._norm(err)
            dE = 0.0 if E_old is None else E - E_old
            self._print('  %4d   %24.12f   %12.3e   %10.3e' % (it, E, dE, enorm))
            X.niter = it
            if E_old is not None and abs(dE) < self.conv_crit and enorm < np.sqrt(10.0 * self.conv_crit):
                X.converged = True
                tm['diag'] = tm.get('diag', 0.0) + timer() - t0
                break
            E_old = E
            if it == int(self.max_itr):
                tm['diag'] = tm.get('diag', 0.0) + timer() - t0
                break
            F = diis.extrapolate(F, err)
            X.eps, X.C, X.Dw = X.space.diagonalize(F, X.nocc)
            X.D = X.space.density_to_cao(X.Dw)
            X.factor = self._host(X.space.density_factor(X.C, X.nocc)) if exx != 0.0 else None
            X.gamma = None
            self._sync()
            tm['diag'] = tm.get('diag', 0.0) + timer() - t0
        if not X.converged:
            self._print('  SCF of the ' + X.name + ' subsystem NOT converged after ' + str(X.niter) + ' iterations.')
        else:
            self._print('  converged after ' + str(X.niter) + ' iterations.')
        X.F = F
        if X.eps is None:
            X.eps, X.C, _ = X.space.diagonalize(F, X.nocc)
        tm['scf_' + X.name] = tm.get('scf_' + X.name, 0.0) + timer() - t_start
        return E

    # ------------------------------------------------------------------------------------
    def scf(self):
        """
        Run the embedding calculation.

        1. Frozen density of the environment: Kohn-Sham calculation of the isolated environment
           (skipped when ``env_dmat`` is given).
        2. SCF of the active subsystem in the frozen density of the environment.
        3. ``fat_cycles`` times at most: SCF of the environment in the frozen density of the active
           subsystem, then SCF of the active subsystem in the new density of the environment, until
           the total energy changes by less than ``fat_conv_crit``.
        4. Energy terms and the embedding potential of the active subsystem (written to disk when
           ``save_embedding_potential`` is set).

        Returns
        -------
        Etot : float
            Total energy of the embedded system in Hartree.
        dmat : ndarray
            Density matrix of the active subsystem in its Cartesian basis functions.
        """
        from .sDFT import _default_stream, _gpu_name, _require_gpu
        t_scf = timer()
        ncores = max(1, int(self.ncores))
        self.timings = {}
        numba.set_num_threads(min(ncores, int(numba.config.NUMBA_NUM_THREADS)))
        os.environ['RAYON_NUM_THREADS'] = str(ncores)
        limiter = threadpool_limits(limits=ncores, user_api='blas')
        try:
            self._print('\n' + '=' * 78)
            self._print('Frozen-density embedding' + (' with freeze-and-thaw cycles' if self.fat_cycles > 0 else ''))
            self._print('=' * 78)
            self._print('Running on ' + str(numba.get_num_threads()) + ' threads.')
            if self.use_gpu:
                _require_gpu()
                self._print('GPU: ' + _gpu_name() + '.')
            self.Harris_energy = None
            self.harris = {}
            if self.harris_step and self.xc_env is not None \
                    and sorted(emb._resolve_xc(self.xc_env)) != sorted(emb._resolve_xc(self.xc)):
                raise NotImplementedError('The Harris step evaluates one exchange-correlation functional for the '
                                          'whole system: xc_env has to be the functional of the active subsystem.')
            with _default_stream(self.use_gpu):
                self._setup()
                A, B = self._A, self._B
                self.fat_energies = []
                if self.env_dmat is None:
                    self._scf(B, None, 'Isolated environment')
                    B.E_iso = self._tr(B.D, B.H_iso) + B.EJ + B.Exc_emb + B.Ex + B.Enn
                E = self._scf(A, B, 'Active subsystem in the frozen density of the environment')
                self.fat_energies.append(E)
                self.fat_converged = None
                if self.fat_cycles > 0:
                    self.fat_converged = False
                    for cycle in range(1, int(self.fat_cycles) + 1):
                        self._scf(B, A, 'Freeze-and-thaw cycle ' + str(cycle) + ': environment in the frozen density '
                                  'of the active subsystem')
                        E_new = self._scf(A, B, 'Freeze-and-thaw cycle ' + str(cycle) + ': active subsystem in the '
                                          'frozen density of the environment')
                        self.fat_energies.append(E_new)
                        dE = E_new - E
                        E = E_new
                        self._print('\nFreeze-and-thaw cycle ' + str(cycle) + ': total energy ' + format(E, '.10f')
                                    + ' Ha, change ' + format(dE, '.3e') + ' Ha.')
                        if abs(dE) < self.fat_conv_crit:
                            self.fat_converged = True
                            self._print('Freeze-and-thaw cycles converged.')
                            break
                    if not self.fat_converged:
                        self._print('Freeze-and-thaw cycles NOT converged after ' + str(self.fat_cycles) + ' cycles.')
                self._finalize(E)
                if self.harris_step:
                    self._harris()
                if self.use_gpu:
                    # the device memory of the run (stored three-center integrals, the factor of the metric) is not kept
                    for X in (A, B):
                        X.dfplan = None
                    if self.isDF:
                        self._df.release()
        finally:
            limiter.restore_original_limits()
        self.timings['total'] = timer() - t_scf
        self._print_timings()
        return self.Total_energy, self.dmat_active

    def _harris(self):
        """Harris energy of the final densities of the two subsystems (see `harris_step`)."""
        t0 = timer()
        A, B = self._A, self._B
        basis = self.basis
        nao = int(basis.bfs_nao)
        if self.basis_expansion == 'supermolecular':
            D = self._host(A.D + B.D)
            dfplan = A.dfplan if self.isDF else None       # all pairs of functions of the whole basis
        else:
            bf_atoms = np.asarray(basis.bfs_atoms, dtype=np.int64)
            D = np.zeros((nao, nao))
            for X in (A, B):
                idx = np.flatnonzero(np.isin(bf_atoms, X.atoms))
                D[np.ix_(idx, idx)] = self._host(X.D)
            dfplan = None
        isDF = bool(self.isDF)
        if self.use_gpu:
            from . import Embedding_Helper_cupy as EHG
            harris = EHG.harris_energy_cupy
        else:
            harris = EH.harris_energy
        res = harris(self.mol, basis, D, A.xcplan.coords, A.xcplan.weights, self.xc,
                               auxbasis=self.auxbasis, df=self._df if isDF else None, dfplan=dfplan, isDF=isDF,
                               sao=self.sao, ncores=int(self.ncores), threshold_schwarz=self.threshold_schwarz,
                               strict_schwarz=self.strict_schwarz, multipole_options=self.multipole_options,
                               max_memory_ints3c2e=self.max_memory_ints3c2e, threshold_4c2e=self.threshold_4c2e,
                               rys=self.rys, auxbasis_exchange=self.auxbasis_exchange, verbose=self.verbose)
        self.Harris_energy = res['harris']
        self.energies['harris'] = res['harris']
        self.harris = {key: res[key] for key in ('functional', 'band', 'gap', 'timings')}
        self.timings['harris'] = timer() - t0
        label_w = 44
        self._print('-' * 70)
        self._print(f"{'Harris energy of the final densities':<{label_w}}{res['harris']:>22.10f}")
        self._print(f"{'  minus the total energy above':<{label_w}}{res['harris'] - self.Total_energy:>22.10f}")
        self._print('-' * 70)

    # ------------------------------------------------------------------------------------
    def _finalize(self, E):
        """Energy terms and the embedding potential (the last SCF was that of the active subsystem)."""
        A, B = self._A, self._B
        funcs = A.funcs
        ncores = int(self.ncores)
        t0 = timer()
        en, V_nadd = self._eval_embedded(A.xcplan, A.D, funcs, self._bg, pot_sub=False)
        V_coul = self._coulomb_potential_of(B, A)
        V_nuc = A.Vnuc_other + A.Vecp_other
        # the embedding potential is kept (and written) as host arrays
        V_nuc_h = self._host(V_nuc) if not np.isscalar(V_nuc) else V_nuc
        self.embedding_potential_parts = {'nuclear': V_nuc_h, 'coulomb': self._host(V_coul),
                                          'nonadditive': self._host(V_nadd)}
        self.embedding_potential = self._host(V_nuc + V_coul + V_nadd)
        self.timings['embedding_potential'] = timer() - t0

        def tr(D, M):
            return 0.0 if np.isscalar(M) and M == 0.0 else self._tr(D, M)
        Ekin = tr(A.D, A.T) + tr(B.D, B.T)
        Enuc = tr(A.D, A.Vnuc_own + A.Vnuc_other) + tr(B.D, B.Vnuc_own + B.Vnuc_other)
        Eecp = tr(A.D, A.Vecp_own + A.Vecp_other) + tr(B.D, B.Vecp_own + B.Vecp_other)
        Exc_A = en['E_sub']
        Exc_nadd = en['Exc_nadd']
        T_nadd = en['T_nadd']
        self.energies = {
            'total': E,
            'kinetic': Ekin,
            'nuclear_attraction': Enuc,
            'ecp': Eecp,
            'nuclear_repulsion': self._Enn,
            'coulomb': A.EJ,
            'xc_active': Exc_A,
            'xc_env': B.Exc,
            # exact exchange of the hybrid functionals (0 otherwise); xc_active and xc_env are the semilocal parts
            'exact_exchange_active': A.Ex,
            'exact_exchange_env': B.Ex,
            'xc_nonadditive': Exc_nadd,
            'kinetic_nonadditive': T_nadd,
            'electrons_active': en['nelec'],
            # expectation value of the embedding potential, and the energy of the active subsystem in the
            # fixed embedding potential: <T + v_nuc^A + v_emb> + J[rho_A] + E_xc[rho_A] + E_nn^A
            # (E_xc with the exact exchange of a hybrid functional)
            'embedding_potential_expectation': float(np.sum(self._host(A.D) * self.embedding_potential)),
        }
        J_AA = self._own_coulomb_energy(A)
        self.energies['active_in_embedding_potential'] = (self._tr(A.D, A.H_iso + self._dev(self.embedding_potential))
                                                          + J_AA + Exc_A + A.Ex + A.Enn)
        if getattr(B, 'E_iso', None) is not None:
            self.energies['isolated_environment'] = B.E_iso
        self.Total_energy = E
        self.dmat_active = self._host(A.D)
        self.dmat_env = self._host(B.D)
        self.mo_energies_active = self._host(A.eps)
        self.mo_coefficients_active = self._host(A.C)
        self.converged = bool(A.converged)

        label_w = 44
        self._print('\n' + '-' * 70)
        self._print('Energies (Hartree)')
        self._print('-' * 70)
        rows = [('Kinetic energy (both subsystems)', Ekin), ('Electron-nuclear attraction', Enuc)]
        if Eecp != 0.0:
            rows.append(('Effective core potentials', Eecp))
        rows += [('Nuclear repulsion', self._Enn), ('Coulomb energy', A.EJ),
                 ('Exchange-correlation, active subsystem', Exc_A),
                 ('Exchange-correlation, environment', B.Exc)]
        if A.exx != 0.0:
            rows.append(('Exact exchange, active subsystem', A.Ex))
        if B.exx != 0.0:
            rows.append(('Exact exchange, environment', B.Ex))
        rows += [('Non-additive exchange-correlation', Exc_nadd),
                 ('Non-additive kinetic energy', T_nadd)]
        for name, value in rows:
            self._print(f'{name:<{label_w}}{value:>22.10f}')
        self._print('-' * 70)
        self._print(f"{'Total energy':<{label_w}}{E:>22.10f}")
        self._print('-' * 70)
        self._print('Electrons of the active subsystem on the grid: ' + format(en['nelec'], '.6f'))
        self._print('<rho_A| v_emb > = ' + format(self.energies['embedding_potential_expectation'], '.10f') + ' Ha')
        if self.save_embedding_potential:
            files = self.write_embedding_potential(self.embedding_potential_file)
            self._print('Embedding potential of the active subsystem written to ' + ' and '.join(files) + '.')

    def _own_coulomb_energy(self, X):
        """Coulomb self-energy of the density of X."""
        if self.isDF:
            g = self._gamma_of(X)
            return 0.5 * self._vdot(g, self._df.solve(g))
        if X.J_own is None:
            return 0.0
        return 0.5 * self._tr(X.D, X.J_own)

    # ------------------------------------------------------------------------------------
    def embedding_potential_matrix(self, convention='pyfock', spherical=None):
        """
        The embedding potential of the active subsystem as a matrix in the basis functions of
        another program.

        Parameters
        ----------
        convention : {'pyfock', 'pyscf', 'turbomole'}
            Order, phases and normalization of the basis functions
            (:func:`pyfock.Embedding_Helper.ao_transformation`).
        spherical : bool, optional
            Spherical or Cartesian functions; default: as in the calculation (``sao``), always
            spherical for TURBOMOLE.

        The matrix refers to the basis functions of ``basis_active`` (atoms of ``mol_active`` in
        their order; in the supermolecular expansion this includes the ghost atoms of the
        environment). Add it to the one-electron Hamiltonian of a calculation on the active
        subsystem alone to embed that calculation.
        """
        if self.embedding_potential is None:
            raise RuntimeError('Run scf() first.')
        convention = str(convention).lower()
        if spherical is None:
            spherical = True if convention == 'turbomole' else bool(self.sao)
        return EH.convert_ao_matrix(self.embedding_potential, self.basis_active, convention, spherical)

    def write_embedding_potential(self, filename='embdpot'):
        """
        Write the embedding potential to ``<filename>.npz`` and ``<filename>``.

        The NumPy archive holds the matrix in PyFock's Cartesian basis functions (``cao``), in
        real spherical functions ordered ``m = -l..l`` (``sao``; PyFock's and PySCF's order), in
        PySCF's Cartesian functions (``pyscf_cart``) and in TURBOMOLE's spherical functions
        (``turbomole``), its three terms in the Cartesian functions, and the atoms of the active
        subsystem (``atomic_numbers``, ``coords_bohr``, ``ghost``). The plain-text file holds the
        full square matrix in TURBOMOLE's spherical functions, row by row, in atomic units.
        """
        if self.embedding_potential is None:
            raise RuntimeError('Run scf() first.')
        basis = self.basis_active
        molA = self.mol_active
        lmax = max(int(l) - 1 for l in basis.shells)
        data = {'cao': self.embedding_potential,
                'atomic_numbers': np.asarray(molA.element_numbers(), dtype=np.int64),
                'coords_bohr': np.asarray(molA.coordsBohrs, dtype=np.float64),
                'ghost': np.asarray(molA.ghost_mask(), dtype=bool)}
        for key, value in self.embedding_potential_parts.items():
            data['cao_' + key] = value
        files = [filename + '.npz']
        if lmax <= 4:
            data['sao'] = EH.convert_ao_matrix(self.embedding_potential, basis, 'pyscf', True)
            data['pyscf_cart'] = EH.convert_ao_matrix(self.embedding_potential, basis, 'pyscf', False)
            data['turbomole'] = EH.convert_ao_matrix(self.embedding_potential, basis, 'turbomole', True)
            EH.write_turbomole_matrix(filename, data['turbomole'],
                                      label='embedding potential in the spherical AO basis (TURBOMOLE order)')
            files.append(filename)
        np.savez(filename + '.npz', **data)
        return files

    def _print_timings(self):
        tm = self.timings
        self._print('\n' + '-' * 61)
        self._print('Profiling (wall times in seconds)')
        self._print('-' * 61)
        rows = [('Subsystem molecules and basis sets', 'subsystems'), ('One-electron integrals', 'one_electron'),
                ('Coulomb setup (two-center, Schwarz, plans)', 'coulomb_setup'),
                ('Exact-exchange setup (three-center rows)', 'exchange_setup'), ('Starting densities', 'guess'),
                ('Grid construction', 'grids'), ('Grid partition (XC plans, pruning)', 'xc_plan'),
                ('Frozen density on the grid', 'frozen_density'), ('Coulomb terms of the frozen density', 'coulomb_frozen'),
                ('Coulomb matrices (SCF iterations)', 'coulomb'), ('XC and non-additive terms (SCF iterations)', 'xc'),
                ('Exact exchange (SCF iterations)', 'exchange'),
                ('DIIS and diagonalization', 'diag'), ('Embedding potential and final energies', 'embedding_potential'),
                ('Harris energy (whole-system Kohn-Sham matrix)', 'harris'),
                ('SCF of the active subsystem (all)', 'scf_active'), ('SCF of the environment (all)', 'scf_environment'),
                ('Complete calculation', 'total')]
        for name, key in rows:
            if key in tm:
                self._print(f'{name:<46}{tm[key]:>12.2f}')
        if self.isDF:
            d = self._df.timings
            self._print('Density fitting: two-center %.2f, Cholesky %.2f, plans %.2f, gamma %.2f, solve %.2f, J %.2f'
                        % (d['metric'], d['cholesky'], d['plans'], d['gamma'], d['solve'], d['J']))
