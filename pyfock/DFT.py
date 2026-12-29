# DFT.py
# Author: Manas Sharma (manassharma07@live.com)
# This is a part of CrysX (https://bragitoff.com/crysx)
#
#
#  .d8888b.                            Y88b   d88P       8888888b.           8888888888                888      
# d88P  Y88b                            Y88b d88P        888   Y88b          888                       888      
# 888    888                             Y88o88P         888    888          888                       888      
# 888        888d888 888  888 .d8888b     Y888P          888   d88P 888  888 8888888  .d88b.   .d8888b 888  888 
# 888        888P"   888  888 88K         d888b          8888888P"  888  888 888     d88""88b d88P"    888 .88P 
# 888    888 888     888  888 "Y8888b.   d88888b  888888 888        888  888 888     888  888 888      888888K  
# Y88b  d88P 888     Y88b 888      X88  d88P Y88b        888        Y88b 888 888     Y88..88P Y88b.    888 "88b 
#  "Y8888P"  888      "Y88888  88888P' d88P   Y88b       888         "Y88888 888      "Y88P"   "Y8888P 888  888 
#                         888                                            888                                    
#                    Y8b d88P                                       Y8b d88P                                    
#                     "Y88P"                                         "Y88P"                                       
from pyfock.Utils import print_pyfock_logo
from pyfock.Utils import print_scientist
# Print system information 
from pyfock.Utils import print_sys_info
import pyfock.Mol as Mol
import pyfock.Basis as Basis
from pyfock import XC
# import pyfock.Integrals as Integrals
import pyfock.Integrals as Integrals
import pyfock.Grids as Grids
from pyfock.Grids_cupy import gpu_available
import pyfock.Guess as Guess
import pyfock.SCF_spin as SCF_spin
import pyfock.Data as Data
from threadpoolctl import ThreadpoolController, threadpool_info, threadpool_limits
# controller = ThreadpoolController()
import numpy as np
from numpy.linalg import eig, multi_dot as dot
import scipy 
    
from timeit import default_timer as timer
from types import SimpleNamespace
import numba
from opt_einsum import contract

# import sparse
# import dask.array as da
from scipy.sparse import csr_matrix, csc_matrix
# from memory_profiler import profile
import os
import psutil
from numba import njit, prange, cuda
import numexpr
try:
    import cupy as cp
    from cupy import fuse
    import cupyx
    CUPY_AVAILABLE = True
except Exception as e:
    print('Cupy is not installed. GPU acceleration is not available.')
    CUPY_AVAILABLE = False
    pass
from pyfock.DFT_Helper_Coulomb import density_fitting_prelims_for_DFT_development
from pyfock.DFT_Helper_Coulomb import Jmat_from_density_fitting
from pyfock.DFT_Helper_Coulomb import Kmat_from_density_fitting
from pyfock.DFT_Helper_Coulomb import Kmat_from_rows, long_range_exchange_rows


def default_auxbasis_name(xc):
    """
    Default auxiliary basis for the functional ``xc`` (as passed to :class:`DFT`):
    'def2-universal-jkfit' for HF and hybrid functionals, whose exact exchange is density-fitted as well,
    'def2-universal-jfit' otherwise. Hybrids that only pylibxc knows are recognized when it is installed.
    """
    return 'def2-universal-jkfit' if _uses_exact_exchange(xc) else 'def2-universal-jfit'


def _uses_exact_exchange(xc):
    if xc is None:
        return False
    if isinstance(xc, str):
        if xc == 'HF':
            return True
        if XC.is_skala(xc):
            return False
        try:
            xc = XC.resolve_functional(xc)
        except Exception:
            return False
    ids = [xc] if isinstance(xc, (int, np.integer, str)) else list(xc)
    for fid in ids:
        try:
            fid = XC.get_functional_id(fid) if isinstance(fid, str) else int(fid)
        except Exception:
            continue
        if XC.is_hybrid(fid):
            return True
        if fid not in XC.get_implemented_ids():
            try:
                short, long, _ = XC.get_exact_exchange(fid, use_libxc=True)
                if short != 0.0 or long != 0.0:
                    return True
            except Exception:
                pass
    return False


_ROW_DOT_KERNEL = None


def _inner_product_cupy(a, b):
    """
    ``sum_ij a_ij b_ij`` of two real CuPy matrices, as a Python float: a reduction over the rows (one
    thread block per row) and then over the row sums. Reducing the whole matrix to one number at once
    runs in a single thread block when CuPy has no CUB (``CUPY_ACCELERATORS`` empty), 12.6 ms for two
    3475 x 3475 matrices on an A100 instead of a fraction of a millisecond.
    """
    global _ROW_DOT_KERNEL
    if a.dtype.kind == 'c' or b.dtype.kind == 'c' or a.ndim != 2:
        return float(cp.vdot(a, b).real)
    if _ROW_DOT_KERNEL is None:
        _ROW_DOT_KERNEL = cp.ReductionKernel('T x, T y', 'T z', 'x * y', 'a + b', 'z = a', '0', 'pyfock_row_dot')
    # reduce along the contiguous axis, so each block reads its row coalesced
    axis = 0 if a.flags.f_contiguous and not a.flags.c_contiguous else 1
    return float(_ROW_DOT_KERNEL(a, b, axis=axis).sum())


def _single_precision_pays_off():
    """Whether the current GPU runs single precision much faster than double precision (GeForce cards:
    64x; data-centre cards such as the A100: 2x, where a single-precision pre-pass only adds work)."""
    try:
        return int(cp.cuda.Device().attributes.get('SingleToDoublePrecisionPerfRatio', 1)) >= 8
    except Exception:
        return False


class DFT:
    """
    A class for performing Density Functional Theory (DFT) calculations 
    with optional support for density fitting (DF), GPU acceleration, and LibXC.

    Parameters
    ----------
    mol : Molecule
        Molecular object on which the DFT calculation is to be performed.
    
    basis : Basis
        Orbital basis set used for the SCF calculation.

    auxbasis : Basis, optional
        Auxiliary basis set for density fitting (DF). If None, def2-universal-jkfit is used for HF and
        hybrid functionals (their exact exchange is density-fitted as well) and def2-universal-jfit
        otherwise; this default follows ``xc`` if it is changed before ``scf()``.

    conv_crit : float, optional
        Convergence criterion for the SCF cycle in Hartrees (default is 1e-7).

    dmat_guess_method : str, optional
        Method for the initial density matrix guess: 'sano' (default; superposition of
        atomic natural-orbital densities, i.e. spherically averaged free-atom densities in
        the ANO-RCC-MB minimal basis projected onto the calculation basis, see
        ``pyfock.Guess``) or 'core' (core-Hamiltonian guess).

    xc : list or str, optional
        Exchange-correlation functional specification. If None, defaults to LDA (`[1, 7]`).
        Accepted forms: ``'HF'``; a name (``'PBE'``, ``'BLYP'``, ``'B3LYP'``, ``'B3LYP5'``, ``'PBE0'``, ...);
        an ``[exchange, correlation]`` pair of LibXC IDs; or a single LibXC xc-functional ID such as
        ``[402]`` (B3LYP). Global hybrids (native 402/475/406, or any LibXC global hybrid with
        ``use_libxc=True``) add their exact-exchange fraction through the density-fitted exchange
        matrix (RI-K: DF_algo 1, 2, 3 or 11 on the CPU with XC_algo 2 or 3; DF_algo 11 on the GPU with
        XC_algo 3 or 4, the defaults; the default DF_algo=12 falls back to 11), or, with ``isDF=False``,
        through the exchange matrix of the four-center integrals (``direct_scf`` or ``coul_algo``
        1 and 2, with ``rys=True`` or ``rys=False``). Range-separated hybrids (``'CAM-B3LYP'``, ``'LC-BLYP'``,
        ``'WB97X'``, ``'WB97X-V'``, ``'WB97M-V'``, ...) use a second, long-range exchange matrix in the same way,
        and functionals with nonlocal correlation (``'WB97M-V'``, ``'B97M-V'``, ``'VV10'``, ``'RVV10'``,
        ``'SCAN-RVV10'``, ...) add it self-consistently (see the ``nlc`` attribute):
        docs/developers/range_separated_hybrids_and_vv10.md.

    grids : object, optional
        Precomputed numerical integration grids (a PyFock `Grids` object or any object with `coords` and
        `weights`). If None, they are generated according to `gridsLevel` and the `grids_scheme` attribute
        ('treutler', the default: Treutler-Ahlrichs radial grids, Lebedev angular grids, angular pruning and Becke
        partitioning; 'numgrid': numgrid grids with the `grids_preset`, `grids_radial_precision` and
        `grids_angular_points` attributes), and pruned with the starting density (points with |rho * w| < 1e-11
        are dropped). With `use_gpu=True` the 'treutler' grid is generated on the GPU as well, with the
        screened Becke partitioning of the CPU (`grids_options={'use_gpu': False}` keeps that on the CPU).

    gridsLevel : int, optional
        Grid level, 0 (coarsest) to 9 (finest); default 3.

    use_pyscf_grids : bool, optional
        If True, generate PySCF DFT grids internally when no explicit `grids`
        object is supplied.

    blocksize : int, optional
        Block size for XC grid evaluations (XC_algo 1 and 2 on the CPU, and XC_algo 1-3 on the GPU; the
        defaults, XC_algo=3 on the CPU and XC_algo=4 on the GPU, partition the grid themselves). Defaults
        depend on whether GPU is used.

    save_ao_values : bool, optional
        If True, keeps the values (and gradients) of the basis functions on the grid between the SCF
        iterations instead of recomputing them. With the CPU default XC_algo=3 the cache is compact
        (per leaf of the grid partition) and the recomputation is cheap, so it pays off mainly when
        few cores share ample memory bandwidth; it uses more memory in any case. On the GPU only with
        XC_algo=4 (not with Skala): the values and gradients stay in device memory, padded per leaf, in the
        precision of the evaluation (rebuilt once when dynamic precision switches to double), which saves
        the evaluation of the basis functions in both passes but needs a lot of memory (PBE/def2-SVP,
        139 waters: 10 GB in single, 20 GB in double precision), so it suits small systems; when the cache
        does not fit, the basis functions are recomputed.

    use_gpu : bool, optional
        Whether to use GPU acceleration. Without CuPy or a CUDA device the calculation runs on the CPU
        (a message is printed).

    ncores : int, optional
        Number of CPU cores to use (default is 1).

    Attributes
    ----------
    dmat : ndarray
        Initial guess for the density matrix, will be computed during setup.

    KSmats : list
        List of Kohn–Sham matrices used in DIIS extrapolation.

    errVecs : list
        List of error vectors for DIIS.

    max_itr : int
        Maximum number of SCF iterations (default is 50).

    isDF : bool
        Whether to use density fitting for Coulomb integrals.

    rys : bool
        Whether to use Rys quadrature for evaluating electron repulsion integrals.

    DF_algo : int
        Algorithm selector for DF (reserved for developer use). 12 (default, CPU/GPU) is the
        shell-blocked algorithm with multipole expansions for the far-field three-center integrals
        (pure functionals; see ``multipole_options``); 11 is the same near-field algorithm without
        the far field and is selected automatically for RI exact exchange (``xc='HF'`` and hybrid
        functionals, CPU and GPU), which needs the complete three-center blocks; 10 is the former default.
        Both 11 and 12 honour ``max_memory_ints3c2e``.

    multipole_options : dict
        Parameters of the far-field multipole expansions of DF_algo=12 (``precision``, ``lmax``,
        ``box_size``, ``separation``, ``class_factor``); missing keys take the defaults of
        :data:`pyfock.Integrals.df_algo12_helpers.DEFAULT_OPTIONS`.

    max_memory_ints3c2e : float or None
        Memory budget (GB) for the stored three-center integrals: the near-field blocks with
        DF_algo=12, every significant block with DF_algo=11 (None = store everything significant,
        0 = recompute every SCF iteration). The far-field moments of DF_algo=12 are always stored;
        ``multipole_options['low_memory']`` reduces them on the CPU.

    max_memory_4c2e : float or None
        Memory budget (GB) for the stored four-center integrals without density fitting
        (``coul_algo`` 1 and 2): a store that would exceed it is not built and the SCF runs with
        ``direct_scf`` instead (None = 80% of the memory available when the SCF starts, 0 = always direct).

    XC_algo : int
        Algorithm selector for XC evaluation: 3 on the CPU and 4 on the GPU by default (the compact
        k-d tree leaves of Integrals.eval_xc_3 and Integrals.eval_xc_4_cupy); 3 on the GPU is the previous
        GPU algorithm (fixed batches), 2 the previous CPU algorithm and 1 the serial one.

    sortGrids : bool
        Whether to sort DFT integration grids (not recommended).

    xc_bf_screen : bool
        Enable basis function screening for XC term evaluation.

    threshold_schwarz : float
        Threshold for Schwarz screening (default is 1e-9).

    strict_schwarz : bool
        If True, applies stricter Schwarz screening.

    cholesky : bool
        If True, uses Cholesky decomposition for DF.

    orthogonalize : bool
        If True, orthogonalizes AO basis functions.

    sao : bool
        If True, uses SAO basis instead of CAO basis.

    keep_ao_in_gpu : bool
        Whether to retain AO values in GPU memory during SCF (if `save_ao_values` is True).

    use_libxc : bool
        Whether to use LibXC for XC functional evaluation (recommended off for GPU).

    n_streams : int
        Number of CUDA streams to use (if applicable).

    n_gpus : int
        Number of GPUs to use.

    free_gpu_mem : bool
        Whether to forcibly free GPU memory after use.

    max_threads_per_block : int
        Maximum threads per CUDA block supported by the device.

    threads_x : int
        CUDA thread configuration (X dimension).

    threads_y : int
        CUDA thread configuration (Y dimension).

    dynamic_precision : bool
        Whether to use precision switching during XC evaluation for performance gains. GPU runs only
        (XC_algo 1, 3 and 4), where it is the default: single precision until the relative energy change
        between two iterations falls below 5e-7, double precision from there on.

    keep_ints3c2e_in_gpu : bool
        Whether to keep 3-center 2-electron integrals in GPU memory to avoid transfers.

    debug : bool
        If True, prints debugging output during DFT calculations.

    Examples
    --------
    >>> mol = Mol(coordfile='h2o.xyz')
    >>> basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    >>> dft = DFT(mol, basis, xc='PBE', ncores=4)
    >>> energy, dmat = dft.scf()
    """
    def __init__(self, mol, basis, auxbasis=None, conv_crit=1e-7, dmat_guess_method=None, 
                xc=None, grids=None, gridsLevel=3, use_pyscf_grids=False, blocksize=None,
                save_ao_values=False, use_gpu=False, ncores=1, dispersion=None, skala_gpu=False):

        self.mol = mol
        """ Molecular object for which the DFT calculation will be performed """
        if self.mol is None:
            print('ERROR: A Mol object is required to initialize a DFT object.')
        
        self.basis = basis
        """ Basis object for corresponding to the molecule for the DFT calculation """
        if self.basis is None:
            print('ERROR: A Basis object is required to initialize a DFT object.')

        
        self.dmat_guess_method = dmat_guess_method
        """ Initial guess for the density matrix: 'sano' (default) or 'core' """
        if self.dmat_guess_method is None:
            self.dmat_guess_method = 'sano'

        self.dmat = None
        """ Initial density matrix guess for SCF. Will get updated at each SCF iteration. A spin-polarized
        calculation also starts from a pair ``(dmat_alpha, dmat_beta)``; afterwards this is the total density. """

        # Spin polarization
        self.spin_polarized = None
        """ None (default): unrestricted if ``mol`` has unpaired electrons, otherwise closed-shell. True: unrestricted
        in any case, e.g. for a singlet diradical (with ``atomic_moments``). False: closed-shell, an error if that is not
        possible. The spin state itself is given to ``Mol`` (``multiplicity`` or ``unpaired_electrons``). """
        self.atomic_moments = None
        """ Unpaired electrons of every atom in the starting density of a spin-polarized calculation, negative for a
        majority of beta electrons, e.g. ``[1, -1]`` for a stretched H2. Only a starting point: it does not fix the
        number of alpha and beta electrons. None: the moments of the free atoms, scaled to the spin state. """
        self.nalpha = None
        self.nbeta = None
        """ Numbers of alpha and beta electrons of the last spin-polarized SCF (None after a closed-shell one). """
        self.dmat_alpha = None
        self.dmat_beta = None
        """ Density matrices of the two spins after a spin-polarized SCF (NumPy arrays, also after a calculation on the
        GPU). """
        self.S2 = None
        """ Expectation value of S^2 after a spin-polarized SCF. """
        self.atomic_charges = None
        self.atomic_spin_populations = None
        """ Mulliken charges and spin populations (alpha minus beta electrons) after a spin-polarized SCF. """
        self._total_of_spins = None

        self.level_shift = 0.0
        """ Raises the empty orbitals by this energy (Hartree, e.g. 0.2-0.5) while the SCF iterates, which keeps
        occupied and empty orbitals from changing places when the gap is small. The converged energy and the printed
        orbital energies do not contain it. 0 (default): none. """
        self.damping = 0.0
        """ Fraction of the previous density that is kept in a new one (0-1, e.g. 0.3) as long as the energy changes
        by more than 1e-3 Hartree per iteration. For oscillating SCF iterations. 0 (default): none. """
        
        self.xc = xc
        """ Exchange-correlation functional: a name such as 'PBE' or 'B3LYP', 'HF', or a list of LibXC numbers """
        if self.xc is None: 
            self.xc = [1, 7] #LDA
            print("XC not specified, defaulting to LDA functional (LibXC codes: 1, 7)")

        # DIIS
        self.KSmats = []
        self.errVecs = []
        self.diisSpace = 6
        """ Number of previous Kohn-Sham matrices that DIIS combines into the next one. """

        self.conv_crit = conv_crit
        """ Convergence criterion for SCF (in Hartrees) """

        self.max_itr = 50 
        """ Maximum number of iterations for SCF """

        self.ncores = ncores
        """ Number of cores to be used for DFT calculation """
        if self.ncores is None:
            self.ncores = 2

        self.grids = grids 
        """ A `Grids` object for the exchange-correlation term. None (default): generated in `scf()` for ``gridsLevel`` and
        ``grids_scheme``. """
        self.gridsLevel = gridsLevel
        """ Level of the integration grid, 0 (coarsest) to 9 (finest). Ignored if ``grids`` is given. """
        self.use_pyscf_grids = use_pyscf_grids
        """ Whether to generate PySCF grids when no explicit grids are supplied. """
        self.grids_scheme = 'treutler'
        """ Scheme used to generate the XC grid when no `grids` are supplied and `use_pyscf_grids` is False:
        'treutler' (default): Treutler-Ahlrichs radial grids, Lebedev angular grids, angular pruning and Becke partitioning
        with Treutler's atomic-size adjustment; 'numgrid': the grids of the numgrid library (LMG radial grids from the
        def2-QZVP exponents), with the parameters of `grids_preset`. """
        self.grids_options = {}
        """ Extra keyword arguments for `Grids` with the 'treutler' scheme, e.g. {'pruning': None, 'size_adjustment': 'becke',
        'points_per_element': {'C': (75, 302)}}. GPU runs (`use_gpu=True`) build the grid on the device;
        {'use_gpu': False} keeps the generation on the CPU. """
        self.grids_preset = 'compact'
        """ numgrid parameter preset ('numgrid' scheme only): 'compact': radial precision and angular grids chosen per level such
        that the grid is similar in size to the 'treutler' grid of the same level (comparable accuracy at level 3 for light
        elements); 'dense': the previous PyFock grids (radial precision 1e-13, up to 590 angular points at level 3; about three
        times more points than 'compact' at level 3). """
        self.grids_radial_precision = None
        """ 'numgrid' scheme only: radial precision requested from the LMG radial grid (None: the value of the level from `grids_preset`). """
        self.grids_angular_points = None
        """ 'numgrid' scheme only: (min, max) number of Lebedev angular points for all atoms (None: the values of the level from `grids_preset`). """
        self.grid_pruning_use_core_guess = False
        """ Prune the XC grid with the density of the configured initial guess
        (``dmat_guess_method``), independently of a user-supplied SCF starting density.
        This keeps the pruned grid identical to that of a fresh calculation when a
        converged density is reused (e.g. along a geometry optimization). """

        self.isDF = True
        """ Use density fitting (DF) for two-electron Coulomb integrals by default. 
        False evaluates the four-center integrals instead: slower, without the fitting error of about 1e-5 Hartree per atom. """

        self.auxbasis = auxbasis
        """ Basis object to be used as the auxiliary basis for DF. Default: def2-universal-jkfit for HF and
        hybrid functionals, def2-universal-jfit otherwise (see `default_auxbasis_name`); the default follows
        `xc` if it is changed before `scf()`, while a supplied basis is always kept. """
        self._default_auxbasis = None
        if self.auxbasis is None:
            self._default_auxbasis_name = default_auxbasis_name(self.xc)
            self.auxbasis = Basis(mol, {'all':Basis.load(mol=mol, basis_name=self._default_auxbasis_name)})
            self._default_auxbasis = self.auxbasis

        self.rys = True
        """ Use rys quadrature for the evaluation of two electron integrals with DF, where nothing else is supported.
        Without DF the integral scheme is chosen with ``scheme_4c2e``; ``rys=False`` is the same as ``scheme_4c2e='os'``."""

        self.DF_algo = 12
        """ This is only for developers. Users should not change it.
        DF_algo=12 (default, CPU/GPU, pure functionals): the near-field three-center integrals are
        evaluated shell-blocked and stored as in DF_algo=11, while well-separated (distribution,
        auxiliary function) pairs are treated through multipole expansions (exact finite moments of
        the primitive pair products and of the auxiliary functions, box-level expansions truncated
        at ``lmax``); see `multipole_options`, pyfock.Integrals.df_algo12_helpers and, for the CUDA
        driver, pyfock.Integrals.df_algo12_helpers_cupy. The 'low_memory' option is CPU only.
        DF_algo=11 (CPU/GPU): the same shell-blocked evaluation without the far field, i.e. every
        significant 3c2e integral is stored block-sparse in memory throughout the SCF (or
        partially/never, see max_memory_ints3c2e). RI exact exchange needs those complete blocks,
        so a run with xc='HF' or a hybrid functional falls back from 12 to 11 automatically.
        DF_algo=10: the former default (per-function evaluation, sparse triangular storage); it is
        selectable on both CPU and GPU. Alternatives 1 and 2 are only for reference and take up
        a lot of memory as the complete 3c2e tensor is stored in memory.
        RI-HF (xc='HF') and hybrid functionals work with DF_algo=1, 2, 3 and 11 on the CPU and with
        DF_algo=11 on the GPU. With 11 the screened blocks are orthonormalized in the fit metric once
        after the integral build (true spherical fit space in SAO mode) and both J and the exchange
        matrix K are contracted from these rows. On the CPU the exchange contraction runs one DGEMM
        per basis function on ``ncores`` threads with single-threaded BLAS and keeps a
        partner-ordered copy of the rows when memory allows
        (``Integrals.df_algo11_exchange.DFAlgo11Exchange.store_partner_slabs``). On the GPU the rows
        stay on the device and the contraction is cuBLAS throughout (gathered, zero-padded slabs ->
        strided-batched GEMMs -> syrk; ``Integrals.df_algo11_exchange_cupy``), in single precision
        for the early iterations when ``dynamic_precision`` is on. See docs/developers/ri_k_exchange.md for the
        design, the benchmarks and the DF_algo=12 plan."""

        self.max_memory_ints3c2e = None
        """ Memory budget in GB for the screened three-center integrals when DF_algo=11 or 12
        (with 12 it applies to the near-field blocks; the far-field moments are always stored).
        None (default): keep every significant shell-pair block in memory. A smaller budget keeps the
        most expensive blocks and recomputes the remaining ones in every SCF iteration; 0 recomputes
        everything (direct DF-J). On the GPU this caps cached device values; a separate bounded
        buffer holds direct batches. Ignored by the other DF algorithms."""

        self.multipole_options = {}
        """ Far-field parameters of DF_algo=12 (pyfock.Integrals.df_algo12_helpers.DEFAULT_OPTIONS gives the
        defaults): 'precision' (overlap error of the multipole approximation relative to a unit-charge interaction,
        1e-10), 'lmax' (order of the box expansions, 12), 'box_size' (bohr, 2.5), 'separation' (a box interacts
        through multipoles only with atoms farther than separation x its radius, 4.0), 'class_factor'
        (geometric factor of the extent classes within a box, 4), 'break_even' (a group of distributions is
        expanded only once it has at least this many far-field auxiliary functions per expansion coefficient,
        1) and 'low_memory' (False; True drops the pre-translated box-centred moments and re-translates every
        group in each SCF iteration, which saves that storage and costs iteration time, same numbers to
        rounding). Ignored by the other DF algorithms."""

        self.blocksize = blocksize
        """ Block size for the evaulation of XC term on grids. For CPUs a value of ~5000 is recommended. For GPUs, a value >20480 is recommended. """
        if blocksize is None:
            if use_gpu:
                self.blocksize = 20480
            else:
                self.blocksize = 5000
        
        self.XC_algo = None
        """ The algorithm for the XC term: None picks the default, 3 on the CPU (Integrals.eval_xc_3: grid partitioned
        into compact leaves, one Numba parallel region) and 4 on the GPU (Integrals.eval_xc_4_cupy: the same leaves,
        batched strided GEMMs). 3 on the GPU is the previous GPU algorithm (Integrals.eval_xc_3_cupy, fixed batches);
        2 and 1 are the previous CPU algorithms (batch-parallel joblib, and serial). A spin-polarized calculation
        always uses 3 on the CPU and 4 on the GPU (Integrals.eval_xc_3_spin, Integrals.eval_xc_4_spin_cupy). """
        # if use_gpu:
        #     self.XC_algo = 3
        # else:
        #     self.XC_algo = 2 

        self.debug = False
        """ Turn on printing debug statements """
        self.sortGrids = False
        """ Enable/Disable sorting of DFT grids. Doesn't seem to offer any signficant advantage."""
        self.save_ao_values = save_ao_values
        """ Whether to save atomic orbital (AO) values for reuse during XC evaluation. Improves performance but requires more memory. """
        self.xc_plan = None
        """ The grid partition of XC_algo=3 (CPU) and 4 (GPU) (Integrals.eval_xc_3.XCPlan), built by `scf` and reused
        by DFT_Grad. """
        self.xc_bf_screen = True
        """ Enable screening of basis functions for XC term evaluation to reduce computation time drastically
        (False evaluates every function on every batch/leaf; only for checking the screening). """
        self.threshold_schwarz = 1e-09
        """ Threshold for Schwarz screening of two-electron integrals. Smaller values increase accuracy but reduce sparsity. """
        self.threshold_4c2e = 1e-11
        """ Screening threshold of the Coulomb and exchange matrices built from shell-quartet four-center integrals
        (``isDF=False``: ``direct_scf`` and ``coul_algo`` 1 and 2, with either scheme). A shell quartet is skipped when its Schwarz bound times the largest density-matrix element it couples is
        below this value; ``coul_algo=2`` keeps the blocks whose Schwarz bound exceeds a tenth of it. The default
        keeps the energy within about 1e-10 Ha of the unscreened result. See ``Integrals.jk_4c2e``. """
        self.strict_schwarz = True
        """ If True, enforce stricter Schwarz screening to aggressively eliminate small two-electron integrals. """
        self.cholesky = True
        """ Whether to use Cholesky decomposition for DF (DF_algo 6, 10, 11 and 12): the 2c2e metric is factored
        once per SCF and the fitting coefficients of every iteration come from two triangular solves instead of
        a factorization of the whole metric. On the GPU the factor (cuSOLVER) stays on the device; if the metric
        is not numerically positive definite there, every iteration falls back to an LU solve."""
        self.orthogonalize = True
        """ Apply orthogonalization to the AO basis. Should be True for most standard calculations. """

        self.mo_occupations = None
        """ Molecular orbital occupations. Will be computed during SCF. """
        self.mo_coefficients = None
        """ Molecular orbital coefficients, one orbital per column, in the Cartesian basis functions (in the spherical ones
        with ``sao = True``). Will be computed during SCF. """
        self.mo_energies = None
        """ Molecular orbital energies in Hartree. Will be computed during SCF. """
        self.mo_occupations_alpha = None
        self.mo_occupations_beta = None
        self.mo_coefficients_alpha = None
        self.mo_coefficients_beta = None
        self.mo_energies_alpha = None
        self.mo_energies_beta = None
        """ Occupations (0 or 1), coefficients and energies of the orbitals of the two spins after a spin-polarized
        SCF, which leaves ``mo_occupations``, ``mo_coefficients`` and ``mo_energies`` at None. NumPy arrays, also after a
        calculation on the GPU. """
        self.Total_energy = None
        """ Total energy of the system. Will be computed during SCF. Once the SCF has finished it is the
        energy :meth:`scf` returns, D3 correction (:attr:`Edisp`) included when one is applied. """
        self.J_energy = None
        """ Coulomb energy contribution. Will be computed during SCF. """
        self.XC_energy = None
        """ Exchange-correlation energy contribution. Will be computed during SCF. """
        self.Nuclear_repulsion_energy = None
        """ Nuclear repulsion energy. Will be computed during SCF. """
        self.Kinetic_energy = None
        """ Kinetic energy contribution. Will be computed during SCF. """
        self.Nuc_energy = None
        """ Nuclear potential energy contribution. Will be computed during SCF. """

        self.converged = False
        """ Whether the SCF has converged or not. Will be updated during SCF. """
        self.niter = 0
        """ Number of SCF iterations performed. Will be updated during SCF. """
        self.scf_energies = []
        """ List of SCF energies at each iteration. """

        # CAO or SAO
        self.sao = False
        """ Whether to use SAO basis or CAO basis. Default is CAO basis. """

        self.skala_gpu = skala_gpu
        """Evaluate the Skala neural functional on the GPU while the rest of the SCF stays on the CPU.
        Skala is a PyTorch model and dominates the exchange-correlation cost, so moving just it to the
        device gives most of the speedup without needing PyFock's full CuPy path. Requires a CUDA build
        of PyTorch; ignored for conventional functionals."""

        self.skala_max_points_per_chunk = 250000
        """Upper bound on the grid points the Skala model evaluates in one call, in the SCF and in
        `DFT_Grad`. Peak memory grows linearly with it -- about 26 kB per point on the CPU, autograd graph
        included (skala-1.1: 9.9 GB of process commit for 250 000 points, 3.2 GB for 50 000) -- while the
        result does not change: a chunk holds whole atomic grids, so only the float32 summation order
        inside the model differs (~1e-9 Ha). Lower it when the model runs out of memory, e.g. next to a
        large `max_memory_ints3c2e` on a machine with little RAM; ignored for conventional functionals."""

        self.dispersion = dispersion
        """DFT-D3 dispersion correction (:mod:`pyfock.Dispersion`), added to the total energy after the
        SCF has converged, and its gradient to the forces of `DFT_Grad`. It is a purely geometric, additive
        term and never enters the Kohn-Sham matrix.
        ``None``/``False`` (default) leaves it out; ``True`` uses the parametrisation the functional
        itself declares, which currently means Skala (``'b3lyp5'``); a string names the functional whose
        D3 parameters to use, e.g. ``'pbe'`` or ``'b3lyp'``. Needs ``pip install dftd3``."""

        self.dispersion_version = 'd3bj'
        """Damping function of the D3 correction, ``'d3bj'`` (Becke-Johnson) by default, which is what
        Skala is parametrised with. See :data:`pyfock.Dispersion.DAMPING_VERSIONS`."""

        self.dispersion_atm = False
        """Whether the D3 correction includes the three-body Axilrod-Teller-Muto term. Off by default,
        matching Skala's own reference calculations."""

        self.Edisp = 0.0
        """Dispersion energy of the last :meth:`scf` call in Hartree, 0 when no correction was applied."""

        self.dispersion_method = None
        """D3 parametrisation the last :meth:`scf` call applied -- the functional whose damping parameters
        were used, e.g. ``'b3lyp5'`` for Skala 1.1 -- or None when no correction was applied. Set by the
        SCF from :attr:`dispersion`; `DFT_Grad` reads it to add the matching gradient."""

        self.direct_scf = False
        """ Only relevant for calculations without DF. If True, the 4c2e integrals are recalculated at every SCF iteration.
        Extremely memory efficient. The 4c2e tensor is never stored in memory and is contracted with the density matrix
        (from the second iteration on: with its change since the previous iteration) on the fly to compute the J matrix
        and, for HF and hybrid functionals, the exchange matrix K, with the integral scheme ``scheme_4c2e``; see
        ``Integrals.jk_4c2e``. On the GPU this is always the case (with the scheme 'md')."""

        self.scheme_4c2e = None
        """ Integral scheme of the four-center integrals (``isDF=False``). 'md': the batched McMurchie-Davidson kernels,
        by far the fastest; 'rys': Rys quadrature; 'os': Obara-Saika recurrences. None (default): 'md', or 'os' with
        ``rys=False``. The matrices of the three agree to the screening threshold. On the GPU 'md' stands for the device
        kernels of ``Integrals.jk_4c2e_cupy``; the other two are evaluated on the CPU. """

        self.max_memory_4c2e = None
        """ Memory budget in GB for the stored four-center integrals (``isDF=False`` and ``direct_scf=False``, i.e.
        ``coul_algo`` 1 and 2). When the store would need more, it is not built and the SCF runs with ``direct_scf``
        instead (the output says so; ``self.direct_scf`` itself is left unchanged). None (default): 80% of the memory
        available when the integrals would be stored; 0: always direct. """

        self.coul_algo = 2
        """ Determines the algorithm for working with 4c2e ERIs when ``direct_scf`` is False.
        1: Every unique shell-quartet block (8-fold permutational symmetry, about nao^4/8 doubles) is calculated at
        the beginning and stored in memory. J (and K) are rebuilt from the stored integrals in every iteration.
        2: Only the blocks that pass the Schwarz test are stored, and J (and K) are built from the change of the
        density matrix in every iteration.
        Both support HF and hybrid functionals. The integrals are evaluated (with the scheme ``scheme_4c2e``), stored and
        contracted by ``Integrals.jk_4c2e``, and
        ``threshold_4c2e`` controls the screening. A store larger than ``max_memory_4c2e`` is not built: the SCF
        then runs with ``direct_scf``.
        """

        self.nlc = None
        """ Nonlocal correlation (VV10, rVV10). None (default): the one that belongs to the functional, e.g. VV10 for
        wB97X-V and wB97M-V, rVV10 for SCAN-RVV10. False leaves it out. A tuple ``(kernel, b, C)`` with the kernel
        'vv10' or 'rvv10' adds that term to any other functional, e.g. ``dft.nlc = ('vv10', 5.9, 0.0093)``. """
        self.nlc_grids_level = 1
        """ Level of the grid of the nonlocal correlation, which has a grid of its own: its integrand is much smoother
        than that of the semilocal functionals and its cost grows with the square of the number of points. Level 1 is
        within about 3e-7 Hartree per atom of level 3 (see docs/developers/range_separated_hybrids_and_vv10.md). """
        self.nlc_grids = None
        """ A `Grids` object for the nonlocal correlation instead of the one generated for `nlc_grids_level`. After
        the SCF it holds the grid that was used. """

        # GPU acceleration
        self.use_gpu = use_gpu
        """ Whether to use GPU acceleration or not """
        self.keep_ao_in_gpu = True
        """ Whether to keep the atomic orbitals for XC evaluation in GPU memory or CPU memory. Only relevant if save_ao_values = True. """
        self.use_libxc = False
        """ Whether to use LibXC's version of XC functionals or PyFock implementations. 
        The native set includes the global hybrids B3LYP (402, VWN-RPA as in LibXC/PySCF), B3LYP5 (475) and PBE0 (406),
        and the range-separated hybrids CAM-B3LYP (433), wB97X (464), wB97X-V (466), wB97M-V (531) and others.
        For GPU calculations it is recommended to use PyFock 
        implementation as it avoids CPU-GPU transfers."""
        self.n_streams = 1
        self.n_gpus = 1
        """ Number of GPUs to be used """
        self.free_gpu_mem = False
        """ Whether the GPU memory should be freed by force or not"""
        # Only GPU runs may touch CUDA here: querying the device creates a CUDA
        # context in every process, including CPU-only ones.
        self.max_threads_per_block = 1024
        if use_gpu:
            try:
                self.max_threads_per_block = cuda.get_current_device().MAX_THREADS_PER_BLOCK
            except Exception as error:
                print('Warning: could not query the CUDA device in DFT.__init__ ({}); assuming 1024 threads per block.'.format(error), flush=True)
        
        self.threads_x = int(self.max_threads_per_block/16)
        self.threads_y = int(self.max_threads_per_block/64)
        self.dynamic_precision = bool(use_gpu) # Only for the XC term and the RI-K exchange matrix on the GPU
        """ Whether to use dynamic precision switching for the XC term and, for HF and hybrid functionals, the
        RI-K exchange matrix: both are evaluated in single precision until the relative energy change between two
        iterations falls below 5e-7 and in double precision from there on, so the converged energy is a
        double-precision one (cholesterol/def2-SVP/PBE: within 1e-12 Ha of a pure double-precision run, same
        number of iterations, 1.5x faster; the three-center rows of the exchange are always stored in double
        precision and only the per-iteration contraction changes precision). Default: True for GPU runs, and it
        only applies to them (XC_algo 1 and 3). `scf` turns it off for meta-GGA functionals, whose tau single
        precision does not resolve well enough (about twice as many iterations, and slower than double precision). """
        self.keep_ints3c2e_in_gpu = True
        """ Whether to keep the 3c2e integrals in GPU memory or not. 
        Recommended to keep in GPU memory to avoid CPU-GPU transfers at each iteration."""

        self.rt_tddft = False
        """ Whether to return data needed for efficient real-time TDDFT calculation after the DFT SCF calculation.
        If True, the following additional data will be returned after the SCF calculation: list_nonzero_indices, count_nonzero_indices, list_ao_values, list_ao_grad_values. 
        These are needed for efficient evaluation of the XC term during RT-TDDFT propagation. """
        
    def generate_pyscf_grids(self, gridsLevel=None):
        """
        Generate PySCF grids for the current molecule.

        Parameters
        ----------
        gridsLevel : int, optional
            Requested PySCF grid level. If None, uses `self.gridsLevel`.

        Returns
        -------
        object
            A PySCF grids object with `coords` and `weights` attributes.
        """
        if gridsLevel is None:
            gridsLevel = self.gridsLevel

        try:
            from pyscf import dft as pyscf_dft
            from pyscf import gto as pyscf_gto
        except Exception as exc:
            raise ImportError(
                "PySCF grids were requested (`use_pyscf_grids=True`), but PySCF is not installed."
            ) from exc

        atom_spec = []
        for species, basis_species, coords in zip(
            self.mol.atomicSpecies, self.mol.basisSpecies, self.mol.coords
        ):
            if species.lower() == 'ghost':
                species = 'Ghost-' + basis_species
            atom_spec.append([species, tuple(coords)])

        mol_pyscf = pyscf_gto.Mole()
        mol_pyscf.atom = atom_spec
        mol_pyscf.unit = 'Angstrom'
        mol_pyscf.charge = self.mol.charge
        mol_pyscf.spin = self.mol.nelectrons % 2
        mol_pyscf.basis = 'sto-3g'
        mol_pyscf.cart = not self.sao
        mol_pyscf.build()

        mf = pyscf_dft.rks.RKS(mol_pyscf)
        mf.grids.level = gridsLevel
        mf.grids.build()
        return mf.grids

    @staticmethod
    def _prune_block_cupy(ao, dmat_block, weights, threshold_rho):
        """
        ``|rho * w| >= threshold_rho`` for one block of points, ``rho = sum_ij D_ij ao_mi ao_mj``, with
        every decision equal to the one double precision gives.

        The density is first contracted in single precision (64 times the double-precision rate on
        GeForce cards), together with the bound ``A_m = sum_ij |D_ij| |ao_mi| |ao_mj|``. However the
        sums are ordered, the single-precision result differs from the exact one by at most
        ``(2 n + 5) u A_m`` (``n`` functions, ``u = 2^-24``, input rounding included); points farther
        from the threshold than twice that are decided by it, and only the rest - a vanishing fraction:
        the band is ~1e-4 of the density wide - are contracted again in double precision, as before.
        Used on GPUs whose double precision is slow (GeForce: 3x faster pruning); on an A100, whose single
        precision is only twice as fast, the plain double-precision block is faster.
        """
        a32 = ao.astype(cp.float32)
        d32 = dmat_block.astype(cp.float32)
        rho32 = ((a32 @ d32) * a32).sum(axis=1)
        abs32 = cp.abs(a32)
        bound = ((abs32 @ cp.abs(d32)) * abs32).sum(axis=1)
        w = cp.abs(weights)
        value = cp.abs(rho32.astype(cp.float64)) * w
        band = 2.0 * (2 * ao.shape[1] + 5) * 2.0**-24 * bound.astype(cp.float64) * w
        keep = value - band >= threshold_rho
        undecided = cp.flatnonzero(cp.abs(value - threshold_rho) < band)
        if undecided.size:
            rows = ao[undecided]
            rho = ((rows @ dmat_block) * rows).sum(axis=1)
            keep[undecided] = cp.abs(rho * weights[undecided]) >= threshold_rho
        return keep

    def grid_pruning_mask(self, grids, basis, dmat, threshold_rho=1e-11, blocksize=None, cp_stream=None):
        """Which grid points carry a non-negligible density: |rho * w| >= ``threshold_rho``.

        The points are processed in blocks of ``blocksize``; in each block only the basis functions
        whose radial cutoff reaches it are evaluated (the same screening as the XC term), so the cost is
        far below that of the full AO matrix. Runs on the GPU when `use_gpu` is set (the AO values come
        from the same CUDA kernel the XC term uses), otherwise in the parallel Numba kernels.

        ``blocksize`` defaults to the XC batch size on the GPU (where the larger blocks pay off: fewer,
        bigger kernels) and to 10000 on the CPU. It only decides which basis functions are screened away
        per block, so the mask does not depend on it except for points right at the threshold.

        Returns a NumPy boolean array of length ``len(grids.coords)``.
        """
        if blocksize is None:
            blocksize = int(self.blocksize) if self.use_gpu and self.blocksize else 10000
        coords = grids.coords
        weights = grids.weights
        ngrids = int(coords.shape[0])
        nblocks = ngrids // blocksize
        if not self.use_gpu:
            list_nonzero_indices, count_nonzero_indices = Integrals.bf_val_helpers.nonzero_ao_indices(
                basis, coords, blocksize, nblocks, ngrids)
            bfs_data = Integrals.bf_val_helpers.pack_bfs_data(basis)
            keep = np.ones(ngrids, dtype=bool)
        else:
            # One stream for the CuPy allocations/contractions and the Numba kernels: the screening
            # helper creates a non-blocking stream of its own when given none, which would not
            # synchronize with the kernels launched on the default stream.
            if cp_stream is None:
                cp_stream = cp.cuda.get_current_stream()
            cp_stream.use()
            nb_stream = cuda.external_stream(cp_stream.ptr)
            coords = cp.asarray(coords, dtype=cp.float64)
            weights = cp.asarray(weights, dtype=cp.float64)
            dmat = cp.asarray(dmat, dtype=cp.float64)
            list_nonzero_indices, count_nonzero_indices = Integrals.bf_val_helpers.nonzero_ao_indices_cupy(
                basis, coords, blocksize, nblocks, ngrids, cp_stream)
            bfs_data = [cp.asarray(a) for a in Integrals.bf_val_helpers.pack_bfs_data(basis)]
            keep = cp.ones(ngrids, dtype=cp.bool_)
            threads_per_block = (self.threads_x, self.threads_y)
            # single-precision screen (same decisions, see _prune_block_cupy) only where it is faster
            screen_single = _single_precision_pays_off()

        for iblock in range(nblocks + 1):
            offset = iblock * blocksize
            end = min(offset + blocksize, ngrids)
            if end <= offset:
                continue
            nonzero_indices_block = list_nonzero_indices[iblock][0:count_nonzero_indices[iblock]]
            if nonzero_indices_block.shape[0] == 0:
                keep[offset:end] = False  # no basis function reaches these points: rho = 0
                continue
            coords_block = coords[offset:end]
            if not self.use_gpu:
                ao_value_block = Integrals.bf_val_helpers.eval_bfs(
                    basis, coords_block, parallel=True, non_zero_indices=nonzero_indices_block, bfs_data=bfs_data)
                idx_block = nonzero_indices_block.astype(np.int64)
                rho_block = contract('ij,mi,mj->m', dmat[np.ix_(idx_block, idx_block)],
                                     ao_value_block, ao_value_block)
                keep[offset:end] = np.abs(rho_block * weights[offset:end]) >= threshold_rho
            else:
                nao_block = int(nonzero_indices_block.shape[0])
                ao_value_block = cp.zeros((end - offset, nao_block), dtype=cp.float64)
                blocks_per_grid = ((nao_block + self.threads_x - 1) // self.threads_x,
                                   (end - offset + self.threads_y - 1) // self.threads_y)
                Integrals.bf_val_helpers.eval_bfs_sparse_internal_cuda[blocks_per_grid, threads_per_block, nb_stream](
                    bfs_data[0], bfs_data[1], bfs_data[2], bfs_data[3], bfs_data[4], bfs_data[5], bfs_data[6],
                    coords_block, nonzero_indices_block, ao_value_block)
                idx_block = nonzero_indices_block.astype(cp.int64)
                dmat_block = dmat[cp.ix_(idx_block, idx_block)]
                if screen_single:
                    keep[offset:end] = self._prune_block_cupy(ao_value_block, dmat_block, weights[offset:end],
                                                              threshold_rho)
                else:
                    # rho = sum_ij D_ij ao_mi ao_mj, contracted as the XC term does it
                    rho_block = ((ao_value_block @ dmat_block) * ao_value_block).sum(axis=1)
                    keep[offset:end] = cp.abs(rho_block * weights[offset:end]) >= threshold_rho

        if self.use_gpu:
            cp_stream.synchronize()
            keep = cp.asnumpy(keep)
        return keep

    def nuclear_rep_energy(self, mol=None):
        """
        Compute the nuclear-nuclear repulsion energy.

        Parameters
        ----------
        mol : Molecule, optional
            Molecule object containing nuclear coordinates and charges. 
            If None, uses `self.mol`.

        Returns
        -------
        float
            The nuclear repulsion energy in Hartrees.
        """
        # Nuclear-nuclear energy
        if mol is None: 
            mol = self.mol
    
        e = 0
        for i in range(mol.natoms):
            for j in range(i, mol.natoms):
                if (i!=j):
                    dist = mol.coordsBohrs[i]-mol.coordsBohrs[j]
                    e = e + mol.Zcharges[i]*mol.Zcharges[j]/np.sqrt(np.sum(dist**2))

        return e
        
    # full density matrix for RKS/RHF
    def gen_dm(self, mo_coeff, mo_occ):
        """
        Generate the density matrix from molecular orbital coefficients and occupations.

        Parameters
        ----------
        mo_coeff : ndarray
            Molecular orbital coefficient matrix.

        mo_occ : ndarray
            Array of MO occupation numbers.

        Returns
        -------
        ndarray
            Density matrix (RHF/RKS type).
        """
        mocc = mo_coeff[:,mo_occ>0]
   
        return np.dot(mocc*mo_occ[mo_occ>0], mocc.conj().T)
    
    def getOcc(self, mol=None, energy_mo=None, coeff_mo=None):
        """
        Assign occupation numbers to molecular orbitals based on their energies.

        Parameters
        ----------
        mol : Molecule
            Molecule object to extract the number of electrons.

        energy_mo : ndarray
            Array of MO energies.

        coeff_mo : ndarray
            Array of MO coefficients (not used but kept for compatibility).

        Returns
        -------
        ndarray
            Array of MO occupations (0 or 2 for RHF).
        """
        e_idx = np.argsort(energy_mo)
        e_sort = energy_mo[e_idx]
        nmo = energy_mo.size
        occ_mo = np.zeros(nmo)
        nocc = mol.nelectrons // 2
        occ_mo[e_idx[:nocc]] = 2
        return occ_mo
    
    def gen_dm_cupy(self, mo_coeff, mo_occ):
        """
        Generate the density matrix using CuPy for GPU acceleration.

        Parameters
        ----------
        mo_coeff : cp.ndarray
            Molecular orbital coefficient matrix (on GPU).

        mo_occ : cp.ndarray
            Array of MO occupation numbers (on GPU).

        Returns
        -------
        cp.ndarray
            Density matrix (RHF/RKS type) computed on the GPU.
        """
        mocc = mo_coeff[:,mo_occ>0]
        return cp.dot(mocc*mo_occ[mo_occ>0], mocc.conj().T)
    
    def getOcc_cupy(self, mol=None, energy_mo=None, coeff_mo=None):
        """
        Assign occupation numbers to MOs using CuPy (for GPU-based calculations).

        Parameters
        ----------
        mol : Molecule
            Molecule object to determine number of electrons.

        energy_mo : cp.ndarray
            MO energy array on the GPU.

        coeff_mo : cp.ndarray
            MO coefficients array on the GPU (not used).

        Returns
        -------
        cp.ndarray
            Array of MO occupations (on GPU).
        """
        e_idx = cp.argsort(energy_mo)
        e_sort = energy_mo[e_idx]
        nmo = energy_mo.size
        occ_mo = cp.zeros(nmo)
        nocc = mol.nelectrons // 2
        occ_mo[e_idx[:nocc]] = 2
        return occ_mo
    
    def solve(self, H, S, orthogonalize=False, x=None):
        """
        Solve the generalized or canonical eigenvalue equation.

        Parameters
        ----------
        H : ndarray
            Hamiltonian matrix.

        S : ndarray
            Overlap matrix.

        orthogonalize : bool, optional
            If True, solve using orthogonalized basis.

        x : ndarray, optional
            Transformation matrix (if already computed).

        Returns
        -------
        tuple of (ndarray, ndarray)
            Eigenvalues and eigenvectors of the system.
        """
        if not orthogonalize:
            #Solve the generalized eigenvalue equation HC = SCE
            eigvalues, eigvectors = scipy.linalg.eigh(H, S)
            
        else:
            if x is None:
                eig_val_s, eig_vec_s = scipy.linalg.eigh(S)
                # Removing the eigenvectors assoicated to the smallest eigenvalue.
                x = eig_vec_s[:,eig_val_s>1e-7] / np.sqrt(eig_val_s[eig_val_s>1e-7])
            xHx = x.T @ H @ x
            #Solve the canonical eigenvalue equation HC = CE
            eigvalues, eigvectors = scipy.linalg.eigh(xHx, driver='evd')
            eigvectors = np.dot(x, eigvectors)

        idx = np.argmax(np.abs(eigvectors.real), axis=0)
        eigvectors[:,eigvectors[idx,np.arange(len(eigvalues))].real<0] *= -1
        return eigvalues, eigvectors # E, C
    
    @staticmethod
    def orthogonalizer_cupy(S):
        """Canonical orthogonalizer ``x`` of the overlap matrix ``S`` (CuPy): eigenvectors of ``S`` with
        eigenvalues above 1e-7, scaled by the inverse square roots of those eigenvalues."""
        eig_val_s, eig_vec_s = cp.linalg.eigh(S)
        # Removing the eigenvectors assoicated to the smallest eigenvalue.
        return eig_vec_s[:,eig_val_s>1e-7] / cp.sqrt(eig_val_s[eig_val_s>1e-7])

    def solve_cupy(self, H, S, orthogonalize=True, x=None):
        """
        Solve the generalized eigenvalue problem using CuPy (GPU).

        Parameters
        ----------
        H : cp.ndarray
            Hamiltonian matrix (on GPU).

        S : cp.ndarray
            Overlap matrix (on GPU).

        orthogonalize : bool, optional
            If True, solve using orthogonalized basis.

        x : cp.ndarray, optional
            The orthogonalizer of ``S`` (:meth:`orthogonalizer_cupy`), when the caller has it already;
            the SCF computes it once instead of diagonalizing the overlap matrix in every iteration.

        Returns
        -------
        tuple of (cp.ndarray, cp.ndarray)
            Eigenvalues and eigenvectors (on GPU).
        """
        if x is None:
            x = self.orthogonalizer_cupy(S)
        xhx = x.T @ H @ x
        #Solve the canonical eigenvalue equation HC = SCE
        eigvalues, eigvectors = cp.linalg.eigh(xhx)
        eigvectors = cp.dot(x, eigvectors)

        idx = cp.argmax(cp.abs(eigvectors.real), axis=0)
        eigvectors[:,eigvectors[idx,cp.arange(len(eigvalues))].real<0] *= -1
        return eigvalues, eigvectors # E, C
    

    def getCoreH(self, mol=None, basis=None):
        """
        Compute the core Hamiltonian matrix (T + V).

        Parameters
        ----------
        mol : Molecule, optional
            Molecule object.

        basis : Basis, optional
            Basis set object.

        Returns
        -------
        ndarray
            Core Hamiltonian matrix.
        """
        #Get the core Hamiltonian
        if mol is None:
            mol = self.mol
        if basis is None:
            basis = self.basis
        Vmat = Integrals.nuc_mat_symm(basis, mol)
        Tmat = Integrals.kin_mat_symm(basis)
        H = Vmat + Tmat
        if getattr(basis, 'has_ecp', False):
            H = H + Integrals.ecp_mat_symm(basis)

        return H


    def guessCoreH(self, mol=None, basis=None, Hcore=None, S=None):
        """
        Generate a guess density matrix using the core Hamiltonian.

        Parameters
        ----------
        mol : Molecule, optional
            Molecule object.

        basis : Basis, optional
            Basis set.

        Hcore : ndarray, optional
            Core Hamiltonian. If None, it will be computed.

        S : ndarray, optional
            Overlap matrix. If None, it will be computed.

        Returns
        -------
        ndarray
            Initial guess density matrix.
        """
        #Get a guess for the density matrix using the core Hamiltonian
        if mol is None:
            mol = self.mol
        if basis is None:
            basis = self.basis
        if Hcore is None:
            Hcore = self.getCoreH(mol, basis)
        if S is None:
            S = Integrals.overlap_mat_symm(basis)

        if self.use_gpu:
            eigvalues, eigvectors = self.solve_cupy(Hcore, S)
        else:
            eigvalues, eigvectors = scipy.linalg.eigh(Hcore, S)
        if self.use_gpu:
            if isinstance(eigvalues, cp.ndarray):
                eigvalues = eigvalues.get()
            if isinstance(eigvectors, cp.ndarray):
                eigvectors = eigvectors.get()
        idx = np.argmax(abs(eigvectors.real), axis=0)
        eigvectors[:,eigvectors[idx,np.arange(len(eigvalues))].real<0] *= -1
        mo_occ = self.getOcc(mol, eigvalues, eigvectors)
        # print(mo_occ)
        dmat = self.gen_dm(eigvectors, mo_occ)

        return dmat
    

    def guessSANO(self, mol=None, basis=None, Hcore=None, S=None, verbose=True):
        """
        Generate the SANO guess density matrix: superposition of spherically averaged
        free-atom densities, taken from the atomic natural orbitals of the ANO-RCC-MB
        minimal basis and projected onto the calculation basis (see ``pyfock.Guess``).

        Falls back to the core-Hamiltonian guess (with a warning) for elements beyond Cm
        or ECP core sizes without a tabulated shell structure.

        Parameters
        ----------
        mol : Mol, optional
            Molecule object (default: ``self.mol``).
        basis : Basis, optional
            Basis set (default: ``self.basis``).
        Hcore : ndarray, optional
            Core Hamiltonian, only used for the core-guess fallback.
        S : ndarray, optional
            Overlap matrix (CAO). A NumPy array is used as is; a CuPy array (GPU calculations) also
            moves the dense algebra of the guess to the device. Recomputed when not given.
        verbose : bool, optional
            Print a summary of the guess and the references to cite.

        Returns
        -------
        ndarray
            Guess density matrix in the CAO representation.
        """
        if mol is None:
            mol = self.mol
        if basis is None:
            basis = self.basis
        # A NumPy S is used as is, a CuPy S (GPU calculation) moves the dense algebra of the guess to
        # the device; anything else is recomputed on the host.
        S_in = S if isinstance(S, np.ndarray) or (CUPY_AVAILABLE and isinstance(S, cp.ndarray)) else None
        try:
            dmat, info = Guess.sano_dmat(mol, basis, S=S_in)
        except ValueError as exc:
            print('\nWARNING: SANO initial guess not available (' + str(exc) + ')')
            print('Falling back to the core-Hamiltonian guess.\n', flush=True)
            self.guess_info = None
            return self.guessCoreH(mol, basis, Hcore=Hcore, S=S)
        self.guess_info = info
        """ Details of the SANO starting density: elements, numbers of electrons, minimal basis and time. None if the
        core-Hamiltonian guess was used instead. """
        if verbose:
            self._print_sano_summary(info)
        return dmat

    def _forget_spin_results(self):
        """Remove what an earlier spin-polarized SCF has left on the object."""
        self.nalpha = self.nbeta = self.dmat_alpha = self.dmat_beta = self._total_of_spins = self.S2 = None
        self.atomic_charges = self.atomic_spin_populations = None
        self.mo_occupations_alpha = self.mo_occupations_beta = None
        self.mo_coefficients_alpha = self.mo_coefficients_beta = None
        self.mo_energies_alpha = self.mo_energies_beta = None

    @staticmethod
    def _print_sano_summary(info):
        """Print what the SANO guess was made of (``info`` of :func:`pyfock.Guess.sano_dmat`) and what to cite."""
        print('\nInitial guess: SANO (superposition of atomic natural-orbital densities)')
        print('  Spherically averaged atomic densities from the ' + info['minimal_basis']
              + ' natural orbitals for ' + ', '.join(info['species'])
              + ', projected onto the calculation basis'
              + (' and renormalized.' if info['renormalized'] else '.'))
        if info['nelectrons'] > 0:
            print('  Electrons in the guess density: ' + format(info['nelectrons_guess'], '.4f')
                  + ' of ' + str(info['nelectrons']) + ' (the calculation basis represents '
                  + format(100.0 * info['nelectrons_projected'] / info['nelectrons'], '.2f')
                  + '% of the atomic natural orbitals)')
        print('  Time taken: ' + str(round(info['time'], 3)) + ' seconds.')
        print(Guess.sano_citation_text(info['nuclear_charges']))
        print('', flush=True)

    def guess_dmat(self, mol=None, basis=None, Hcore=None, S=None):
        """
        Initial density matrix according to ``self.dmat_guess_method``
        ('core' or 'sano'), in the CAO representation.
        """
        method = str(self.dmat_guess_method).strip().lower()
        if method in ('core', 'hcore', '1e'):
            return self.guessCoreH(mol, basis, Hcore=Hcore, S=S)
        if method == 'sano':
            return self.guessSANO(mol, basis, Hcore=Hcore, S=S)
        raise ValueError("Unknown dmat_guess_method '" + str(self.dmat_guess_method)
                         + "'. Available: 'core', 'sano'.")

    def DIIS(self,S,D,F):
        """
        Perform Direct Inversion in the Iterative Subspace (DIIS) to improve SCF convergence.

        Adapted from
        ----------
        McMurchie-Davidson project:
        https://github.com/jjgoings/McMurchie-Davidson
        Licensed under the BSD-3-Clause license

        Parameters
        ----------
        S : ndarray
            Overlap matrix.

        D : ndarray
            Density matrix.

        F : ndarray
            Fock matrix.

        Returns
        -------
        ndarray
            DIIS-extrapolated Fock matrix.
        """
        FDS =   dot([F,D,S])
        # SDF =   np.conjugate(FDS).T 
        errVec = FDS - np.conjugate(FDS).T 
        self.KSmats.append(F)
        self.errVecs.append(errVec) 
        nKS = len(self.KSmats)
        if nKS > self.diisSpace:
            self.KSmats.pop(0) 
            self.errVecs.pop(0)
            nKS = nKS - 1
        B = np.zeros((nKS + 1,nKS + 1)) 
        B[-1,:] = B[:,-1] = -1.0
        B[-1,-1] = 0.0
        # B is symmetric
        for i in range(nKS):
            for j in range(i+1):
                B[i,j] = B[j,i] = np.real(np.vdot(self.errVecs[i], self.errVecs[j]))  # = trace(err_i^H err_j)
        
                                                    
        residual = np.zeros((nKS + 1, 1))
        residual[-1] = -1.0
        try:
            weights = scipy.linalg.solve(B,residual)
        except np.linalg.LinAlgError:
            # The error vectors are linearly dependent, e.g. all zero when the SCF has converged in its
            # first step (H2 in a minimal basis): there is nothing to extrapolate.
            return F

        # weights is 1 x numFock + 1, but first numFock values
        # should sum to one if we are doing DIIS correctly
        assert np.isclose(sum(weights[:-1]),1.0)

        F = np.zeros(F.shape)
        for i, KS in enumerate(self.KSmats):
            weight = weights[i]
            F += numexpr.evaluate('(weight * KS)')

        return F 
    
    def DIIS_cupy(self,S,D,F):
        """
        Perform DIIS on GPU using CuPy to accelerate SCF convergence.

        Adapted from
        ----------
        McMurchie-Davidson project:
        https://github.com/jjgoings/McMurchie-Davidson
        Licensed under the BSD-3-Clause license

        Parameters
        ----------
        S : cp.ndarray
            Overlap matrix (on GPU).

        D : cp.ndarray
            Density matrix (on GPU).

        F : cp.ndarray
            Fock matrix (on GPU).

        Returns
        -------
        cp.ndarray
            DIIS-extrapolated Fock matrix (on GPU).
        """
        FDS =   F @ D @ S
        errVec = FDS - cp.conjugate(FDS).T 
        self.KSmats.append(F)
        self.errVecs.append(errVec) 
        nKS = len(self.KSmats)
        if nKS > self.diisSpace:
            self.KSmats.pop(0) 
            self.errVecs.pop(0)
            nKS = nKS - 1
        B = np.zeros((nKS + 1,nKS + 1))
        B[-1,:] = B[:,-1] = -1.0
        B[-1,-1] = 0.0
        # B is symmetric. trace(e_i^H e_j) is the elementwise inner product of the two error matrices:
        # n^2 operations, where forming the matrix product first costs 2 n^3 (one GEMM per pair of
        # stored error vectors and iteration, seconds per SCF on a GPU with slow double precision).
        # It is summed row by row and then over the rows (_inner_product_cupy): a reduction of the whole
        # matrix to one number runs in a single thread block when CuPy has no CUB, and was slower than
        # the GEMM on an A100.
        for i in range(nKS):
            for j in range(i+1):
                B[i,j] = B[j,i] = _inner_product_cupy(self.errVecs[i], self.errVecs[j])

        residual = np.zeros((nKS + 1, 1))
        residual[-1] = -1.0
        weights = np.linalg.solve(B,residual)

        # weights is 1 x numFock + 1, but first numFock values
        # should sum to one if we are doing DIIS correctly
        assert np.isclose(weights[:-1].sum(),1.0)

        F = cp.zeros(F.shape)
        for i, KS in enumerate(self.KSmats):
            F += float(weights[i, 0]) * KS

        return F

    def scf(self):
        """
        Run the SCF calculation with the settings of this object.

        The steps are: one-electron integrals, starting density, integration grid, three-center integrals (or the
        preparation of the four-center ones), then the iterations until the energy changes by less than ``conv_crit``.
        In every iteration the Coulomb matrix, the exact exchange (for hybrids) and the exchange-correlation matrix of
        the density give a new Kohn-Sham matrix, which DIIS combines with the previous ones and whose eigenvectors
        give the next density. A D3 correction is added at the end.

        The energies, orbitals and other results are attributes of this object afterwards.

        If the iterations run out, a message is printed, the last energy is returned and ``converged`` is False.

        Returns
        -------
        energy : float
            Total energy in Hartree.
        dmat : numpy.ndarray, shape (nbf, nbf)
            Density matrix in the Cartesian basis functions, also with ``sao = True``. A spin-polarized calculation
            returns two instead: ``(energy, dmat_alpha, dmat_beta)``.
        """
        #### Timings
        duration1e = 0
        durationDIIS = 0
        durationAO_values = 0
        durationCoulomb = 0
        durationgrids = 0
        durationItr = 0
        durationxc = 0
        durationXCpreprocessing = 0
        durationDF = 0
        durationK = 0
        dmat_factor = None  # (nao, nocc) factor of dmat from the last diagonalization (exact exchange, density on the grid)
        durationKS = 0
        durationSCF = 0
        durationgrids_prune_rho = 0
        durationSchwarz = 0
        duration2c2e = 0
        durationDF_coeff = 0
        durationDF_gamma = 0
        durationDF_Jtri = 0
        durationDF_cholesky = 0
        startSCF = timer()    

        mol = self.mol
        basis = self.basis
        dmat = self.dmat
        xc = self.xc
        conv_crit = self.conv_crit
        max_itr = self.max_itr
        ncores = self.ncores
        grids = self.grids
        gridsLevel = self.gridsLevel
        isDF = self.isDF
        auxbasis = self.auxbasis
        rys = self.rys
        DF_algo = self.DF_algo
        blocksize = self.blocksize
        XC_algo = self.XC_algo
        debug = self.debug
        sortGrids = self.sortGrids
        save_ao_values = self.save_ao_values
        xc_bf_screen = self.xc_bf_screen
        threshold_schwarz = self.threshold_schwarz
        strict_schwarz = self.strict_schwarz
        cholesky = self.cholesky
        orthogonalize = self.orthogonalize
        direct_scf = self.direct_scf
        coul_algo = self.coul_algo

        # Spin polarization: from here on only the SCF loop itself (SCF_spin.run_scf) differs.
        spin = SCF_spin.spin_setup(self)
        spin_polarized = spin is not None
        if spin_polarized:
            if self.rt_tddft:
                raise NotImplementedError('rt_tddft is only available for closed-shell calculations.')
            if XC_algo not in (None, 3, 4):
                print('Spin-polarized calculations use XC_algo=3 on the CPU and XC_algo=4 on the GPU instead of XC_algo='
                      + str(XC_algo) + '.', flush=True)
                XC_algo = self.XC_algo = None
        else:
            self._forget_spin_results()
            if isinstance(dmat, (tuple, list)):
                dmat = dmat[0] + dmat[1]    # the density of a spin-polarized calculation

        if isDF==False:
            strict_schwarz = False
        # Skala, the neural functional, is not a LibXC functional: it resolves to a loaded TorchScript
        # model rather than to a list of functional IDs, and is evaluated by its own driver further down.
        # `xc` therefore stays the name string and the LibXC resolution below is skipped.
        skala = None
        if XC.is_skala(xc):
            xc = XC.canonical_skala_name(xc)
            # On a GPU run the model goes to the device along with everything else; on a CPU run
            # skala_gpu moves just the model, which is where nearly all of Skala's cost sits.
            # Without CuPy or a CUDA device the SCF falls back to the CPU further down, so the model stays on
            # the CPU too.
            scf_on_gpu = bool(self.use_gpu) and gpu_available()
            skala_on_gpu = scf_on_gpu or bool(self.skala_gpu)
            skala = XC.load_skala(xc, use_gpu=skala_on_gpu)
            if scf_on_gpu:
                print('\nSkala will be evaluated on the GPU, like the rest of the SCF '
                      '(Integrals.eval_xc_skala_cupy).', flush=True)
            elif self.skala_gpu:
                print('\nSkala will be evaluated on the GPU (skala_gpu=True); the rest of the SCF '
                      'runs on the CPU.', flush=True)
        self.skala = skala

        # D3 dispersion parameters. True means "whatever the functional itself declares" (Skala 1.1
        # declares 'b3lyp5'); a string names the functional whose D3 parameters to use.
        dispersion_method = None
        if self.dispersion:
            if self.dispersion is True:
                dispersion_method = skala.d3_settings() if skala is not None else None
                if dispersion_method is None:
                    raise ValueError(
                        'dispersion=True asks for the D3 parametrisation declared by the functional, '
                        'but ' + str(xc) + ' does not declare one. Name the parametrisation explicitly '
                        "instead, e.g. dispersion='pbe'.")
            else:
                dispersion_method = str(self.dispersion)
            # Fail now rather than after a converged SCF: the correction itself is only evaluated at
            # the very end, so a missing dftd3 would otherwise waste the whole calculation.
            from . import Dispersion as _Dispersion
            _Dispersion.d3_energy(mol, dispersion_method, version=self.dispersion_version,
                                  atm=self.dispersion_atm)

        if xc != 'HF' and skala is None:
            if self.use_libxc:
                import pylibxc
            if isinstance(xc, list):
                if all(isinstance(v, str) for v in xc):
                    xc = [XC.get_functional_id(name) for name in xc]  # ['LDA_X', 'LDA_C_VWN'] → [1, 7]
            elif isinstance(xc, str):
                xc = XC.resolve_functional(xc)  # 'LDA' → [1, 7]

            # if isinstance(xc, list):
            #     if all(isinstance(v, int) for v in xc):
            #         if any(XC.get_family(v)==4 for v in xc):
            #             native_ids = set(XC.get_implemented_ids())
            #             if not self.use_libxc and not all(v in native_ids for v in xc):
            #                 self.use_libxc = True
            #                 print('Meta-GGA functionals are currently supported only through pylibxc. Turning on pylibxc support.', flush=True)
            #                 import pylibxc
            if isinstance(xc, list) and all(isinstance(v, int) for v in xc):
                if self.use_libxc and any(XC.is_pyfock_only(v) for v in xc):
                    print('This functional is not part of LibXC: using the native implementation.', flush=True)
                    self.use_libxc = False
                native_ids = set(XC.get_implemented_ids())
                missing = [v for v in xc if v not in native_ids]
                if missing:
                    if not self.use_libxc:
                        self.use_libxc = True
                        print(
                            f"Functionals {missing} are not implemented natively. "
                            "Switching to pylibxc.",
                            flush=True
                        )
                        import pylibxc

        # Fraction of exact (Hartree-Fock) exchange: 1 for HF, the hybrid coefficient for a
        # global hybrid functional (e.g. 0.2 for B3LYP, 0.25 for PBE0), 0 for pure functionals.
        # The exchange matrix of a range-separated hybrid is exx_coef K[1/r] + exx_coef_lr K[erf(omega r)/r]:
        # exx_coef is then the fraction at short range and exx_coef + exx_coef_lr the one at long range.
        exx_coef = 0.0
        exx_coef_lr = 0.0
        exx_omega = 0.0
        nlc = None      # (kernel, b, C) of the nonlocal correlation
        if xc == 'HF':
            exx_coef = 1.0
        elif skala is not None:
            exx_coef = 0.0  # Skala is a pure semilocal functional: no exact-exchange admixture.
        else:
            if isinstance(xc, (tuple, np.ndarray)):
                xc = list(xc)
            if isinstance(xc, list) and all(isinstance(v, (int, np.integer)) for v in xc):
                xc = [int(v) for v in xc]
            if not (isinstance(xc, list) and len(xc) in (1, 2) and all(isinstance(v, int) for v in xc)):
                raise ValueError(f'Cannot interpret the functional specification {xc!r}: expected a name, '
                                 'one xc functional ID, or an [exchange, correlation] pair of IDs.')
            exx_short, exx_long, exx_omega = XC.get_exact_exchange(xc, self.use_libxc)
            exx_coef = exx_short
            exx_coef_lr = exx_long - exx_short if exx_omega > 0 else 0.0
            nlc = XC.get_nonlocal_correlation(xc, self.use_libxc)
        if self.nlc is not None:
            if self.nlc is not False and (xc == 'HF' or skala is not None):
                raise ValueError('The nonlocal correlation (nlc) can only be added to a semilocal or hybrid functional.')
            nlc = None if self.nlc is False else (str(self.nlc[0]).lower(), float(self.nlc[1]), float(self.nlc[2]))
        if spin_polarized and xc != 'HF' and skala is None:
            # Raises an error that names the functional if it is not available with spin polarization.
            polarized_by_libxc = [fn.get_number() for _, fn, _ in Integrals.spin_functionals(xc, self.use_libxc)[1]]
            if polarized_by_libxc and not self.use_libxc:
                print('Functionals ' + str(polarized_by_libxc) + ' have no native spin-polarized version yet: pylibxc '
                      'evaluates them.', flush=True)
        has_exx = exx_coef != 0 or exx_coef_lr != 0
        self.exx_coef = exx_coef
        """ Share of exact exchange in the functional of the last `scf()`: 0.2 for B3LYP, 1 for Hartree-Fock, 0 without.
        For a range-separated hybrid the share at short range. """
        self.exx_coef_lr = exx_coef_lr
        """ What a range-separated hybrid adds to ``exx_coef`` at long range, where the share of exact exchange is
        ``exx_coef + exx_coef_lr``. 0 for all other functionals. """
        self.exx_omega = exx_omega
        """ Range-separation parameter omega in 1/Bohr: how fast short range turns into long range. """
        self.nlc_parameters = nlc
        """ The nonlocal correlation of the last `scf()` as ``(kernel, b, C)``, or None. See the attribute ``nlc``. """
        if isDF and self.auxbasis is getattr(self, '_default_auxbasis', None):
            # The default auxiliary basis follows the functional, which may have been set after the
            # object was created: J+K fitting when exact exchange is density-fitted too.
            auxbasis_name = 'def2-universal-jkfit' if has_exx else 'def2-universal-jfit'
            if auxbasis_name != self._default_auxbasis_name:
                self.auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=auxbasis_name)})
                self._default_auxbasis = self.auxbasis
                self._default_auxbasis_name = auxbasis_name
            auxbasis = self.auxbasis
        if exx_coef > 0 and isDF and DF_algo == 12:
            # The far field of DF_algo=12 replaces whole (ij|P) blocks by multipole expansions,
            # while RI exact exchange contracts the blocks themselves. Fall back to the near-field
            # algorithm, which is DF_algo=12 without the far field.
            print('RI exact exchange (HF and hybrid functionals) needs the complete three-center '
                  'blocks: using DF_algo=11 instead of the default DF_algo=12.', flush=True)
            DF_algo = 11
        if exx_coef > 0 and isDF and DF_algo not in (1, 2, 3, 11):
            print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            print('ERROR: RI exact exchange (HF and hybrid functionals) is currently implemented only for DF_algo=1, 2, 3, or 11!')
            print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            exit()
        if exx_coef > 0 and isDF and self.use_gpu and DF_algo != 11:
            print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            print('ERROR: RI exact exchange (HF and hybrid functionals) on the GPU is implemented for DF_algo=11 (and the default 12, which falls back to 11) only!')
            print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            exit()
        if xc != 'HF' and skala is None and (has_exx or len(xc) == 1):
            # The semilocal part of a hybrid (or any single xc functional ID) is a sum of components:
            # supported by the functional-list drivers eval_xc_2 and eval_xc_3 (CPU) and eval_xc_3_cupy and
            # eval_xc_4_cupy (GPU).
            if (XC_algo not in (None, 3, 4)) if self.use_gpu else (XC_algo not in (None, 2, 3)):
                print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                print('ERROR: Hybrid functionals (and single xc functional IDs) are currently supported only with XC_algo=2 or 3 on the CPU and XC_algo=3 or 4 on the GPU!')
                print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                exit()


        print_pyfock_logo()
        print_scientist()
        print('\n\nNumber of atoms: ', mol.natoms)
        print('\n\nNumber of basis functions or Cartesian atomic orbitals (6d, 10f, 15g and so on): ', basis.bfs_nao)
            
        if isDF:
            if auxbasis is getattr(self, '_default_auxbasis', None):
                print('\n\nAuxiliary basis (default for this functional): ', self._default_auxbasis_name)
            print('\n\nNumber of auxiliary basis functions (in Cartesian atomic orbital basis): ', auxbasis.bfs_nao)
        if spin_polarized:
            print('\n\n' + spin.describe())
        print("\n" + "="*70 + "\n")

        print_sys_info()
        print("\n" + "="*70 + "\n")
        #### Set number of cores
        numba.set_num_threads(ncores)
        os.environ['RAYON_NUM_THREADS'] = str(ncores)
        # Cap the numpy/scipy BLAS pools at ncores for the whole SCF. If the caller set
        # OPENBLAS_NUM_THREADS etc. after numpy was already imported, numpy's BLAS would
        # otherwise keep all cores and contend with the Numba and Accelerate threads.
        blas_limiter = threadpool_limits(limits=ncores, user_api='blas')
        
        print('Running DFT using '+str(numba.get_num_threads())+' threads for Numba.\n\n', flush=True)
        if grids is None:
            sortGrids = True
        # CuPy can be installed without a usable device, e.g. on the CPU nodes of a cluster.
        if self.use_gpu and CUPY_AVAILABLE and not gpu_available():
            print('GPU acceleration requested but cannot be enabled as no CUDA device is available. '
                  'The calculation runs on the CPU.', flush=True)
            self.use_gpu = False
        if CUPY_AVAILABLE:
            if self.use_gpu:
                print('GPU acceleration is enabled.', flush=True)
                print('GPU(s) information:')
                # print(cp.cuda.Device.mem_info())
                # print(cuda.detect())
                print('Max threads per block supported by the GPU: ', cuda.get_current_device().MAX_THREADS_PER_BLOCK, flush=True)
                print('The user has specified to use '+str(self.n_gpus)+' GPU(s).')
            
                # For CUDA computations
                threads_per_block = (self.threads_x, self.threads_y)
                print('Threads per block configuration for the XC term: ', threads_per_block, flush=True)
                print('Threads per block configuration for the all other calculations: ', (32, 32), flush=True)
                # Meta-GGAs need tau = 1/2 sum |grad phi|^2, which single precision resolves badly: r2SCAN
                # then takes about twice as many iterations and ends up slower than plain double precision
                # (H2O 8 -> 19, decane 9 -> 19 iterations, ~2x wall time), with energies that vary by 1e-9 Ha
                # between runs. The default therefore switches itself off for them.
                dynamic_precision = self.dynamic_precision
                if dynamic_precision and skala is not None:
                    print('\n\nSkala is a float64 model, so the XC term cannot be evaluated in single')
                    print('precision; dynamic precision is disabled.', flush=True)
                    dynamic_precision = False
                if dynamic_precision and xc != 'HF' and XC.xc_semilocal_family(xc, self.use_libxc) == 4:
                    print('\n\nDynamic precision is not used for meta-GGA functionals: single precision resolves')
                    print('tau too poorly and the SCF then needs about twice as many iterations.', flush=True)
                    dynamic_precision = False
                # What the precision switch applies to: the XC term and, for HF and hybrids, the RI-K exchange
                # contraction (Integrals.df_algo11_exchange_cupy; the stored rows stay in double precision).
                dyn_terms = ('the XC term' if not has_exx else
                             ('the RI-K exchange matrix' if xc == 'HF' else 'the XC term and the RI-K exchange matrix'))
                if dynamic_precision:
                    print('\n\nWill use dynamic precision (the default for GPU runs; set dynamic_precision=False to disable).')
                    print('This means that ' + dyn_terms + ' will be evaluated in single precision until the ')
                    print('relative energy difference b/w successive iterations is less than 5.0E-7,')
                    print('and in double precision from there on, so the converged energy is a double precision one.')
                    precision_XC = cp.float32
                else:
                    precision_XC = cp.float64

                if XC_algo is None:
                    # compact k-d tree leaves of the grid, batched GEMMs (Integrals.eval_xc_4_cupy)
                    XC_algo = 4
                    self.XC_algo = 4
                if blocksize is None:
                    blocksize = 20480
                streams = []
                nb_streams = []
                for i in range(self.n_gpus):
                    cp.cuda.Device(i).use()
                    cp_stream = cp.cuda.Stream(non_blocking = True)
                    nb_stream = cuda.external_stream(cp_stream.ptr)
                    streams.append(cp_stream)
                    nb_streams.append(nb_stream)
                # Switch back to main GPU
                cp.cuda.Device(0).use()
                streams[0].use()
                

        else:
            if self.use_gpu:
                print('GPU acceleration requested but cannot be enabled as Cupy is not installed.', flush=True)
                self.use_gpu = False


        if spin_polarized and self.use_gpu and XC_algo != 4:
            # two spin densities have one GPU algorithm (Integrals.eval_xc_4_spin_cupy)
            print('Spin-polarized calculations use XC_algo=4 on the GPU instead of XC_algo=' + str(XC_algo) + '.', flush=True)
            XC_algo = self.XC_algo = 4
        if XC_algo is None and not self.use_gpu:
            XC_algo = 3
            self.XC_algo = 3
        if XC_algo == 4 and not self.use_gpu:
            print('XC_algo=4 is the GPU algorithm; on the CPU its counterpart XC_algo=3 is used.', flush=True)
            XC_algo = 3
            self.XC_algo = 3
        if blocksize is None and not self.use_gpu:
            blocksize = 5000

        
        if strict_schwarz:
            if not (DF_algo in (6, 10, 11, 12)):
                print('Warning: The stricter variation of Schwarz screening is only compatible with DF algo #6, #10, #11 or #12 so turning it off.')
                strict_schwarz = False
        if cholesky:
            if not (DF_algo in (6, 10, 11, 12)):
                print('Warning: The Cholesky decomposition of 2c2e integrals is only compatible with DF algo #6, #10, #11 or #12 so turning it off.')
                cholesky = False
        if cholesky and self.use_gpu and DF_algo == 6:
            print('Warning: DF algo #6 has no GPU version of the Cholesky solve, so turning it off.')
            cholesky = False
        if save_ao_values:
            if self.use_gpu and (XC_algo != 4 or skala is not None):
                print('Warning: AO values and gradients caching is only supported by XC_algo=4 on the GPU. Turning it off')
                save_ao_values = False
            
        
        if self.sao:
            print('\n\nSpherical Atomic Orbitals (5d, 7f, 10g...) are being used!\n\n')
            # The Schwarz threshold is used as requested. (Earlier versions forced 1e-11/1e-10
            # here to hide an inconsistency between the SAO 3c2e kernel and the sparse
            # storage bookkeeping of DF_algo=10; the screening is now shell-consistent.)
            # Get the CAO to SAO transformation matrix
            c2sph_mat = basis.cart2sph_basis() # CAO --> SAO
            # Calculate the pseudoinverse transformation matrix 
            sph2c_mat_pseudo = basis.sph2cart_basis() # SAO --> CAO
            if self.use_gpu:
                c2sph_mat_cp = cp.asarray(c2sph_mat, dtype=cp.float64)
                sph2c_mat_pseudo_cp = cp.asarray(sph2c_mat_pseudo, dtype=cp.float64)
                streams[0].synchronize()
                cp.cuda.Stream.null.synchronize()
            print('\n\nNumber of Spherical atomic orbitals (5d, 7f, 10g and so on): ', c2sph_mat.shape[0])
        else:
            print('\n\nCartesian Atomic Orbitals (6d, 10f, 15g...) are being used!\n\n')
                

        eigvectors = None
        # DF_algo = 1 # Worst algorithm for more than 500 bfs/auxbfs (requires 2x mem of 3c2e integrals and a large prefactor)
        # DF_algo = 2 # Sligthly better (2x memory efficient) algorithm than above (requires 1x mem of 3c2e integrals and a large prefactor)
        # DF_algo = 3 # Memory effcient without any prefactor. (Can easily be converted into a sparse version, unlike the others) (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        # DF_algo = 4 (no longer works or maintained) # Same as 3, except now we use triangular version of ints3c2e to save on memory
        # DF_algo = 5 (no longer works or maintained) # Same as 4 in terms of memory requirements, however faster in performance due to the use of Schwarz screening.
        # DF_algo = 6 (no longer works or maintained) # Much cheaper than 4 and 5 in terms of memory requirements because the indices of significant (ij|P) are efficiently calculated without duplicates/temporary arrays. 
        #               The speed maybe same or just slightly slower. 
        # DF_algo = 7 (no longer works or maintained) # The significant indices (ij|P) are stored even more efficiently by using shell indices instead of bf indices.
        # DF_algo = 8 (no longer works or maintained) # Similar to 6, except that here the significant indices are not stored resulting in 50% memory savings. The drawback is that it only works in serial which is useful for Google colab or Kaggle perhaps.
        # DF_algo = 9 (no longer works or maintained) # 
        # DF_algo = 11 # Shell-blocked Rys evaluation with block-sparse storage and a memory budget (CPU/GPU).
        # DF_algo = 12 # DF_algo=11 for the near field plus multipole expansions for the far-field three-center integrals (CPU/GPU).
        # DF_algo = 10 # Previous default: Similar to 8, but parallelized with the use of Cholesky decomposition for the 2c2e integrals which results in further memory savings and speed up.

        V_ecp = None
        if not strict_schwarz: # If a stricter variant of Schwarz screening is not requested
            start1e = timer()
            print('\nCalculating one electron integrals...\n\n', flush=True)
            # One electron integrals
            if not self.use_gpu:
                S = Integrals.overlap_mat_symm(basis)
                V = Integrals.nuc_mat_symm(basis, mol)
                T = Integrals.kin_mat_symm(basis)
                if getattr(basis, 'has_ecp', False):
                    print('Calculating ECP integrals...', flush=True)
                    V_ecp = Integrals.ecp_mat_symm(basis)
                    # V_ecp = Integrals.ecp_mat_symm_test(basis)
                # Core hamiltonian
                H = T + V
                if V_ecp is not None:
                    H = H + V_ecp
            else:
                S = Integrals.overlap_mat_symm_cupy(basis, cp_stream=streams[0])
                V = Integrals.nuc_mat_symm_cupy(basis, mol, cp_stream = streams[0])
                T = Integrals.kin_mat_symm_cupy(basis, cp_stream = streams[0])
                if getattr(basis, 'has_ecp', False):
                    print('Calculating ECP integrals on CPU and transferring to GPU...', flush=True)
                    V_ecp = cp.asarray(Integrals.ecp_mat_symm(basis), dtype=cp.float64)
                # Core hamiltonian
                H = T + V
                if V_ecp is not None:
                    H = H + V_ecp

            print('Core H size in GB ',round(H.nbytes/1e9, 4), flush=True)
            print('done!', flush=True)
            duration1e = timer() - start1e
            print('Time taken '+str(round(duration1e, 2))+' seconds.\n', flush=True)
        else:
            start1e = timer()
            print('\nCalculating overlap and kinetic integrals...\n\n', flush=True)
            # One electron integrals
            if not self.use_gpu:
                S = Integrals.overlap_mat_symm(basis)
                T = Integrals.kin_mat_symm(basis)
                if getattr(basis, 'has_ecp', False):
                    print('Calculating ECP integrals...', flush=True)
                    V_ecp = Integrals.ecp_mat_symm(basis)
                # Core hamiltonian
                H = T
                if V_ecp is not None:
                    H = H + V_ecp
            else:
                S = Integrals.overlap_mat_symm_cupy(basis, cp_stream = streams[0])
                T = Integrals.kin_mat_symm_cupy(basis, cp_stream = streams[0])
                if getattr(basis, 'has_ecp', False):
                    print('Calculating ECP integrals on CPU and transferring to GPU...', flush=True)
                    V_ecp = cp.asarray(Integrals.ecp_mat_symm(basis), dtype=cp.float64)
                # Core hamiltonian
                H = T
                if V_ecp is not None:
                    H = H + V_ecp

            print('Core H size in GB ',(round(H.nbytes/1e9, 4))*2, flush=True) # Factor of 2 because nuclear matrix will also be included here later
            print('done!', flush=True)
            duration1e = timer() - start1e
            print('Time taken '+str(round(duration1e, 2))+' seconds.\n', flush=True)


        dmat_grid_pruning = None
        xc_plan = None   # set by the XC_algo=3 preprocessing; stays None for HF and the other algorithms
        if spin_polarized:
            # the starting densities are made on the host, also for a GPU calculation
            spin_dmats, dmat_grid_pruning = SCF_spin.starting_densities(
                self, spin, mol, basis, cp.asnumpy(S) if self.use_gpu else S,
                pruning_guess=self.grid_pruning_use_core_guess and xc != 'HF' and grids is None)
            dmat = spin_dmats[0] + spin_dmats[1]
        elif self.grid_pruning_use_core_guess and xc != 'HF' and grids is None:
            # Density of the configured initial guess, independent of a user-supplied dmat
            dmat_grid_pruning = self.guess_dmat(mol, basis, Hcore=H, S=S)

        if dmat is None:
            if dmat_grid_pruning is None:
                dmat = self.guess_dmat(mol, basis, Hcore=H, S=S)
            else:
                dmat = dmat_grid_pruning.copy()

        if self.use_gpu:
            dmat_cp = cp.asarray(dmat, dtype=cp.float64)
            streams[0].synchronize()
            cp.cuda.Stream.null.synchronize()

        
        if self.sao:
            # It is possible that the supplied density matrix to the SCF was in SAO format already.
            # In such a case we need to transform this density matrix to CAO basis so that the J and XC term evaluations can be done properly 
            if not dmat.shape==S.shape:
                if not self.use_gpu:
                    # Note: the formula for dmat transformation from SAO to CAO is 
                    # dmat_CAO = C2SA.T @ dmat_SAO @ C2SA, where C2SA is the transformation matrix from CAO to SAO. 
                    # This is different from the other matrices' transformation.
                    # dmat = c2sph_mat.T @ dmat @ c2sph_mat # Convert from SAO to CAO (SAO --> CAO) 
                    dmat = basis.sph2cart_dmat_blockwise(dmat) # Convert from SAO to CAO (SAO --> CAO) 
                else:
                    dmat = basis.sph2cart_dmat_blockwise(dmat) # Convert from SAO to CAO (SAO --> CAO)
                    dmat_cp = c2sph_mat_cp.T @ dmat_cp @ c2sph_mat_cp # Convert from SAO to CAO (SAO --> CAO)

        if rys:
            print("\n\nUser requested to use Rys Quadrature Algorithm for the evaluation of ERIs")
        else:
            print("\n\nUser requested to use Obara-Saika Algorithm for the evaluation of ERIs")

        if not isDF: # 4c2e ERI case
            # J and, for HF and hybrid functionals, K from shell-quartet integrals (Integrals.jk_4c2e):
            # evaluated in every iteration (direct_scf) or stored once (coul_algo=1: every unique block,
            # coul_algo=2: the Schwarz-significant blocks).
            start_4c2e = timer()
            threshold_4c2e = self.threshold_4c2e
            scheme_4c2e = self.scheme_4c2e or ('md' if rys else 'os')
            print('\n\nShell pairs and Schwarz factors of the four-center integrals (' +
                  {'md': 'McMurchie-Davidson scheme', 'rys': 'Rys quadrature', 'os': 'Obara-Saika scheme'}[scheme_4c2e] +
                  ')...', flush=True)
            startSchwarz = timer()
            # The batched scheme evaluates the whole exchange operator of a range-separated hybrid at once.
            combined_exchange = scheme_4c2e == 'md' and exx_coef_lr != 0
            jk_plan = Integrals.jk_4c2e.build_plan(basis, threshold=threshold_4c2e, scheme=scheme_4c2e,
                                                   exchange=(exx_coef, exx_coef_lr, exx_omega) if combined_exchange else None)
            jk_plan_lr = None
            if exx_coef_lr != 0 and not combined_exchange:
                # the long-range operator erf(omega r)/r has shell pairs and Schwarz factors of its own
                jk_plan_lr = Integrals.jk_4c2e.build_plan(basis, threshold=threshold_4c2e, scheme=scheme_4c2e, omega=exx_omega)
            jk_plans = [plan4 for plan4 in (jk_plan, jk_plan_lr) if plan4 is not None]
            # On the GPU the integrals are evaluated in every iteration and need no store.
            device_4c2e = self.use_gpu and scheme_4c2e == 'md'
            durationSchwarz = timer() - startSchwarz
            print(f'{jk_plan.npairs} of {jk_plan.npairs_total} shell pairs kept, screening threshold {threshold_4c2e:.1e}; '
                  f'time taken: {durationSchwarz:.2f} seconds.', flush=True)
            if device_4c2e:
                direct_scf = True
                print('The four-center integrals are evaluated on the GPU in every iteration.', flush=True)
            if not direct_scf:
                dense_4c2e = (coul_algo == 1)
                store_gb = sum(Integrals.jk_4c2e.store_size_gb(plan4, dense=dense_4c2e, threshold_store=0.1 * threshold_4c2e)
                               for plan4 in jk_plans)
                if self.max_memory_4c2e is None:
                    available_gb = psutil.virtual_memory().available / 1e9
                    budget_gb = 0.8 * available_gb
                    budget_text = f'80% of the {available_gb:.2f} GB of memory available now'
                else:
                    budget_gb = float(self.max_memory_4c2e)
                    budget_text = f'max_memory_4c2e = {budget_gb:.3f} GB'
                if store_gb > budget_gb:
                    # Building the store would risk running out of memory: evaluate the integrals in
                    # every iteration instead.
                    print(f'\nThe stored four-center integrals would need {store_gb:.3f} GB, more than {budget_text}: '
                          'switching to direct SCF (set max_memory_4c2e to change the budget).', flush=True)
                    direct_scf = True
                else:
                    print('\nCalculating and storing ' + ('every unique' if dense_4c2e else 'the Schwarz-significant') +
                          f' four-center integral block: {store_gb:.3f} GB of memory.', flush=True)
                    for plan4 in jk_plans:
                        Integrals.jk_4c2e.store_integrals(plan4, dense=dense_4c2e, threshold_store=0.1 * threshold_4c2e)

            def four_center_jk(density):
                # The Coulomb matrix and, for HF and hybrid functionals, the exchange matrix with its coefficients
                if device_4c2e:
                    build = Integrals.jk_4c2e_cupy.direct_jk_cupy
                else:
                    build = Integrals.jk_4c2e.direct_jk if direct_scf else Integrals.jk_4c2e.stored_jk
                if combined_exchange:
                    return build(jk_plan, density, with_k=True)
                if exx_coef != 0:
                    Jmat, Kmat = build(jk_plan, density, with_k=True)
                    Kmat *= exx_coef
                else:
                    Jmat, Kmat = build(jk_plan, density, with_k=False), 0.0
                if exx_coef_lr != 0:
                    Kmat = Kmat + exx_coef_lr * build(jk_plan_lr, density, with_k='only')
                return Jmat, Kmat

            durationCoulomb = timer() - start_4c2e
            if not direct_scf:
                print('Time taken for 4c2e integral evaluation (including Schwarz Screening): '+str(round(durationCoulomb, 2))+' seconds.\n', flush=True)
            
        else: # Density fitting case (3c2e, and 2c2e will be calculated)
            H_temp, V_temp, ints3c2e, ints2c2e, nsignificant, indicesA, indicesB, indicesC, offsets_3c2e, indices, ints4c2e_diag, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, indices_dmat_tri, indices_dmat_tri_2, df_coeff0, Qpq, cho_decomp_ints2c2e, durationDF_cholesky, durationCoulomb = density_fitting_prelims_for_DFT_development(mol, basis, auxbasis, self, T, dmat, self.use_gpu, self.keep_ints3c2e_in_gpu, threshold_schwarz, strict_schwarz, rys, DF_algo, cholesky)
            if not H_temp is None:
                H = H_temp
                if V_ecp is not None:
                    H = H + V_ecp
            if not V_temp is None:
                V = V_temp
            if cholesky:
                durationDF += durationDF_cholesky
            exchange_lr = None
            if exx_coef_lr != 0:
                start_lr = timer()
                exchange_lr = long_range_exchange_rows(self, basis, auxbasis, exx_omega, sqrt_ints4c2e_diag, threshold_schwarz,
                                                       strict_schwarz)
                durationCoulomb += timer() - start_lr

            def fitted_k(density, factor, dtype=None):
                # The exchange matrix of HF and hybrid functionals by density fitting, with its coefficients
                dtype_k = (precision_XC if dtype is None else dtype) if self.use_gpu else None
                Kmat = 0.0
                if exx_coef != 0:
                    Kmat = exx_coef * Kmat_from_density_fitting(density, DF_algo, df_coeff0, Qpq, ints3c2e, ints2c2e,
                                                                dmat_factor=factor, dtype=dtype_k)
                if exx_coef_lr != 0:
                    Kmat = Kmat + exx_coef_lr * Kmat_from_rows(exchange_lr, density, dmat_factor=factor, dtype=dtype_k)
                return Kmat

            
            
        
        
        scf_converged = False
        durationgrids = 0
        nonlocal_term = None
        if xc!='HF':
            print('\n\n------------------------------------------------------', flush=True)
            print('Numerical Integration for XC Term')
            print('------------------------------------------------------\n', flush=True)
            if not xc_bf_screen:
                if save_ao_values:
                    print('Warning! BF screening (xc_bf_screen) is set to False, but AO values are requested to be saved (save_ao_values=True).')
                    print('AO values can only be saved when xc_bf_screen = True. Turning xc_bf_screen to True.', flush=True)
                    xc_bf_screen = True
            if grids is None:
                startGrids = timer()
                print('\nGenerating grids...\n\n', flush=True)
                # To get the same energies as PySCF (level=5) upto 1e-7 au, use the following settings
                # radial_precision = 1.0e-13
                # level=3
                # pruning by density with threshold = 1e-011
                # alpha_min and alpha_max corresponding to QZVP
                print('Grids level: ', gridsLevel)
                if self.use_pyscf_grids:
                    print('Using PySCF to generate the DFT grids.', flush=True)
                    grids = self.generate_pyscf_grids(gridsLevel=gridsLevel)
                elif str(self.grids_scheme).lower() == 'numgrid':
                    # Grids of the numgrid library (LMG radial grids from the def2-QZVP exponents, Lebedev angular
                    # grids, numgrid's Becke partitioning); parameters from the preset of the level
                    basisGrids = Basis(mol, {'all':Basis.load(mol=mol, basis_name='def2-QZVP')})
                    grids = Grids(mol, basis=basisGrids, level=gridsLevel, ncores=ncores, scheme='numgrid', preset=self.grids_preset,
                                  radial_precision=self.grids_radial_precision, angular_points=self.grids_angular_points)
                else:
                    # Native grids: Treutler-Ahlrichs radial grids, Lebedev angular grids (numgrid tables),
                    # angular pruning by radial regions, Becke partitioning with Treutler's atomic-size adjustment.
                    # GPU runs build them on the device unless grids_options says otherwise.
                    grids_options = dict(self.grids_options)
                    grids_options.setdefault('use_gpu', self.use_gpu)
                    grids = Grids(mol, level=gridsLevel, ncores=ncores, scheme=self.grids_scheme, **grids_options)

                print('done!', flush=True)
                durationgrids = timer() - startGrids
                print('Time taken '+str(round(durationgrids, 2))+' seconds.\n', flush=True)

                # Begin pruning the grids based on density (rho).
                # Skipped for Skala: dropping the low-density tail is invisible to a semilocal
                # functional (those points carry almost no energy density, ~2e-10 Ha for PBE), but
                # Skala's features are integrals over each atomic grid, so removing ~10% of the points
                # shifts them and moves the energy by ~2e-4 Ha.
                if skala is not None:
                    print('\nSkipping the density pruning of the grids: Skala integrates over each')
                    print('atomic grid, so pruning changes its features (~2e-4 Ha on water).\n',
                          flush=True)
                else:
                    # Evaluate ao_values to calculate rho
                    print('\nPruning generated grids by rho...\n\n', flush=True)
                    startGrids_prune_rho = timer()
                    if dmat_grid_pruning is None:
                        dmat_grid_pruning = dmat
                    ngrids_temp = grids.coords.shape[0]
                    # Only the basis functions whose radial cutoff reaches a block of points are evaluated
                    # (the same screening as the XC evaluation), instead of the full AO matrix at every point.
                    # GPU runs evaluate them with the same CUDA kernel the XC term uses.
                    keep = self.grid_pruning_mask(grids, basis, dmat_grid_pruning,
                                                  cp_stream=streams[0] if self.use_gpu else None)
                    ndeleted = int(ngrids_temp - np.count_nonzero(keep))
                    if hasattr(grids, 'prune_by_mask'):
                        grids.prune_by_mask(keep)
                    else:
                        grids.coords = np.ascontiguousarray(grids.coords[keep])
                        grids.weights = np.ascontiguousarray(grids.weights[keep])
                    print('done!', flush=True)
                    durationgrids_prune_rho = timer() - startGrids_prune_rho
                    print('Time taken '+str(round(durationgrids_prune_rho, 2))+' seconds.\n', flush=True)
                    print('\nDeleted '+ str(ndeleted) + ' grid points.', flush=True)

                # Keep the grid on the object whether or not it was pruned: DFT_Grad and anything else
                # that runs after the SCF needs it.
                self.grids = grids

            else:
                print('\nUsing the user supplied grids!\n\n', flush=True)
            

            # Grid information initial
            print('\nNo. of supplied/generated grid points (after pruning): ', grids.coords.shape[0], flush=True)

            # Prune grids based on weights
            # start_pruning_weights = timer()
            # print('\nPruning grids based on weights....', flush=True)
            # zero_indices = np.where(np.logical_and(grids.weights>=-1.0e-12, grids.weights<=1.e-12))
            # grids.weights = np.delete(grids.weights, zero_indices)
            # grids.coords = np.delete(grids.coords, zero_indices, 0)
            # print('done!', flush=True)
            # duration_pruning_weights = timer() - start_pruning_weights
            # print('\nTime taken '+str(duration_pruning_weights)+' seconds.\n', flush=True)
            # print('\nNo. of grid points after screening by weights: ', grids.coords.shape[0], flush=True)

            print('Size (in GB) for storing the coordinates of grid:      ', round(grids.coords.nbytes/1e9, 3), flush=True)
            print('Size (in GB) for storing the weights of grid:          ', round(grids.weights.nbytes/1e9, 3), flush=True)
            print('Size (in GB) for storing the density at gridpoints:    ', round(grids.weights.nbytes/1e9, 3), flush=True)

            # Sort the grids for slightly better performance with batching (doesn't seem to make much difference)
            if sortGrids and not getattr(grids, 'is_sorted', False):
                # Group the points box by box (1.2 Bohr boxes) so that the batches of the XC
                # evaluation are spatially compact and few basis functions contribute to each of them
                print('\nSorting grids ....', flush=True)
                grids.coords, grids.weights = Grids.sort_by_boxes(grids.coords, grids.weights, mol.coordsBohrs)
                grids.is_sorted = True
                print('done!', flush=True)

            # blocksize = 10000
            ngrids = grids.coords.shape[0]
            nblocks = ngrids//blocksize
            print('\nWill use batching to evaluate the XC term for memory efficiency.', flush=True)
            print('Batch size: ', blocksize, flush=True)
            print('No. of batches: ', nblocks+1, flush=True)


            #### Some preliminary stuff for XC evaluation
            durationXCpreprocessing = 0
            list_nonzero_indices = None
            count_nonzero_indices = None
            list_ao_values = None
            list_ao_grad_values = None
            xc_plan = None
            durationAO_values = 0
            if XC_algo == 3 and not self.use_gpu and (skala is None or spin_polarized):
                # Algorithm 3 partitions the grid into compact leaves with their own shell lists (its plan),
                # which replaces the per-batch screening below; the plan is reused by every SCF iteration
                # and by the gradient.
                startXCpreprocessing = timer()
                print('\nPreliminary processing for XC term evaluations...', flush=True)
                print('Partitioning the grid into compact leaves and screening the basis functions per leaf...', flush=True)
                xc_plan = Integrals.eval_xc_3_module.build_xc_plan(basis, grids.coords, grids.weights, ncores=ncores,
                                                                   screen=xc_bf_screen)
                self.xc_plan = xc_plan
                print('done!', flush=True)
                print(xc_plan.describe(), flush=True)
                durationXCpreprocessing = timer() - startXCpreprocessing
                print('Time taken '+str(round(durationXCpreprocessing, 2))+' seconds.\n', flush=True)
                if save_ao_values:
                    startAO_values = timer()
                    nd_cache = 1 if skala is None and XC.xc_semilocal_family(xc, self.use_libxc) == 1 else 4
                    memory_required = xc_plan.ao_cache_bytes(nd_cache) / 1024 / 1024 / 1024
                    print('\nYou have asked to save the values of the significant basis functions'
                          + (' and their gradients' if nd_cache == 4 else '')
                          + ' on the grid points so as to avoid recalculation for each SCF cycle.', flush=True)
                    print('Please note: This will require additional memory that is approximately: '
                          + str(np.round(memory_required, 1)) + ' GB', flush=True)
                    print('Calculating the values of the significantly contributing basis functions (atomic orbitals) on every leaf...', flush=True)
                    list_ao_values = xc_plan.build_ao_cache(nd_cache, ncores)
                    print('done!', flush=True)
                    durationAO_values = timer() - startAO_values
                    print('Time taken '+str(round(durationAO_values, 2))+' seconds.\n', flush=True)
            elif XC_algo == 4 and self.use_gpu and (skala is None or spin_polarized):
                # The GPU algorithm 4 uses the plan of the CPU algorithm 3 (built here, on the host, from the host
                # grid), batched for the device; the plan's arrays go to the device once and stay there for the SCF
                # and for DFT_Grad.
                startXCpreprocessing = timer()
                print('\nPreliminary processing for XC term evaluations...', flush=True)
                print('Partitioning the grid into compact leaves and screening the basis functions per leaf...', flush=True)
                # (a grid that an earlier GPU SCF of this object has left on the device comes back to the host)
                xc_plan = Integrals.eval_xc_3_module.build_xc_plan(
                    basis, *(cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)
                             for a in (grids.coords, grids.weights)), ncores=ncores, screen=xc_bf_screen)
                self.xc_plan = xc_plan
                print(xc_plan.describe(), flush=True)
                Integrals.eval_xc_4_cupy_module.gpu_plan_data(xc_plan)
                streams[0].synchronize()
                print('done!', flush=True)
                durationXCpreprocessing = timer() - startXCpreprocessing
                print('Time taken '+str(round(durationXCpreprocessing, 2))+' seconds.\n', flush=True)
            elif xc_bf_screen:
                # 1 LDA, 2 GGA, 4 mGGA: the highest semilocal family among the functionals (hybrids count as their semilocal part)
                xc_semilocal_family = XC.xc_semilocal_family(xc, self.use_libxc)
                ### Find the list of significanlty contributing bfs for xc evaluations
                startXCpreprocessing = timer()
                print('\nPreliminary processing for XC term evaluations...', flush=True)
                print('Calculating the value of basis functions (atomic orbitals) and get the indices of siginificantly contributing functions...', flush=True)
                # Calculate the value of basis functions for all grid points in batches
                # and find the indices of basis functions that have a significant contribution to those batches for each batch
                if not self.use_gpu:
                    list_nonzero_indices, count_nonzero_indices = Integrals.bf_val_helpers.nonzero_ao_indices(basis, grids.coords, blocksize, nblocks, ngrids)
                else:
                    list_nonzero_indices, count_nonzero_indices = Integrals.bf_val_helpers.nonzero_ao_indices_cupy(basis, grids.coords, blocksize, nblocks, ngrids, streams[0])
                print('done!', flush=True)
                durationXCpreprocessing = timer() - startXCpreprocessing
                print('Time taken '+str(round(durationXCpreprocessing, 2))+' seconds.\n', flush=True)
                print('Maximum no. of basis functions contributing to a batch of grid points:   ', max(count_nonzero_indices))
                print('Average no. of basis functions contributing to a batch of grid points:   ', int(np.mean(count_nonzero_indices)))

                
                if save_ao_values:
                    startAO_values = timer()
                    bfs_data = Integrals.bf_val_helpers.pack_bfs_data(basis)  # pack the basis once for all blocks
                    if xc_semilocal_family == 1:
                        print('\nYou have asked to save the values of significant basis functions on grid points so as to avoid recalculation for each SCF cycle.', flush=True)
                        memory_required = sum(count_nonzero_indices)*blocksize*8/1024/1024/1024
                        print('Please note: This will require addtional memory that is approximately: '+ str(np.round(memory_required,1))+ ' GB', flush=True)
                        print('Calculating the value of significantly contributing basis functions (atomic orbitals)...', flush=True)
                        list_ao_values = []
                        # Loop over batches
                        for iblock in range(nblocks+1):
                            offset = iblock*blocksize
                            coords_block = grids.coords[offset : min(offset+blocksize,ngrids)]   
                            ao_values_block = Integrals.bf_val_helpers.eval_bfs(basis, coords_block, parallel=True, non_zero_indices=list_nonzero_indices[iblock][0:count_nonzero_indices[iblock]], bfs_data=bfs_data)
                            if self.use_gpu and self.keep_ao_in_gpu:
                                list_ao_values.append(cp.asarray(ao_values_block))
                            else:
                                list_ao_values.append(ao_values_block)
                        #Free memory 
                        ao_values_block = 0 
                    if xc_semilocal_family != 1:
                        print('\nYou have asked to save the values of significant basis functions and their gradients on grid points so as to avoid recalculation for each SCF cycle.', flush=True)
                        memory_required = 4*sum(count_nonzero_indices)*blocksize*8/1024/1024/1024
                        print('Please note: This will require addtional memory that is approximately: '+ str(np.round(memory_required,1))+ ' GB', flush=True)
                        print('Calculating the value of significantly contributing basis functions (atomic orbitals)...', flush=True)
                        list_ao_values = []
                        list_ao_grad_values = []
                        # Loop over batches
                        for iblock in range(nblocks+1):
                            offset = iblock*blocksize
                            coords_block = grids.coords[offset : min(offset+blocksize,ngrids)]   
                            # ao_values_block = Integrals.bf_val_helpers.eval_bfs(basis, coords_block, parallel=True, non_zero_indices=list_nonzero_indices[iblock][0:count_nonzero_indices[iblock]])
                            ao_values_block, ao_grad_values_block = Integrals.bf_val_helpers.eval_bfs_and_grad(basis, coords_block, parallel=True, non_zero_indices=list_nonzero_indices[iblock][0:count_nonzero_indices[iblock]], bfs_data=bfs_data)
                            if self.use_gpu and self.keep_ao_in_gpu:
                                list_ao_values.append(cp.asarray(ao_values_block))
                                list_ao_grad_values.append(cp.asarray(ao_grad_values_block))
                            else:
                                list_ao_values.append(ao_values_block)
                                list_ao_grad_values.append(ao_grad_values_block)
                        #Free memory 
                        ao_values_block = 0 
                        ao_grad_values_block =0
                    print('done!', flush=True)
                    durationAO_values = timer() - startAO_values
                    print('Time taken '+str(round(durationAO_values, 2))+' seconds.\n', flush=True)
            
            if nlc is not None:
                # The nonlocal correlation has a (coarser) grid of its own.
                startXCpreprocessing = timer()
                print('\nGrid of the nonlocal correlation...', flush=True)
                if self.nlc_grids is None or (self.nlc_grids is getattr(self, '_default_nlc_grids', None)
                                              and self._default_nlc_grids_level != self.nlc_grids_level):
                    print('Grids level: ', self.nlc_grids_level)
                    nlc_grids = Grids(mol, level=self.nlc_grids_level, ncores=ncores, scheme='treutler', use_gpu=self.use_gpu)
                    keep = self.grid_pruning_mask(nlc_grids, basis, dmat if dmat_grid_pruning is None else dmat_grid_pruning,
                                                  cp_stream=streams[0] if self.use_gpu else None)
                    nlc_grids.prune_by_mask(keep)
                    self.nlc_grids = self._default_nlc_grids = nlc_grids
                    self._default_nlc_grids_level = self.nlc_grids_level
                print('No. of grid points of the nonlocal correlation: ', self.nlc_grids.coords.shape[0], flush=True)
                # a coarser grid for the iterations of the SCF, unless the grid is itself that small
                coarse_grids = Grids(mol, level=0, ncores=ncores, scheme='treutler', use_gpu=self.use_gpu)
                keep = self.grid_pruning_mask(coarse_grids, basis, dmat if dmat_grid_pruning is None else dmat_grid_pruning,
                                              cp_stream=streams[0] if self.use_gpu else None)
                coarse_grids.prune_by_mask(keep)
                nonlocal_term = None
                for nonlocal_grids in (coarse_grids, self.nlc_grids):
                    if nonlocal_grids is coarse_grids and 2*coarse_grids.coords.shape[0] > self.nlc_grids.coords.shape[0]:
                        continue
                    if self.use_gpu:
                        nonlocal_term = Integrals.NonlocalCorrelationGPU(basis, nonlocal_grids.coords, nonlocal_grids.weights, *nlc,
                                                                         ncores=ncores, coarse=nonlocal_term, cp_stream=streams[0])
                    else:
                        nonlocal_term = Integrals.NonlocalCorrelation(basis, nonlocal_grids.coords, nonlocal_grids.weights, *nlc,
                                                                      ncores=ncores, coarse=nonlocal_term)
                self.nonlocal_term = nonlocal_term
                print('done!', flush=True)
                durationXCpreprocessing += timer() - startXCpreprocessing

            if self.use_gpu:
                grids.coords = cp.asarray(grids.coords, dtype=cp.float64)
                grids.weights = cp.asarray(grids.weights, dtype=cp.float64)
            
            #-------XC Stuff start----------------------

            funcid = xc


            print('\n\n------------------------------------------------------', flush=True)
            print('Exchange-Correlation Functional')
            print('------------------------------------------------------\n', flush=True)
            if skala is not None:
                print(XC.skala_iface.citation(skala.name))
                print('\nSkala is a neural functional: it is non-local over each atomic grid and its')
                print('potential comes from automatic differentiation of the total XC energy.', flush=True)
                if skala.d3_settings() is not None:
                    print("\nThis functional is parametrised together with a DFT-D3 correction ('"
                          + str(skala.d3_settings()) + "'),")
                    if dispersion_method is None:
                        print('which is additive, does not enter the SCF, and is NOT included below:')
                        print('the energy reported is the bare Skala energy. Pass dispersion=True to')
                        print('add it (needs pip install dftd3).', flush=True)
                    else:
                        print('which is added after the SCF has converged (dispersion='
                              + repr(self.dispersion) + ').', flush=True)
            elif self.use_libxc:
                print("PyFock utilizes LibXC's pylibxc library. Citation:")
                print(pylibxc.util.xc_reference())
                print('\n\n')
                print('XC Functional IDs supplied: ', funcid, flush=True)
                for fid in funcid:
                    fn = pylibxc.LibXCFunctional(fid, "unpolarized")
                    print('\n\nDescription of functional', fid, '(LibXC family code', fn.get_family(), '):\n', flush=True)
                    print(fn.describe())
            else:
                for fid in funcid:
                    print(XC.get_functional_citation(fid))
            if exx_coef_lr != 0:
                print(f'\nRange-separated hybrid functional: exact exchange is added to the semilocal part, {exx_coef:.4f} of it at short '
                      f'range and {exx_coef + exx_coef_lr:.4f} at long range (omega = {exx_omega:.4f} 1/bohr).', flush=True)
            elif exx_coef > 0:
                print(f'\nGlobal hybrid functional: {exx_coef:.4f} of exact (RI) exchange is added to the semilocal part.', flush=True)
            if nlc is not None:
                print(f"\nNonlocal correlation: {'rVV10' if nlc[0] == 'rvv10' else 'VV10'} with b = {nlc[1]:.4f}, C = {nlc[2]:.4f}.", flush=True)
                print(XC.nonlocal_correlation_citation(nlc[0]), flush=True)
            if skala is None:
                dispersion_note = XC.empirical_dispersion_note(funcid)
                if dispersion_note and dispersion_method is None:
                    print('\n' + dispersion_note, flush=True)
            print('------------------------------------------------------\n', flush=True)
            print('\n\n', flush=True)
        #-------XC Stuff end----------------------

        Etot = 0

        itr = 1
        Enn = self.nuclear_rep_energy(mol)
        #diis = scf.CDIIS()
        dmat_old = 0
        J_diff = 0
        K_diff = 0
        Ecoul = 0.0
        Ecoul_temp = 0.0

        durationxc = 0
        durationnlc = 0
        energy_change = float('inf')
        density_mixed = False   # see self.damping

        startKS = timer()
        if self.sao:
            #########
            # To get the energy in SAO basis we compute the KS matrix in CAO basis.
            # Transform it to SAO basis.
            # Then diagonalize the SAO basis KS matrix to take advantage of the fewer 
            # number of basis functions in SAO basis
            # The resulting dmat is also in SAO basis.
            # Therefore, we convert it back to CAO basis for use in calculaiton of XC and J terms.

            #########
            # Convert the overlap matrix from CAO to SAO basis as it is needed for diagonalization
            if not self.use_gpu:
                S_sao = basis.cart2sph_operator_blockwise(S)
                # Convert back to CAO so that now we lose the extra information that the CAO basis had
                S = np.dot(sph2c_mat_pseudo, np.dot(S_sao, sph2c_mat_pseudo.T))
            else:
                S_sao = c2sph_mat_cp @ S @ c2sph_mat_cp.T # Convert from CAO to SAO (CAO --> SAO)
                # Convert back to CAO so that now we lose the extra information that the CAO basis had
                S = sph2c_mat_pseudo_cp @ S_sao @ sph2c_mat_pseudo_cp.T
        if orthogonalize:
            if not self.use_gpu:
                if self.sao:
                    eig_val_s, eig_vec_s = scipy.linalg.eigh(S_sao)
                else:
                    eig_val_s, eig_vec_s = scipy.linalg.eigh(S)
                # Removing the eigenvectors assoicated to the smallest eigenvalue.
                x_ortho = eig_vec_s[:,eig_val_s>1e-7] / np.sqrt(eig_val_s[eig_val_s>1e-7])
            else:
                # On the GPU the orthogonalizer is computed at the first diagonalization (below) and
                # then reused: the overlap matrix does not change during the SCF.
                x_ortho = None
        else:
            x_ortho = None
        durationKS = durationKS + timer() - startKS
        
        if spin_polarized:
            def fitted_j(density):
                # The Coulomb matrix by density fitting and its energy term
                nonlocal durationDF, durationDF_coeff, durationDF_gamma, durationDF_Jtri
                Jmat, durationDF, durationDF_coeff, durationDF_gamma, durationDF_Jtri, energy = Jmat_from_density_fitting(density, DF_algo, cholesky, cho_decomp_ints2c2e, df_coeff0, Qpq, ints3c2e, ints2c2e, indices_dmat_tri, indices_dmat_tri_2, indicesA, indicesB, indicesC, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, strict_schwarz, basis, auxbasis, self.use_gpu, self.keep_ints3c2e_in_gpu, durationDF_gamma, ncores, durationDF_coeff, durationDF_Jtri, durationDF)
                return Jmat, energy

            if self.sao:
                c2sph_spin = c2sph_mat_cp if self.use_gpu else c2sph_mat
            spin_result = SCF_spin.run_scf(self, spin, spin_dmats, SimpleNamespace(
                mol=mol, basis=basis, xc=xc, S=S, S_sao=S_sao if self.sao else None, T=T, V=V, V_ecp=V_ecp, H=H, Enn=Enn,
                x_ortho=x_ortho, orthogonalize=orthogonalize, c2sph_mat=c2sph_spin if self.sao else None, isDF=isDF,
                DF_algo=DF_algo, direct_scf=direct_scf, coul_algo=coul_algo, has_exx=has_exx, coulomb=fitted_j,
                exchange=fitted_k if isDF else None, four_center_jk=None if isDF else four_center_jk,
                skala=skala, grids=grids, xc_plan=xc_plan, list_ao_values=None if xc == 'HF' else list_ao_values,
                nonlocal_term=nonlocal_term, conv_crit=conv_crit, max_itr=max_itr, ncores=ncores, debug=debug,
                # GPU: the stream of the SCF and the precision of the XC term and of RI-K (dynamic precision)
                use_gpu=bool(self.use_gpu), stream=streams[0] if self.use_gpu else None,
                precision=precision_XC if self.use_gpu else np.float64, dyn_terms=dyn_terms if self.use_gpu else '',
                save_ao_values=bool(save_ao_values)))
            Etot, scf_converged, itr, dmat = spin_result.energy, spin_result.converged, spin_result.itr, spin_result.dmat
            durationCoulomb += spin_result.times.coulomb
            durationK += spin_result.times.exchange
            durationxc += spin_result.times.xc
            durationnlc += spin_result.times.nlc
            durationDIIS += spin_result.times.diis
            durationKS += spin_result.times.diagonalization

        while not (spin_polarized or scf_converged or itr==max_itr+1):
            startIter = timer()
            if itr==1:
                dmat_diff = dmat # This is in CAO basis
                # Coulomb (Hartree) matrix
                if not isDF:
                    start_4c2e = timer()
                    # J (and K) of the full density matrix: from integrals evaluated on the fly
                    # (direct_scf) or from the stored integrals (coul_algo 1 and 2).
                    if direct_scf:
                        print('\nCalculating four centered two electron integrals (ERIs)...\n\n', flush=True)
                    J, K = four_center_jk(dmat)
                    durationCoulomb += timer() - start_4c2e
                    print('Cumulative time taken to evaluate Coulomb matrix: '+str(round(durationCoulomb, 2))+' seconds.\n', flush=True)
                else:
                    J, durationDF, durationDF_coeff, durationDF_gamma, durationDF_Jtri, Ecoul_temp = Jmat_from_density_fitting(dmat, DF_algo, cholesky, cho_decomp_ints2c2e, df_coeff0, Qpq, ints3c2e, ints2c2e, indices_dmat_tri, indices_dmat_tri_2, indicesA, indicesB, indicesC, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, strict_schwarz, basis, auxbasis, self.use_gpu, self.keep_ints3c2e_in_gpu, durationDF_gamma, ncores, durationDF_coeff, durationDF_Jtri, durationDF)
                    if has_exx:
                        startK = timer()
                        K = fitted_k(dmat_cp if self.use_gpu else dmat, dmat_factor)
                        durationK += timer() - startK


                    
                
            else:
                dmat_diff = dmat-dmat_old
                print('\nDensity matrix difference norm: ', np.linalg.norm(dmat_diff), '\n', flush=True)
                if not isDF:
                    start_4c2e = timer()
                    if direct_scf or coul_algo==2:
                        # Change of J (and K) caused by the change of the density matrix; the
                        # density-weighted screening skips more and more blocks as the SCF converges.
                        if direct_scf:
                            print('\nCalculating four centered two electron integrals (ERIs)...\n\n', flush=True)
                        J_diff, K_diff = four_center_jk(dmat_diff)
                        # the four-center J and K are built on the host; on a GPU run the accumulated
                        # matrices already live on the device (see below)
                        to_dev = cp.asarray if self.use_gpu else (lambda a: a)
                        J += to_dev(J_diff)
                        if has_exx:
                            K += to_dev(K_diff)
                    else: # coul_algo==1: rebuilt from the complete set of stored integrals
                        J, K = four_center_jk(dmat)
                    durationCoulomb += timer() - start_4c2e
                    print('Cumulative time taken to evaluate Coulomb matrix difference: '+str(round(durationCoulomb, 2))+' seconds.\n', flush=True)
                        
                else:
                    J, durationDF, durationDF_coeff, durationDF_gamma, durationDF_Jtri, Ecoul_temp = Jmat_from_density_fitting(dmat, DF_algo, cholesky, cho_decomp_ints2c2e, df_coeff0, Qpq, ints3c2e, ints2c2e, indices_dmat_tri, indices_dmat_tri_2, indicesA, indicesB, indicesC, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, strict_schwarz, basis, auxbasis, self.use_gpu, self.keep_ints3c2e_in_gpu, durationDF_gamma, ncores, durationDF_coeff, durationDF_Jtri, durationDF)
                    if has_exx:
                        startK = timer()
                        K = fitted_k(dmat_cp if self.use_gpu else dmat, dmat_factor)
                        durationK += timer() - startK
                # J += J_diff
            if self.use_gpu:
                J = cp.asarray(J, dtype=cp.float64)
                if has_exx and not isDF:
                    K = cp.asarray(K, dtype=cp.float64)    # the four-center K comes from the host
                streams[0].synchronize()
                cp.cuda.Stream.null.synchronize()

            if xc!='HF':
                # XC energy and potential
                startxc = timer()
                print('\n\n\n\nXC algo', XC_algo)
                if skala is not None:
                    # Skala is non-local over each atomic grid, so it cannot be folded into the blocked
                    # semilocal loop, where every block calls the functional on its own points; it gets
                    # its own three-pass driver instead.
                    if self.use_gpu:
                        Exc, Vxc = Integrals.eval_xc_skala_cupy(
                            basis, dmat_cp, grids, skala, blocksize=blocksize,
                            list_nonzero_indices=list_nonzero_indices,
                            count_nonzero_indices=count_nonzero_indices,
                            list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values,
                            max_points_per_chunk=self.skala_max_points_per_chunk,
                            debug=debug, threads_per_block=threads_per_block)
                        Vxc = cp.asarray(Vxc, dtype=cp.float64)
                    else:
                        Exc, Vxc = Integrals.eval_xc_skala(basis, dmat, grids, skala, ncores=ncores,
                                                           blocksize=blocksize,
                                                           list_nonzero_indices=list_nonzero_indices,
                                                           count_nonzero_indices=count_nonzero_indices,
                                                           list_ao_values=list_ao_values,
                                                           list_ao_grad_values=list_ao_grad_values,
                                                           max_points_per_chunk=self.skala_max_points_per_chunk,
                                                           debug=debug)
                elif not self.use_gpu:
                    if XC_algo==1:
                        # Much slower than JOBLIB version
                        # Still keeping it because, it can be useful when using GPUs
                        Exc, Vxc = Integrals.eval_xc_1(basis, dmat, grids.weights, grids.coords, funcid, self.use_libxc, blocksize=blocksize, debug=debug, \
                                                    list_nonzero_indices=list_nonzero_indices, count_nonzero_indices=count_nonzero_indices, \
                                                        list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values)
                    elif XC_algo==2:
                        # Batch-parallel (joblib) algorithm, the CPU default before algorithm 3.
                        Exc, Vxc = Integrals.eval_xc_2(basis, dmat, grids.weights, grids.coords, funcid, self.use_libxc, ncores=ncores, blocksize=blocksize, \
                                                    list_nonzero_indices=list_nonzero_indices, count_nonzero_indices=count_nonzero_indices, \
                                                        list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values, debug=debug)
                    elif XC_algo==3:
                        # Default for CPUs: compact leaves of the grid, one Numba parallel region (see Integrals.eval_xc_3)
                        Exc, Vxc = Integrals.eval_xc_3(basis, dmat, grids.weights, grids.coords, funcid, self.use_libxc, ncores=ncores,
                                                       list_ao_values=list_ao_values, plan=xc_plan, debug=debug, density_factor=dmat_factor)
                else: # GPU
                    if XC_algo==1:
                        Exc, Vxc = Integrals.eval_xc_1_cupy(basis, dmat_cp, grids.weights, grids.coords, funcid, blocksize=blocksize, debug=debug, \
                                                    list_nonzero_indices=list_nonzero_indices, count_nonzero_indices=count_nonzero_indices, \
                                                    list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values, use_libxc=self.use_libxc,\
                                                    nstreams=self.n_streams, ngpus=self.n_gpus, freemem=self.free_gpu_mem, threads_per_block=threads_per_block,
                                                    type=precision_XC)
                    elif XC_algo==2:
                        Exc, Vxc = Integrals.eval_xc_2_cupy(basis, dmat_cp, grids.weights, cp.asnumpy(grids.coords), funcid, ncores=ncores, blocksize=blocksize, \
                                                    list_nonzero_indices=list_nonzero_indices, count_nonzero_indices=count_nonzero_indices, \
                                                        list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values, debug=debug, use_libxc=self.use_libxc)
                    if XC_algo==4:
                        # Default for GPUs: the leaves of the plan, batched strided GEMMs (see Integrals.eval_xc_4_cupy)
                        Exc, Vxc = Integrals.eval_xc_4_cupy(basis, dmat_cp, grids.weights, grids.coords, funcid,
                                                            self.use_libxc, plan=xc_plan, precision=precision_XC,
                                                            debug=debug, cp_stream=streams[0],
                                                            ao_cache=bool(save_ao_values))
                    if XC_algo==3:
                        # The previous GPU algorithm: fixed batches screened as a whole
                        Exc, Vxc = Integrals.eval_xc_3_cupy(basis, dmat_cp, grids.weights, grids.coords, funcid, blocksize=blocksize, debug=debug, \
                                                    list_nonzero_indices=list_nonzero_indices, count_nonzero_indices=count_nonzero_indices, \
                                                    list_ao_values=list_ao_values, list_ao_grad_values=list_ao_grad_values, use_libxc=self.use_libxc,\
                                                    nstreams=self.n_streams, ngpus=self.n_gpus, freemem=self.free_gpu_mem, threads_per_block=threads_per_block,
                                                    type=precision_XC, streams=streams, nb_streams=nb_streams)

                    Vxc = cp.asarray(Vxc, dtype=cp.float64)

                durationxc = durationxc + timer() - startxc

                if nonlocal_term is not None:
                    startnlc = timer()
                    Enlc, Vnlc = nonlocal_term.scf_energy_and_potential(dmat_cp if self.use_gpu else dmat, energy_change, 0.01*conv_crit)
                    Vxc = Vxc + Vnlc
                    del Vnlc
                    durationnlc += timer() - startnlc

            
            dmat_old = dmat # This is in CAO basis


            if self.use_gpu:
                Enuc = contract('ij,ji->', dmat_cp, V)
                Eecp = 0.0
                if V_ecp is not None:
                    Eecp = contract('ij,ji->', dmat_cp, V_ecp)
                Ekin = contract('ij,ji->', dmat_cp, T)
                Ecoul = contract('ij,ji->', dmat_cp, J)*0.5
                if has_exx:
                    Eexchange = -contract('ij,ji->', dmat_cp, K)*0.25    # K contains the coefficients
            else:
                with threadpool_limits(limits=ncores, user_api='blas'):
                    # print('Energy contractions', controller.info())
                    Enuc = contract('ij,ji->', dmat, V)
                    Eecp = 0.0
                    if V_ecp is not None:
                        Eecp = contract('ij,ji->', dmat, V_ecp)
                    Ekin = contract('ij,ji->', dmat, T)
                    Ecoul = contract('ij,ji->', dmat, J)*0.5
                    if has_exx:
                        Eexchange = -contract('ij,ji->', dmat, K)*0.25    # K contains the coefficients
            if isDF and (DF_algo in (6, 10, 11, 12)):
                Ecoul = Ecoul*2 - 0.5*Ecoul_temp # This is the correct formula for Coulomb energy with DF
            
            Etot_new = Enuc + Eecp + Ekin + Enn + Ecoul
            if xc!='HF':
                Etot_new = Etot_new + Exc
                if nonlocal_term is not None:
                    Etot_new = Etot_new + Enlc
            if has_exx:
                Etot_new = Etot_new + Eexchange
            self.scf_energies.append(Etot_new)
            self.Total_energy = Etot_new
            if xc!='HF':
                self.XC_energy = Exc
                self.NLC_energy = Enlc if nonlocal_term is not None else 0.0
                """ Nonlocal correlation energy (VV10 or rVV10), not contained in ``XC_energy`` """
            if has_exx:
                self.Exx_energy = Eexchange
                """ Exact exchange energy, scaled as in the functional and not contained in ``XC_energy``. Only set for hybrid
                functionals and Hartree-Fock. """
            self.Kinetic_energy = Ekin
            self.Nuclear_repulsion_energy = Enn
            self.J_energy = Ecoul
            self.Nuc_energy = Enuc
            self.ECP_energy = Eecp
            """ Energy of the electrons in the effective core potentials """

            # Set label width and numeric format
            label_w = 30
            num_fmt = "{:>20.13f}"  # 20-wide, 10 decimal places

            print(f"\n\n\n------Iteration {itr}--------\n\n", flush=True)
            print("Energies (in Hartrees)\n")
            print(f"{'Electron-Nuclear Energy':<{label_w}}{num_fmt.format(Enuc)}")
            if V_ecp is not None:
                print(f"{'ECP Energy':<{label_w}}{num_fmt.format(Eecp)}")
            print(f"{'Nuclear repulsion Energy':<{label_w}}{num_fmt.format(Enn)}")
            print(f"{'Kinetic Energy':<{label_w}}{num_fmt.format(Ekin)}")
            print(f"{'Coulomb Energy':<{label_w}}{num_fmt.format(Ecoul)}")
            if xc!='HF':
                print(f"{'Exchange-Correlation Energy':<{label_w}}{num_fmt.format(Exc)}")
                if nonlocal_term is not None:
                    print(f"{'Nonlocal Correlation Energy':<{label_w}}{num_fmt.format(Enlc)}")
                if has_exx:
                    print(f"{'Exact Exchange Energy':<{label_w}}{num_fmt.format(Eexchange)}")
            else:
                print(f"{'Exchange Energy':<{label_w}}{num_fmt.format(Eexchange)}")
            print('-' * (label_w + 20))
            print(f"{'Total Energy':<{label_w}}{num_fmt.format(Etot_new)}")
            print('-' * (label_w + 20) + "\n\n\n", flush=True)



            print('Energy difference : ',abs(Etot_new-Etot), flush=True)

            # Check when to switch to double precision for XC
            if self.use_gpu:
                if precision_XC is cp.float32:
                    if abs(Etot_new-Etot)/abs(Etot_new)<5e-7:
                        precision_XC = cp.float64
                        print('\nSwitching to double precision for ' + dyn_terms + ' after '+str(itr) +' iterations!', flush=True)

            # Check convergence criteria
            if abs(Etot_new-Etot)<conv_crit and not density_mixed:
                scf_converged = True
                print('\nSCF Converged after '+str(itr) +' iterations!', flush=True)
                Etot = Etot_new
                print('\n-------------------------------------', flush=True)
                print('Total Energy = ', Etot, flush=True)
                print('-------------------------------------\n\n', flush=True)
                break

            energy_change = abs(Etot_new-Etot)
            Etot = Etot_new
            itr = itr + 1
            

            if itr>=max_itr and not scf_converged:
                print('\nSCF NOT Converged after '+str(itr-1) +' iterations!', flush=True)

            

            if not scf_converged:
                KS = H + J
                if xc!='HF':
                    KS = KS + Vxc
                if has_exx:
                    KS = KS - 0.5*K
                if self.sao:
                    # The following gets rid of the extra information in the CAO basis KS matrix by going to SAO and then back to CAO.
                    # This way even though the matrix dimensions would be that of CAO but the information would be the same as SAO
                    # leading to the same energy as SAO basis PySCF or TURBOMOLE calculations
                    if not self.use_gpu:
                        KS_sao = basis.cart2sph_operator_blockwise(KS)
                        # The following is needed for DIIS
                        KS = np.dot(sph2c_mat_pseudo, np.dot(KS_sao, sph2c_mat_pseudo.T)) #SAO --> CAO
                    else:
                        KS_sao = c2sph_mat_cp @ KS @ c2sph_mat_cp.T # Convert from CAO to SAO (CAO --> SAO)
                        # The following is needed for DIIS
                        KS = sph2c_mat_pseudo_cp @ KS_sao @ sph2c_mat_pseudo_cp.T #SAO --> CAO
                    

                #### DIIS (Currently performed in CAO basis)
                startDIIS = timer()
                diis_start_itr = 1
                if itr >= diis_start_itr:
                    if not self.use_gpu:
                        with threadpool_limits(limits=ncores, user_api='blas'):
                            # print('DIIS ', controller.info())
                            KS = self.DIIS(S, dmat, KS)
                    else:
                        KS = self.DIIS_cupy(S, dmat_cp, KS)
                        streams[0].synchronize()
                        cp.cuda.Stream.null.synchronize()
                durationDIIS = durationDIIS + timer() - startDIIS
                if self.level_shift:
                    # raises the empty orbitals: S - S D S / 2 is the projector on them
                    dmat_shift = dmat_cp if self.use_gpu else dmat
                    KS = KS + self.level_shift*(S - 0.5*(S @ dmat_shift @ S))
                if self.sao:
                    # Convert the DIISed KS matrix to SAO for diagonalization
                    if not self.use_gpu:
                        KS_sao = basis.cart2sph_operator_blockwise(KS) # CAO --> SAO 
                    else:
                        KS_sao = c2sph_mat_cp @ KS @ c2sph_mat_cp.T # Convert from CAO to SAO (CAO --> SAO)
                    

                #### Solve KS equation (Diagonalize KS matrix)
                startKS = timer()
                if self.use_gpu:
                    if x_ortho is None:
                        # once per SCF instead of a second diagonalization in every iteration
                        x_ortho = self.orthogonalizer_cupy(S_sao if self.sao else S)
                    if self.sao:
                        eigvalues, eigvectors = self.solve_cupy(KS_sao, S_sao, orthogonalize=True, x=x_ortho) # Orthogonalization is necessary with CUDA
                    else:
                        eigvalues, eigvectors = self.solve_cupy(KS, S, orthogonalize=True, x=x_ortho) # Orthogonalization is necessary with CUDA
                    mo_occ = self.getOcc_cupy(mol, eigvalues, eigvectors)
                    if self.level_shift:
                        eigvalues[mo_occ == 0] -= self.level_shift
                    dmat = self.gen_dm_cupy(eigvectors, mo_occ)
                    dmat_cp = dmat
                    dmat = cp.asnumpy(dmat)
                    streams[0].synchronize()
                    cp.cuda.Stream.null.synchronize()
                    if has_exx and isDF:
                        # Low-rank factor of the new density (dmat = factor @ factor.T, CAO basis) for the RI-K exchange
                        occ_idx = mo_occ > 0
                        dmat_factor = eigvectors[:, occ_idx] * cp.sqrt(mo_occ[occ_idx])
                        if self.sao:
                            dmat_factor = c2sph_mat_cp.T @ dmat_factor #SAO --> CAO
                    if self.sao:
                        dmat_cp = c2sph_mat_cp.T @ dmat_cp @ c2sph_mat_cp # Convert from SAO to CAO (SAO --> CAO)
                        dmat = basis.sph2cart_dmat_blockwise(dmat) #SAO --> CAO
                    # HOMO-LUMO gap
                    occupied = cp.where(mo_occ > 1e-8)[0]
                    if len(occupied) < len(eigvalues):
                        homo_idx = occupied[-1]
                        lumo_idx = homo_idx + 1
                        gap = (eigvalues[lumo_idx] - eigvalues[homo_idx])
                        print(f"\n\nHOMO-LUMO gap: {gap} au", flush=True)
                        print(f"HOMO-LUMO gap: {gap*Data.au2eVFactor:.3f} eV", flush=True)
                else:
                    with threadpool_limits(limits=ncores, user_api='blas'):
                        if self.sao:
                            eigvalues, eigvectors = self.solve(KS_sao, S_sao, orthogonalize=orthogonalize, x=x_ortho)
                        else:
                            eigvalues, eigvectors = self.solve(KS, S, orthogonalize=orthogonalize, x=x_ortho)
                    mo_occ = self.getOcc(mol, eigvalues, eigvectors)
                    if self.level_shift:
                        eigvalues[mo_occ == 0] -= self.level_shift
                    dmat = self.gen_dm(eigvectors, mo_occ)
                    if (has_exx and isDF) or XC_algo == 3:
                        # Low-rank factor of the new density (dmat = factor @ factor.T, CAO basis) for the RI-HF exchange
                        # and for the density on the grid
                        occ_idx = mo_occ > 0
                        dmat_factor = eigvectors[:, occ_idx] * np.sqrt(mo_occ[occ_idx])
                        if self.sao:
                            dmat_factor = c2sph_mat.T @ dmat_factor #SAO --> CAO
                    if self.sao:
                        dmat = basis.sph2cart_dmat_blockwise(dmat) #SAO --> CAO
                        # The above is the same as this
                        # dmat = c2sph_mat.T @ dmat @ c2sph_mat 
                    
                    # HOMO-LUMO gap
                    occupied = np.where(mo_occ > 1e-8)[0]
                    if len(occupied) < len(eigvalues):
                        homo_idx = occupied[-1]
                        lumo_idx = homo_idx + 1
                        gap = (eigvalues[lumo_idx] - eigvalues[homo_idx]) 
                        print(f"\n\nHOMO-LUMO gap: {gap} au", flush=True)
                        print(f"HOMO-LUMO gap: {gap*Data.au2eVFactor:.3f} eV", flush=True)
                durationKS = durationKS + timer() - startKS

                density_mixed = self.damping > 0 and energy_change > SCF_spin.DAMPING_END
                if density_mixed:
                    # keeps a part of the previous density; the orbitals are those of the new one
                    dmat = (1.0 - self.damping)*dmat + self.damping*dmat_old
                    dmat_factor = None
                    if self.use_gpu:
                        dmat_cp = cp.asarray(dmat, dtype=cp.float64)

                self.dmat = dmat
                self.mo_coefficients = eigvectors
                self.mo_energies = eigvalues
                self.mo_occupations = mo_occ

                
                            


            durationItr = timer() - startIter
            print('\n\nTime taken for the previous iteration: '+str(round(durationItr, 2))+' seconds \n\n', flush=True)
            if self.use_gpu:
                # Free memory of all GPUs
                for igpu in range(self.n_gpus):
                    cp.cuda.Device(igpu).use()
                    cp._default_memory_pool.free_all_blocks()

        
        self.converged = scf_converged
        # A converged SCF leaves the loop through `break`, before `itr` is incremented.
        self.niter = itr if scf_converged else itr-1

        # ... and before diagonalizing again, so the last iteration fitted the converged density
        # itself. Its gamma_P = sum_ij D_ij (ij|P) is one vector; DFT_Grad reuses it rather than
        # evaluating the three-center integrals of the same density a second time.
        self.df_fit = None
        """ The density fit of the converged density, which `DFT_Grad` uses again instead of repeating it. """
        if isDF and DF_algo in (11, 12) and scf_converged:
            last_fit = getattr(ints3c2e, 'last_fit', None)
            if last_fit is not None and last_fit[0] is self.dmat:
                gamma_fit = last_fit[1]
                gamma_fit = gamma_fit.get() if hasattr(gamma_fit, 'get') else np.asarray(gamma_fit)
                self.df_fit = {'DF_algo': DF_algo, 'dmat': self.dmat,
                               'gamma': np.array(gamma_fit, dtype=np.float64),
                               'threshold_schwarz': threshold_schwarz, 'strict_schwarz': strict_schwarz,
                               'sao': bool(self.sao),
                               'multipole_options': dict(getattr(self, 'multipole_options', None) or {})}

        # D3 dispersion is a function of the geometry alone, so it is evaluated once here rather than
        # inside the SCF loop; it cannot affect the converged density (see pyfock.Dispersion).
        self.Edisp = 0.0
        self.dispersion_method = dispersion_method
        if dispersion_method is not None:
            from . import Dispersion
            self.Edisp = Dispersion.d3_energy(mol, dispersion_method, version=self.dispersion_version,
                                              atm=self.dispersion_atm)
            Etot = Etot + self.Edisp
            # DFT_Grad and DFT_NumGrad read the energy here, and must see the one returned below
            self.Total_energy = Etot
            print('\n\n------------------------------------------------------', flush=True)
            print('DFT-D3 dispersion correction', flush=True)
            print('------------------------------------------------------', flush=True)
            print(Dispersion.citation(), flush=True)
            print('\nParametrisation: ' + str(dispersion_method) + ' / ' + str(self.dispersion_version)
                  + (' + ATM' if self.dispersion_atm else ' (two-body only)'), flush=True)
            print('Dispersion energy = ' + repr(self.Edisp) + ' Ha', flush=True)
            print('Total Energy (dispersion corrected) = ' + repr(Etot) + ' Ha', flush=True)
            print('------------------------------------------------------\n', flush=True)



        durationSCF = timer() - startSCF
        # print(dmat)
        print('\nTime taken : '+str(round(durationSCF, 2)) +' seconds.', flush=True)
        print('\n\n', flush=True)
        print('-------------------------------------------------------------', flush=True)
        print('Profiling (Wall times in seconds)', flush=True)
        print('-------------------------------------------------------------', flush=True)
        print('Preprocessing                          ', round(durationXCpreprocessing + durationAO_values + durationgrids_prune_rho + durationSchwarz, 2), flush=True)
        if isDF:
            print('Density Fitting                        ', round(durationDF, 2), flush=True)
            if DF_algo in (6, 10, 11, 12):
                print('    DF (gamma)                         ', round(durationDF_gamma, 2), flush=True)
                print('    DF (coeff)                         ', round(durationDF_coeff, 2), flush=True)
                print('    DF (Jtri)                          ', round(durationDF_Jtri, 2), flush=True)
                if cholesky:
                    print('    DF (Cholesky)                      ', round(durationDF_cholesky, 2), flush=True)
        if isDF and has_exx:
            print('Exchange matrix (RI-K)                 ', round(durationK, 2), flush=True)
        print('DIIS                                   ', round(durationDIIS, 2), flush=True)
        print('KS matrix diagonalization              ', round(durationKS, 2), flush=True)
        print('One electron Integrals (S, T, Vnuc)    ', round(duration1e, 2), flush=True)
        if isDF:
            print('Coulomb Integrals (2c2e + 3c2e)        ', round(durationCoulomb-durationSchwarz-durationDF_cholesky, 2), flush=True)
        if not isDF:
            print('Coulomb Integrals (4c2e)               ', round(durationCoulomb-durationSchwarz, 2), flush=True)
        print('Grids construction                     ', round(durationgrids, 2), flush=True)
        print('Exchange-Correlation Term              ', round(durationxc, 2), flush=True)
        if nonlocal_term is not None:
            print('Nonlocal Correlation                   ', round(durationnlc, 2), flush=True)
            print('    on the full grid in                ', nonlocal_term.evaluations, 'of', self.niter, 'iterations', flush=True)
            nonlocal_term.forget()
        totalTime = round(durationXCpreprocessing + durationAO_values + duration1e + durationCoulomb - durationDF_cholesky + \
            durationgrids + durationxc + durationnlc + durationDF + durationK + durationKS + durationDIIS + durationgrids_prune_rho, 2)
        print('Misc.                                  ', round(durationSCF - totalTime, 2), flush=True)
        print('Complete SCF                           ', round(durationSCF, 2), flush=True)

        if self.use_gpu:
            # Free memory of all GPUs
            for igpu in range(self.n_gpus):
                cp.cuda.Device(igpu).use()
                cp._default_memory_pool.free_all_blocks()

            # Switch back to main GPU
            cp.cuda.Device(0).use()
        blas_limiter.restore_original_limits()
        rt_tddft = self.rt_tddft
        if xc_plan is not None and not rt_tddft:
            # The plan stays on the object for DFT_Grad; the AO cache (possibly GBs) and the thread
            # workspaces are released, as the per-batch cache of the other algorithms is.
            xc_plan.cache = None
            xc_plan._ws.clear()
            if getattr(xc_plan, '_gpu_data', None) is not None:
                xc_plan._gpu_data.release_ao_cache()
        if rt_tddft:
            if xc_bf_screen and save_ao_values:
                return Etot, dmat, list_nonzero_indices, count_nonzero_indices, list_ao_values, list_ao_grad_values
            if xc_bf_screen and not save_ao_values:
                return Etot, dmat, list_nonzero_indices, count_nonzero_indices
            if not xc_bf_screen and not save_ao_values:
                return Etot, dmat
        elif spin_polarized:
            return Etot, self.dmat_alpha, self.dmat_beta
        else:
            return Etot, dmat
        

    

    

        

        
