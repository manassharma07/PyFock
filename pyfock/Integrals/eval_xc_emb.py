"""
Grid terms of frozen-density embedding (FDE) and subsystem DFT (sDFT) on the CPU.

In both methods the density is a sum of subsystem densities, ``rho_t = sum_I rho_I``, and the
energy contains, next to the exchange-correlation energy of every subsystem, the
non-additive exchange-correlation and kinetic energies

    E_xc^nadd = E_xcn[rho_t] - sum_I E_xcn[rho_I],      T_s^nadd = T[rho_t] - sum_I T[rho_I],

where ``E_xcn`` is an LDA or GGA functional and ``T`` an approximate kinetic-energy functional
(:mod:`pyfock.XC.kinetic`). The Kohn-Sham matrix of subsystem ``I`` therefore needs the matrix
elements, over the basis functions of ``I``, of

    v_I = v_sub[rho_I] + (v_xcn[rho_t] - v_xcn[rho_I]) + (v_T[rho_t] - v_T[rho_I]).

When the subsystems use the functional of the non-additive term themselves (``same_xc``), the
first three terms collapse to ``v_xc[rho_t]``: one functional evaluation at the total density.

Everything is integrated on one grid with the machinery of the exchange-correlation
algorithm 3 (:mod:`pyfock.Integrals.eval_xc_3`: leaves of a k-d partition with their own shell
lists, one Numba parallel region, functionals evaluated inside it). The basis functions of a
leaf are evaluated shell by shell over all its points (one row per function, a tabulated
exponential for the contracted radial parts), so that these loops vectorize. Two drivers cover
the two situations that occur:

:func:`eval_embedded`
    One *active* density, given by a density matrix, embedded in a *frozen* background density
    that is stored on the grid (:func:`density_on_grid`, :func:`make_background`). This is the
    freeze-and-thaw step of FDE: the frozen subsystem costs nothing during the SCF of the
    active one. The plan is the active system's ``XCPlan``; leaves that no active function
    reaches are skipped, and they do not contribute to the non-additive energies either
    (there ``rho_t = rho_bg`` and the integrands vanish identically).

:func:`eval_subsystems`
    All subsystems at once, each expanded in its own basis functions (monomolecular
    expansion), i.e. a block-diagonal density matrix in the basis of the whole system. Every
    leaf evaluates the basis functions it needs once, builds each subsystem's density from that
    subsystem's block, evaluates the functionals of the total density once, and contracts every
    subsystem's potential with its own functions only: the two matrix products per leaf cost
    ``sum_I n_I^2`` instead of ``(sum_I n_I)^2``. The subsystem blocks of the potential are
    accumulated per thread and reduced in a fixed order.

The functionals are the natively implemented ones (LDA, GGA; meta-GGAs for the subsystem
functional of :func:`eval_embedded`). The Numba kernels are in
:mod:`pyfock.Integrals.eval_xc_emb_helpers`.
"""
import numpy as np
import numba
from threadpoolctl import threadpool_limits

from pyfock import XC
from pyfock.XC import kinetic
from .eval_xc_2 import _xc_functionals
from .eval_xc_3 import (_run_kernel, _resolve_native_kernel_functionals, _EMPTY, _EMPTY_I)
from .eval_xc_3_helpers import _assemble_v
from .eval_xc_emb_helpers import (NACC, _emb_kernel, _sub_kernel, _energy_density_kernel, _build_ao_cache_seg,
                                  emb_workspace_size, sub_workspace_size, max_segments)

__all__ = ['EmbeddingFunctionals', 'Background', 'density_on_grid', 'make_background', 'build_ao_cache',
           'eval_embedded', 'SubsystemGrid', 'subsystem_density', 'eval_subsystems']


# ---------------------------------------------------------------------------------------
# Functionals
# ---------------------------------------------------------------------------------------
def _resolve_xc(xc):
    """Functional specification (name, ID, list of names or IDs) -> list of LibXC IDs."""
    if isinstance(xc, str):
        return [int(v) for v in XC.resolve_functional(xc)]
    if isinstance(xc, (int, np.integer)):
        return [int(xc)]
    ids = []
    for item in xc:
        ids.append(int(XC.get_functional_id(item)) if isinstance(item, str) else int(item))
    return ids


# Semilocal functional used for the non-additive term when the subsystem functional is a global
# hybrid and none is given: the GGA the hybrid is built on (B3LYP, B3LYP5 -> BLYP; PBE0 -> PBE).
_HYBRID_PARENT = {402: [106, 131], 475: [106, 131], 406: [101, 130]}


class EmbeddingFunctionals:
    """
    The three functionals of an embedding calculation, resolved into the tables the kernels take.

    Parameters
    ----------
    xc : str, int or list
        Exchange-correlation functional of the subsystem (as for :class:`pyfock.DFT`; LDA, GGA,
        meta-GGA or, with ``hybrid=True``, a global hybrid).
    xc_nadd : str, int, list or None
        Functional of the non-additive exchange-correlation term (LDA or GGA). ``None`` takes
        ``xc`` when that is an LDA or GGA, PBE for a meta-GGA, and for a global hybrid the GGA it
        is built on (BLYP for B3LYP, PBE for PBE0).
    kedf : str, int, list or None
        Kinetic-energy functional of the non-additive kinetic term (see
        :func:`pyfock.XC.kinetic.resolve_kedf`); ``None`` leaves the term out.
    hybrid : bool
        Accept a global hybrid for ``xc``. The tables then hold its semilocal part, and ``exx``
        the fraction of exact exchange, which the caller has to add (:class:`pyfock.FDE`).

    ``exx`` is 0 for a functional without exact exchange.
    """

    def __init__(self, xc, xc_nadd=None, kedf='LC94', hybrid=False):
        self.xc_ids = _resolve_xc(xc)
        self.exx = float(sum(XC.get_exx_coefficient(fid) for fid in self.xc_ids
                             if XC.is_hybrid(fid)))
        if self.exx != 0.0 and not hybrid:
            raise NotImplementedError('Hybrid functionals are not supported here: the exact exchange of the '
                                      'subsystems is only implemented in pyfock.FDE.')
        funcs, self.fam_s = _xc_functionals(self.xc_ids, False)
        native = _resolve_native_kernel_functionals(funcs, False)
        if native is None:
            raise NotImplementedError('The functional ' + str(self.xc_ids) + ' is not one of the natively '
                                      'implemented functionals; the embedding kernels need those.')
        self.fids_s, self.coefs_s = native
        if xc_nadd is None:
            if self.exx != 0.0:
                self.xc_nadd_ids = list(_HYBRID_PARENT.get(self.xc_ids[0], [101, 130]))
            else:
                self.xc_nadd_ids = list(self.xc_ids) if self.fam_s <= 2 else [101, 130]
        else:
            self.xc_nadd_ids = _resolve_xc(xc_nadd)
        funcs_n, self.fam_n = _xc_functionals(self.xc_nadd_ids, False)
        if self.fam_n > 2 or any(XC.is_hybrid(fid) for fid in self.xc_nadd_ids):
            raise ValueError('The non-additive exchange-correlation functional has to be an explicit functional '
                             'of the density (LDA or GGA).')
        native_n = _resolve_native_kernel_functionals(funcs_n, False)
        if native_n is None:
            raise NotImplementedError('The functional ' + str(self.xc_nadd_ids) + ' is not one of the natively '
                                      'implemented functionals; the embedding kernels need those.')
        self.fids_n, self.coefs_n = native_n
        self.same_xc = sorted(self.xc_ids) == sorted(self.xc_nadd_ids)
        if kedf is None:
            self.kedf_ids = []
            self.fam_k = 1
            self.forms_k = np.zeros(1, dtype=np.int64)
            self.params_k = np.zeros((1, 8), dtype=np.float64)
            self.coefs_k = np.zeros(1, dtype=np.float64)
        else:
            self.kedf_ids = kinetic.resolve_kedf(kedf)
            self.fam_k = kinetic.kedf_family(self.kedf_ids)
            self.forms_k, self.params_k = kinetic.kedf_tables(self.kedf_ids)
            self.coefs_k = np.ones(len(self.kedf_ids), dtype=np.float64)
        self.nk = len(self.kedf_ids)
        self.nd = 4 if max(self.fam_s, self.fam_n, self.fam_k) >= 2 else 1
        """1: only the values of the basis functions are needed, 4: values and gradients."""

    def describe(self, who='the subsystems'):
        text = ['Exchange-correlation functional of ' + who + ': ' + str(self.xc_ids)
                + ('' if self.exx == 0.0 else ' (global hybrid with %.4g of exact exchange)' % self.exx)]
        for fid in self.xc_ids:
            text.append('  ' + XC.get_functional_citation(fid))
        if self.same_xc:
            text.append('Non-additive exchange-correlation functional: the same.')
        else:
            text.append('Non-additive exchange-correlation functional: ' + str(self.xc_nadd_ids))
            for fid in self.xc_nadd_ids:
                text.append('  ' + XC.get_functional_citation(fid))
        if self.nk == 0:
            text.append('Non-additive kinetic-energy functional: none.')
        else:
            text.append('Non-additive kinetic-energy functional: '
                        + ' + '.join(kinetic.get_kedf_name(fid) for fid in self.kedf_ids))
            for fid in self.kedf_ids:
                text.append('  ' + kinetic.get_kedf_citation(fid))
        return '\n'.join(text)


# ---------------------------------------------------------------------------------------
# Densities on the grid
# ---------------------------------------------------------------------------------------
def _threads(ncores):
    nthreads = min(max(1, int(ncores)), int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(nthreads)
    return nthreads


def density_on_grid(plan, dmat, nd=4, ncores=1, cache=None):
    """
    Density (and, with ``nd = 4``, its gradient) of the density matrix ``dmat`` on the grid of
    ``plan``, in the order of the plan's points (``plan.coords``).

    Returns ``(rho (N,), grad (3, N))``; ``grad`` is a zero-size array for ``nd = 1``.
    """
    nthreads = _threads(ncores)
    dmat = np.ascontiguousarray(dmat, dtype=np.float64)
    if dmat.shape != (plan.nbf, plan.nbf):
        raise ValueError('dmat has the wrong shape for this plan.')
    fam = 2 if nd == 4 else 1
    if cache is not None and (cache.plan is not plan or cache.nd != nd):
        cache = None
    bin_ptr, bin_blocks = plan.bins(nthreads, cache is not None)
    rho = np.zeros(plan.ngrids)
    grad = np.zeros((3, plan.ngrids)) if nd == 4 else np.zeros((3, 0))
    with threadpool_limits(limits=1, user_api='blas'):
        _run_kernel(plan, 1, nd, fam, dmat, _EMPTY_I, _EMPTY, cache, bin_ptr, bin_blocks, nthreads,
                    _EMPTY, np.zeros(plan.nmacro), np.zeros(plan.nmacro), rho_g=rho, grad_g=grad)
    return rho, grad


class Background:
    """A frozen density on a grid: ``rho``, ``grad (3, N)`` and the energy densities ``exn`` and
    ``ek`` of the non-additive xc functional and of the kinetic functional (see
    :func:`make_background`)."""

    def __init__(self, rho, grad, exn, ek):
        self.rho = rho
        self.grad = grad
        self.exn = exn
        self.ek = ek


def make_background(funcs, rho, grad, weights=None, ncores=1):
    """
    Wrap a density on the grid as the frozen background of :func:`eval_embedded`.

    Parameters
    ----------
    funcs : EmbeddingFunctionals
    rho, grad : ndarray
        Density ``(N,)`` and gradient ``(3, N)`` in the order of the plan's points
        (``grad`` may be empty when ``funcs.nd == 1``).
    weights : ndarray, optional
        Grid weights (plan order). When given, the energies ``E_xcn`` and ``T`` of the
        background on the whole grid are stored as ``Exc`` and ``T``.
    """
    _threads(ncores)
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    ng = rho.shape[0]
    if funcs.nd == 4:
        grad = np.ascontiguousarray(grad, dtype=np.float64)
        if grad.shape != (3, ng):
            raise ValueError('grad must have the shape (3, N).')
    else:
        grad = np.zeros((3, ng))
    exn = np.empty(ng)
    ek = np.empty(ng)
    _energy_density_kernel(rho, grad, funcs.nd, funcs.fids_n, funcs.coefs_n, funcs.nk, funcs.forms_k,
                           funcs.params_k, funcs.coefs_k, exn, ek, 4096)
    bg = Background(rho, grad, exn, ek)
    if weights is not None:
        bg.Exc = float(np.dot(weights, exn))
        bg.T = float(np.dot(weights, ek))
        bg.nelec = float(np.dot(weights, rho))
    return bg


def zero_background(funcs, ngrids):
    """The background of an isolated system."""
    z = np.zeros(ngrids)
    return Background(z, np.zeros((3, ngrids)), z, z)


# ---------------------------------------------------------------------------------------
# One active density on a frozen background
# ---------------------------------------------------------------------------------------
def _radial_tables(plan):
    """
    Contracted radial part of every shell for the basis-function kernel of the embedding modules:
    ``sh_coef (nsh, maxprim)``, the coefficients of the first Cartesian component of the shell, and
    ``bf_scale (nbf,)``, the factor of every other component (their normalizations differ by one
    number). Computed once per plan.
    """
    tables = getattr(plan, '_emb_tables', None)
    if tables is None:
        sd = plan.shell
        bf_coef = sd['bf_coef']
        sh_bf0 = sd['sh_bf0']
        sh_coef = np.ascontiguousarray(bf_coef[sh_bf0])
        bf_scale = np.ones(plan.nbf)
        for s in range(plan.nsh):
            i0 = int(sh_bf0[s])
            npr = int(sd['sh_nprim'][s])
            pmax = int(np.argmax(np.abs(bf_coef[i0, :npr])))
            for i in range(i0, i0 + int(sd['sh_nbf'][s])):
                bf_scale[i] = bf_coef[i, pmax] / bf_coef[i0, pmax]
                if not np.allclose(bf_coef[i, :npr], bf_scale[i] * bf_coef[i0, :npr], rtol=1e-12, atol=0.0):
                    raise ValueError('Basis function normalization does not factorize over the primitives of its shell.')
        tables = (sh_coef, bf_scale)
        plan._emb_tables = tables
    return tables


def build_ao_cache(plan, nd, ncores=1):
    """
    Keep the basis functions (``nd = 1``) or the basis functions and their gradients (``nd = 4``)
    of every leaf of ``plan`` for :func:`eval_embedded` (stored on the plan; ``nd`` times 8 bytes
    per basis function and grid point of every leaf). Returns the size in GB.
    """
    _threads(ncores)
    sd = plan.shell
    sh_coef, bf_scale = _radial_tables(plan)
    k = (plan.leaf_hi - plan.leaf_lo).astype(np.int64)
    ptr = np.zeros(plan.nleaf + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(int(nd) * k * plan.leaf_nbf.astype(np.int64))
    data = np.empty(int(ptr[-1]))
    _build_ao_cache_seg(plan.coords, plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh, plan.leaf_nbf,
                        sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sh_coef, sd['sh_bf0'],
                        sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], bf_scale, int(nd), ptr, data, plan.max_k)
    plan._emb_cache = (int(nd), ptr, data)
    return data.nbytes / 1e9


def eval_embedded(plan, dmat, funcs, background, ncores=1, pot_sub=True, decompose=False, use_cache=True):
    """
    Energy terms and potential matrix of an active density embedded in a frozen background.

    Parameters
    ----------
    plan : XCPlan
        Grid partition for the basis of the active system (:func:`pyfock.Integrals.eval_xc_3.build_xc_plan`).
    dmat : (nbf, nbf) ndarray
        Density matrix of the active system (Cartesian AO basis).
    funcs : EmbeddingFunctionals
    background : Background
        Frozen density on the grid of the plan (plan order).
    pot_sub : bool
        With ``False`` the potential of the subsystem functional itself is left out, so that the
        returned matrix is the non-additive (xc + kinetic) embedding potential alone.
    decompose : bool
        Also evaluate the xc functional at the active density when the subsystem and non-additive
        functionals coincide, so that ``E_sub`` and ``Exc_nadd`` are available separately.
    use_cache : bool
        Use the basis functions kept by :func:`build_ao_cache` when they are there.

    Returns
    -------
    en : dict
        ``nelec`` (electrons of the active density), ``Exc`` (xc energy of the active subsystem
        plus the non-additive xc energy, i.e. what the xc energy of the total system changes by
        when the active density is added to the background), ``T_nadd``, and, when available,
        ``E_sub`` and ``Exc_nadd`` separately; the raw terms are ``Exc_tot``, ``Exc_act``,
        ``Exc_bg``, ``T_tot``, ``T_act``, ``T_bg`` (the background terms on the leaves of the
        active system only).
    v : (nbf, nbf) ndarray
        Potential matrix.
    """
    nthreads = _threads(ncores)
    nbf = plan.nbf
    dmat = np.ascontiguousarray(dmat, dtype=np.float64)
    if dmat.shape != (nbf, nbf):
        raise ValueError('dmat has the wrong shape for this plan.')
    if background.rho.shape[0] != plan.ngrids:
        raise ValueError('The background density was made for a different grid.')
    nd = funcs.nd
    sd = plan.shell
    sh_coef, bf_scale = _radial_tables(plan)
    cache = getattr(plan, '_emb_cache', None) if use_cache else None
    cache_flag = 0
    cache_data = _EMPTY
    cache_ptr = _EMPTY_I
    if cache is not None and cache[0] == nd:
        cache_flag = 1
        cache_ptr = cache[1]
        cache_data = cache[2]
    bin_ptr, bin_blocks = plan.bins(nthreads, bool(cache_flag))
    key = (nthreads, emb_workspace_size(plan.max_k, plan.max_nb, plan.max_nbM), plan.nsh + plan.max_nb)
    ws = getattr(plan, '_ws_emb', None)
    if ws is None or ws[0] != key:
        ws = (key, np.empty((key[0], key[1])), np.empty((key[0], key[2]), dtype=np.int64))
        plan._ws_emb = ws
    V_store = np.empty(int(plan.store_ptr[-1]), dtype=np.float64)
    acc = np.zeros((plan.nmacro, NACC))
    decompose = bool(decompose) or not pot_sub
    with threadpool_limits(limits=1, user_api='blas'):
        _emb_kernel(nd, funcs.fam_s, plan.coords, plan.weights, dmat,
                    sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sh_coef, sd['sh_bf0'],
                    sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], bf_scale,
                    plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                    plan.macro_leaf_lo, plan.macro_leaf_hi, plan.macro_sh_ptr, plan.macro_sh, plan.macro_bf_ptr,
                    plan.macro_bf, plan.store_ptr, bin_ptr, bin_blocks, nthreads,
                    funcs.fids_s, funcs.coefs_s, funcs.same_xc, funcs.fids_n, funcs.coefs_n,
                    funcs.nk, funcs.forms_k, funcs.params_k, funcs.coefs_k,
                    bool(pot_sub), decompose,
                    background.rho, background.grad, background.exn, background.ek,
                    cache_data, cache_ptr, cache_flag,
                    V_store, acc, plan.max_k, plan.max_nb, plan.max_nbM, ws[1], ws[2])
        nbands = max(1, min(nbf, 8 * nthreads))
        v = _assemble_v(V_store, plan.store_ptr, plan.macro_bf_ptr, plan.macro_bf, nbf, nbands)
    a = acc.sum(axis=0)
    en = {'nelec': float(a[0]), 'Exc_tot': float(a[2]), 'Exc_bg': float(a[4]),
          'T_tot': float(a[5]), 'T_act': float(a[6]), 'T_bg': float(a[7]), 'nelec_bg': float(a[8])}
    en['T_nadd'] = en['T_tot'] - en['T_act'] - en['T_bg']
    if funcs.same_xc:
        en['Exc'] = en['Exc_tot'] - en['Exc_bg']
        if decompose:
            en['Exc_act'] = float(a[3])
            en['E_sub'] = float(a[1])
            en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act'] - en['Exc_bg']
    else:
        en['Exc_act'] = float(a[3])
        en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act'] - en['Exc_bg']
        if pot_sub or decompose:
            en['E_sub'] = float(a[1])
            en['Exc'] = en['E_sub'] + en['Exc_nadd']
    return en, v


# ---------------------------------------------------------------------------------------
# Many subsystems in their own basis functions
# ---------------------------------------------------------------------------------------
class SubsystemGrid:
    """
    What :func:`eval_subsystems` needs besides the grid partition: which subsystem every shell of
    the (whole-system) basis belongs to, the layout of the density-matrix blocks, the static
    schedule and the per-thread workspaces.

    Parameters
    ----------
    plan : XCPlan
        Partition of the grid for the basis of the whole system.
    shell_subsystem : (nshells,) int array
        Subsystem index of every shell. The shells of a subsystem have to be consecutive.
    """

    def __init__(self, plan, shell_subsystem):
        sd = plan.shell
        sh_sub = np.ascontiguousarray(shell_subsystem, dtype=np.int64)
        if sh_sub.shape[0] != plan.nsh:
            raise ValueError('shell_subsystem must give one subsystem per shell of the basis.')
        if plan.nsh > 1 and np.any(np.diff(sh_sub) < 0):
            raise ValueError('The shells of every subsystem must be consecutive and the subsystems in ascending order.')
        self.plan = plan
        self.sh_sub = sh_sub
        self.nsub = int(sh_sub.max()) + 1 if plan.nsh > 0 else 0
        sh_nbf = sd['sh_nbf']
        sh_bf0 = sd['sh_bf0']
        self.sub_n = np.bincount(sh_sub, weights=sh_nbf, minlength=self.nsub).astype(np.int64)
        sub_bf0 = np.zeros(self.nsub, dtype=np.int64)
        sub_bf0[1:] = np.cumsum(self.sub_n)[:-1]
        self.sub_bf0 = sub_bf0
        """First basis function (of the whole-system basis) of every subsystem."""
        self.sh_loc = np.ascontiguousarray(sh_bf0 - sub_bf0[sh_sub], dtype=np.int64)
        self.sub_ptr = np.zeros(self.nsub + 1, dtype=np.int64)
        self.sub_ptr[1:] = np.cumsum(self.sub_n ** 2)
        """Offsets of the subsystem blocks in the flat density-matrix and potential arrays."""
        self.sh_coef, self.bf_scale = _radial_tables(plan)
        self.max_seg, self.max_segn = max_segments(plan.leaf_sh_ptr, plan.leaf_sh, sh_sub, sh_nbf)
        self.max_seg = max(1, int(self.max_seg))
        self.max_segn = max(1, int(self.max_segn))
        # cost of a leaf: basis functions (linear) and the matrix products of every subsystem
        k = (plan.leaf_hi - plan.leaf_lo).astype(np.float64)
        n = plan.leaf_nbf.astype(np.float64)
        self._leaf_cost = 60.0 * k * n + 4.0 * k * n * min(float(self.max_segn), 8.0) + 1.0
        self._bins = {}
        self._ws = {}

    def bins(self, nthreads, chunks_per_thread=32):
        """Static schedule: the leaves are cut into consecutive chunks (neighbours in space) of equal
        estimated cost, and the chunks are dealt out to the threads in turn, so that the errors of
        the cost estimate, which vary slowly in space, average out over each thread's share."""
        nthreads = int(nthreads)
        if nthreads not in self._bins:
            nleaf = self.plan.nleaf
            nchunks = max(nthreads, min(nleaf, nthreads * int(chunks_per_thread)))
            csum = np.cumsum(self._leaf_cost) if nleaf > 0 else np.zeros(0)
            total = csum[-1] if nleaf > 0 else 0.0
            cuts = np.zeros(nchunks + 1, dtype=np.int64)
            if nleaf > 0:
                cuts[1:nchunks] = np.searchsorted(csum, total * np.arange(1, nchunks) / nchunks)
            cuts[nchunks] = nleaf
            lists = [[] for _ in range(nthreads)]
            for c in range(nchunks):
                lists[c % nthreads].append(np.arange(cuts[c], cuts[c + 1], dtype=np.int64))
            bin_ptr = np.zeros(nthreads + 1, dtype=np.int64)
            leaves = []
            for t in range(nthreads):
                mine = np.concatenate(lists[t]) if lists[t] else np.zeros(0, dtype=np.int64)
                leaves.append(mine)
                bin_ptr[t + 1] = bin_ptr[t] + mine.shape[0]
            self._bins[nthreads] = (bin_ptr, np.ascontiguousarray(np.concatenate(leaves)) if leaves else np.zeros(0, np.int64))
        return self._bins[nthreads]

    def workspace(self, nthreads, nd):
        key = (int(nthreads), int(nd))
        if key not in self._ws:
            self._ws.clear()
            nw, ni = sub_workspace_size(nd, self.plan.max_k, self.plan.max_nb, self.max_seg, self.max_segn)
            self._ws[key] = (np.empty((key[0], nw)), np.empty((key[0], ni), dtype=np.int64),
                             np.empty((key[0], int(self.sub_ptr[-1]))))
        return self._ws[key]

    def pack(self, blocks):
        """Density-matrix blocks (one ``(n_I, n_I)`` array per subsystem) as the flat array the kernel reads."""
        flat = np.empty(int(self.sub_ptr[-1]))
        for I, D in enumerate(blocks):
            flat[self.sub_ptr[I]:self.sub_ptr[I + 1]] = np.asarray(D, dtype=np.float64).ravel()
        return flat

    def unpack(self, flat):
        """The inverse of :meth:`pack`: a list of ``(n_I, n_I)`` views."""
        return [flat[self.sub_ptr[I]:self.sub_ptr[I + 1]].reshape(self.sub_n[I], self.sub_n[I])
                for I in range(self.nsub)]

    def describe(self):
        plan = self.plan
        return ('Subsystem grid: ' + str(self.nsub) + ' subsystems on ' + str(plan.ngrids) + ' points in '
                + str(plan.nleaf) + ' leaves; basis functions per leaf: ' + str(int(np.round(plan.leaf_nbf.mean())))
                + ' on average, from at most ' + str(self.max_seg) + ' subsystems (at most ' + str(self.max_segn)
                + ' functions of one subsystem)')


def subsystem_density(sgrid, D_flat, ncores=1, small_n=8):
    """
    Total density ``sum_I rho_I`` of the subsystem density-matrix blocks ``D_flat`` on the grid
    of ``sgrid`` (in the order of the plan's points); used to prune the grid.
    """
    nthreads = _threads(ncores)
    plan = sgrid.plan
    sd = plan.shell
    D_flat = np.ascontiguousarray(D_flat, dtype=np.float64)
    bin_ptr, bin_leaves = sgrid.bins(nthreads)
    ws, iws, V_thr = sgrid.workspace(nthreads, 1)
    rho = np.zeros(plan.ngrids)
    ids = np.zeros(1, dtype=np.int64)
    one = np.zeros(1)
    with threadpool_limits(limits=1, user_api='blas'):
        _sub_kernel(1, 1, plan.coords, plan.weights, D_flat, sgrid.sub_ptr, sgrid.sub_n, sgrid.sh_sub, sgrid.sh_loc,
                    sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sgrid.sh_coef, sd['sh_bf0'],
                    sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], sgrid.bf_scale,
                    plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                    bin_ptr, bin_leaves, nthreads,
                    ids, one, True, ids, one, 0, ids, np.zeros((1, 8)), one,
                    _EMPTY, np.zeros((3, 0)), False, 1, rho, 0.0, 0.0,
                    V_thr, np.zeros((nthreads, NACC)), np.zeros((nthreads, sgrid.nsub, 3)),
                    plan.max_k, plan.max_nb, sgrid.max_seg, sgrid.max_segn, int(small_n), ws, iws)
    return rho


def eval_subsystems(sgrid, D_flat, funcs, ncores=1, background=None, small_n=8, rho_sub=1e-13, rho_xc=None):
    """
    Exchange-correlation and non-additive kinetic terms of subsystem DFT in the monomolecular
    basis expansion: all subsystems in one pass over the grid.

    Parameters
    ----------
    sgrid : SubsystemGrid
    D_flat : ndarray
        Density-matrix blocks of the subsystems (``sgrid.pack``).
    funcs : EmbeddingFunctionals
        The subsystem functional may be an LDA, a GGA or a meta-GGA (the semilocal part of a
        hybrid; its exact exchange is the caller's business).
    background : Background, optional
        An additional frozen density on the grid (plan order), which is part of the total
        density but not relaxed.
    small_n : int
        Groups of at most this many functions of one subsystem on a leaf are contracted with
        explicit loops instead of BLAS calls.
    rho_sub : float
        The terms of a subsystem's own density (the kinetic functional of ``rho_I`` and, when the
        two xc functionals differ, the xc functionals of ``rho_I``) are evaluated only at the
        points where ``rho_I`` exceeds this value. Most (subsystem, point) pairs on a grid of the
        whole system are far tails of a subsystem, where these terms are negligible.
    rho_xc : float, optional
        Separate (larger) value for the xc functionals of ``rho_I``, which are needed only when
        the subsystem and the non-additive functionals differ (default: ``rho_sub``). What is
        dropped is the difference of the two functionals at very low density, while a meta-GGA
        costs ten times a GGA per point and every point lies in the tails of several subsystems.

    Returns
    -------
    en : dict
        ``nelec``; ``Exc`` (sum of the subsystem xc energies and the non-additive xc energy);
        ``T_nadd``; the raw terms ``Exc_tot``, ``Exc_act`` (sum over the subsystems; evaluated
        when the two xc functionals differ), ``E_sub``, ``T_tot``, ``T_act``; and
        ``subsystems``, an ``(nsub, 3)`` array with the electrons, the subsystem xc energy (when
        evaluated) and the kinetic-functional energy of every subsystem.
    V_flat : ndarray
        Potential-matrix blocks in the layout of ``D_flat``.
    """
    nthreads = _threads(ncores)
    plan = sgrid.plan
    sd = plan.shell
    nd = funcs.nd
    D_flat = np.ascontiguousarray(D_flat, dtype=np.float64)
    if D_flat.shape[0] != sgrid.sub_ptr[-1]:
        raise ValueError('D_flat has the wrong length.')
    bin_ptr, bin_leaves = sgrid.bins(nthreads)
    ws, iws, V_thr = sgrid.workspace(nthreads, nd)
    V_thr[:] = 0.0
    acc = np.zeros((nthreads, NACC))
    acc_sub = np.zeros((nthreads, sgrid.nsub, 3))
    if background is None:
        rho_bg = _EMPTY
        grad_bg = np.zeros((3, 0))
        has_bg = False
    else:
        if background.rho.shape[0] != plan.ngrids:
            raise ValueError('The background density was made for a different grid.')
        rho_bg = background.rho
        grad_bg = background.grad
        has_bg = True
    with threadpool_limits(limits=1, user_api='blas'):
        _sub_kernel(nd, int(funcs.fam_s), plan.coords, plan.weights, D_flat, sgrid.sub_ptr, sgrid.sub_n, sgrid.sh_sub,
                    sgrid.sh_loc,
                    sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sgrid.sh_coef, sd['sh_bf0'],
                    sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], sgrid.bf_scale,
                    plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                    bin_ptr, bin_leaves, nthreads,
                    funcs.fids_s, funcs.coefs_s, funcs.same_xc, funcs.fids_n, funcs.coefs_n,
                    funcs.nk, funcs.forms_k, funcs.params_k, funcs.coefs_k,
                    rho_bg, grad_bg, has_bg, 0, _EMPTY, float(rho_sub),
                    float(rho_sub if rho_xc is None else rho_xc),
                    V_thr, acc, acc_sub, plan.max_k, plan.max_nb, sgrid.max_seg, sgrid.max_segn, int(small_n),
                    ws, iws)
    M = V_thr.sum(axis=0)
    V_flat = np.empty_like(M)
    for I in range(sgrid.nsub):
        n = sgrid.sub_n[I]
        blk = M[sgrid.sub_ptr[I]:sgrid.sub_ptr[I + 1]].reshape(n, n)
        V_flat[sgrid.sub_ptr[I]:sgrid.sub_ptr[I + 1]] = (blk + blk.T).ravel()
    a = acc.sum(axis=0)
    en = {'nelec': float(a[0]), 'Exc_tot': float(a[2]), 'T_tot': float(a[5]), 'T_act': float(a[6]),
          'subsystems': acc_sub.sum(axis=0)}
    en['T_nadd'] = en['T_tot'] - en['T_act']
    if funcs.same_xc:
        en['Exc'] = en['Exc_tot']
    else:
        en['E_sub'] = float(a[1])
        en['Exc_act'] = float(a[3])
        en['Exc_nadd'] = en['Exc_tot'] - en['Exc_act']
        en['Exc'] = en['E_sub'] + en['Exc_nadd']
    if has_bg:
        bg_exc = float(np.dot(plan.weights, background.exn))
        bg_t = float(np.dot(plan.weights, background.ek))
        en['Exc_bg'] = bg_exc
        en['T_bg'] = bg_t
        en['T_nadd'] -= bg_t
        en['Exc'] -= bg_exc
        if 'Exc_nadd' in en:
            en['Exc_nadd'] -= bg_exc
    return en, V_flat
