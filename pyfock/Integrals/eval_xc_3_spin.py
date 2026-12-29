"""
Exchange-correlation energy and the two potential matrices of a spin-polarized density on the CPU: the counterpart of
:mod:`pyfock.Integrals.eval_xc_3`, on the same ``XCPlan`` (partition of the grid, screening, schedule and AO cache).

With the densities rho_s, sigma_ab = grad rho_a . grad rho_b and tau_s of the two spins, the potential matrix of spin a
is

    V_ij = int [v_a phi_i phi_j + (2 v_aa grad rho_a + v_ab grad rho_b) . grad(phi_i phi_j) + v_tau_a / 2 grad phi_i . grad phi_j]

with the derivatives v of the energy per volume. The basis functions of a leaf are evaluated once for both spins, so a
spin-polarized evaluation costs less than two closed-shell ones.

Native functionals (:mod:`pyfock.XC.pointwise_spin`) are evaluated in one pass over the grid. When one of the
functionals has no native spin-polarized version, the densities of the whole grid are computed first, pylibxc evaluates
that functional on them, and a second pass builds the potentials.
"""
from concurrent.futures import ThreadPoolExecutor
from timeit import default_timer as timer

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from pyfock import XC
from .eval_xc_3 import AOCache, _get_plan
from .eval_xc_3_helpers import _assemble_v
from .eval_xc_3_spin_helpers import _xc3_kernel_spin, eval_functional_points_spin, xc_workspace_size_spin

__all__ = ['eval_xc_3_spin', 'spin_functionals', 'eval_functionals_spin']

_EMPTY = np.zeros(0)
_EMPTY2 = np.zeros((2, 0))
_EMPTY3 = np.zeros((2, 3, 0))
_EMPTY_I = np.zeros(1, dtype=np.int64)


def _id_arrays(components):
    return (np.array([fid for _, fid in components], dtype=np.int64), np.array([c for c, _ in components], dtype=np.float64))


def spin_functionals(funcid, use_libxc=False):
    """
    The functionals ``funcid`` (an ID or a list) for a spin-polarized evaluation: ``(native, libxc, family)`` with the ID
    and coefficient arrays ``(fids_x, coefs_x, fids_c, coefs_c)`` of the native components, a list of
    ``(coefficient, polarized pylibxc functional, family)`` and the overall semilocal family (1 LDA, 2 GGA, 4 meta-GGA).

    Raises an ImportError that names the functional when it needs pylibxc and that is not installed.
    """
    ids = [int(funcid)] if isinstance(funcid, (int, np.integer)) else [int(f) for f in funcid]
    if use_libxc:
        exchange, correlation, rest = [], [], [(1.0, fid) for fid in ids]
    else:
        exchange, correlation, rest = XC.spin_components(ids)
    families = [XC.get_semilocal_family(fid) for _, fid in exchange + correlation]
    libxc = []
    if rest:
        try:
            import pylibxc
        except ImportError as error:
            raise ImportError('PyFock has no spin-polarized version of the functional '
                              + ', '.join(str(fid) for _, fid in rest) + ' (LibXC ID) yet, and pylibxc, which has one, is not '
                              'installed (pip install pylibxc).') from error
        for coef, fid in rest:
            fn = pylibxc.LibXCFunctional(int(fid), 'polarized')
            family = XC.LIBXC_FAMILY_TO_SEMILOCAL[fn.get_family()]
            libxc.append((coef, fn, family))
            families.append(family)
    return (*_id_arrays(exchange), *_id_arrays(correlation)), libxc, max(families)


def eval_functionals_spin(native, libxc, rho, sigma=None, tau=None, ncores=1):
    """
    Energy per volume and derivatives ``(e, vrho[2, N], vsigma[3, N], vtau[2, N])`` of the functionals of
    :func:`spin_functionals` for the spin densities ``rho[2, N]``, ``sigma[3, N]`` (aa, ab, bb) and ``tau[2, N]``.
    """
    n = rho.shape[1]
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    sigma = np.zeros((3, n)) if sigma is None else np.ascontiguousarray(sigma, dtype=np.float64)
    tau = np.zeros((2, n)) if tau is None else np.ascontiguousarray(tau, dtype=np.float64)
    e = np.zeros(n)
    vrho = np.zeros((2, n))
    vsigma = np.zeros((3, n))
    vtau = np.zeros((2, n))
    if native[0].shape[0] + native[2].shape[0] > 0:
        eval_functional_points_spin(*native, rho, sigma, tau, e, vrho, vsigma, vtau)
    if not libxc:
        return e, vrho, vsigma, vtau

    nchunks = int(max(1, min(n // 16384, 8 * max(1, ncores))))
    bounds = np.linspace(0, n, nchunks + 1).astype(np.int64)

    def work(c):
        i0, i1 = int(bounds[c]), int(bounds[c + 1])
        if i1 <= i0:
            return
        for coef, fn, family in libxc:
            inp = {'rho': np.ascontiguousarray(rho[:, i0:i1].T)}
            if family >= 2:
                inp['sigma'] = np.ascontiguousarray(sigma[:, i0:i1].T)
            if family == 4:
                inp['tau'] = np.ascontiguousarray(tau[:, i0:i1].T)
            ret = fn.compute(inp)
            e[i0:i1] += coef * np.nan_to_num(ret['zk'].reshape(-1)) * (rho[0, i0:i1] + rho[1, i0:i1])
            vrho[:, i0:i1] += coef * np.nan_to_num(ret['vrho'].reshape(-1, 2).T)
            if family >= 2:
                vsigma[:, i0:i1] += coef * np.nan_to_num(ret['vsigma'].reshape(-1, 3).T)
            if family == 4:
                vtau[:, i0:i1] += coef * np.nan_to_num(ret['vtau'].reshape(-1, 2).T)

    if nchunks == 1 or ncores <= 1:
        for c in range(nchunks):
            work(c)
    else:
        with ThreadPoolExecutor(max_workers=int(ncores)) as executor:
            list(executor.map(work, range(nchunks)))
    return e, vrho, vsigma, vtau


def _run_kernel_spin(plan, mode, nd, family, dmats, factors, has_factor, occupied, native, cache, bins, nthreads, V_store,
                     exc_M, nel_M, rho_g=_EMPTY2, grad_g=_EMPTY3, tau_g=_EMPTY2, vrho_g=_EMPTY2, vsigma_g=_EMPTY2,
                     vtau_g=_EMPTY2, weights=None):
    """
    Launch :func:`_xc3_kernel_spin` for ``plan``. BLAS must be limited to one thread by the caller. ``weights`` replaces
    the grid weights where the derivatives already contain them.
    """
    sd = plan.shell
    use_cache, cache_data, cache_ptr = (0, _EMPTY, _EMPTY_I) if cache is None else (1, cache.data, cache.ptr)
    ws, iws = plan.workspace(nthreads, xc_workspace_size_spin(plan.max_k, plan.max_nb, plan.max_nbM),
                             plan.nsh + plan.max_nb)
    _xc3_kernel_spin(mode, nd, family, plan.coords, plan.weights if weights is None else weights, dmats[0], dmats[1], factors[0], factors[1], has_factor,
                     occupied, sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sd['sh_bf0'], sd['sh_nbf'],
                     sd['sh_L'], sd['bf_lmn'], sd['bf_coef'], plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                     plan.macro_leaf_lo, plan.macro_leaf_hi, plan.macro_sh_ptr, plan.macro_sh, plan.macro_bf_ptr,
                     plan.macro_bf, plan.store_ptr, bins[0], bins[1], nthreads, *native, cache_data, cache_ptr, use_cache,
                     rho_g, grad_g, tau_g, vrho_g, vsigma_g, vtau_g, V_store, exc_M, nel_M, plan.max_k, plan.max_nb,
                     plan.max_nbM, ws, iws)


def eval_xc_3_spin(basis, dmat_alpha, dmat_beta, weights, coords, funcid=(1, 7), use_libxc=False, ncores=2,
                   list_ao_values=None, debug=False, print_nelec=True, plan=None, leaf_size=256, leaves_per_macro=16,
                   xc_bf_screen=True, density_factors=(None, None)):
    """
    Exchange-correlation energy and the potential matrices of both spins (see the module documentation).

    Parameters
    ----------
    basis : Basis
    dmat_alpha, dmat_beta : (nbf, nbf) ndarray
        Density matrices of the two spins in the Cartesian AO basis.
    weights, coords : ndarray
        Grid weights and coordinates ``(N, 3)``.
    funcid : int or list of int
        LibXC functional IDs, as for :func:`pyfock.Integrals.eval_xc_3`.
    use_libxc : bool
        Evaluate every functional with pylibxc. Otherwise only those without a native spin-polarized version are.
    list_ao_values : AOCache or None
        Basis functions kept between SCF iterations (``plan.build_ao_cache``).
    plan : XCPlan, optional
        A plan built for exactly these ``coords`` and ``weights``.
    density_factors : pair of (nbf, nocc) ndarray or None
        ``dmat_s = factor_s @ factor_s.T``; the density then comes from the orbitals where that is cheaper.

    Returns
    -------
    efunc : float
        Exchange-correlation energy.
    v_alpha, v_beta : (nbf, nbf) ndarray
        Exchange-correlation potential matrices.
    """
    t_start = timer()
    ncores = max(1, int(ncores))
    nthreads = min(ncores, int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(nthreads)
    native, libxc, family = spin_functionals(funcid, use_libxc)
    nd = 1 if family == 1 else 4

    cache = list_ao_values if isinstance(list_ao_values, AOCache) else None
    if plan is None:
        plan = cache.plan if cache is not None else _get_plan(basis, coords, weights, nthreads, leaf_size, leaves_per_macro,
                                                              xc_bf_screen)
    if cache is None and isinstance(plan.cache, AOCache):
        cache = plan.cache
    if cache is not None and (cache.plan is not plan or cache.nd != nd):
        cache = None
    nbf = plan.nbf
    if nbf != basis.bfs_nao:
        raise ValueError('The plan was built for a different basis.')
    if plan.ngrids != np.asarray(coords).shape[0]:
        raise ValueError('The plan was built for a different grid.')
    dmats = [np.ascontiguousarray(d, dtype=np.float64) for d in (dmat_alpha, dmat_beta)]
    if any(d.shape != (nbf, nbf) for d in dmats):
        raise ValueError('The density matrices have the wrong shape.')
    has_factor = np.array([f is not None for f in density_factors], dtype=np.int64)
    factors = [np.zeros((nbf, 0)) if f is None else np.ascontiguousarray(f, dtype=np.float64) for f in density_factors]
    if any(f.ndim != 2 or f.shape[0] != nbf for f in factors):
        raise ValueError('density_factors has the wrong shape.')
    occupied = np.array([f.shape[1] > 0 if h else bool(np.any(d)) for f, h, d in zip(factors, has_factor, dmats)],
                        dtype=np.int64)

    bins = plan.bins(nthreads, cache is not None, family, int(np.ceil(np.mean([f.shape[1] for f in factors]))))
    V_store = np.empty((2, int(plan.store_ptr[-1])))
    exc_M = np.zeros(plan.nmacro)
    nel_M = np.zeros((2, plan.nmacro))
    args = (dmats, factors, has_factor, occupied, native, cache, bins, nthreads, V_store, exc_M, nel_M)
    with threadpool_limits(limits=1, user_api='blas'):
        if not libxc:
            _run_kernel_spin(plan, 0, nd, family, *args)
            efunc = float(np.sum(exc_M))
            nelec = nel_M.sum(axis=1)
        else:
            ng = plan.ngrids
            rho_g = np.empty((2, ng))
            grad_g = np.empty((2, 3, ng)) if family >= 2 else _EMPTY3
            tau_g = np.empty((2, ng)) if family == 4 else _EMPTY2
            _run_kernel_spin(plan, 1, nd, family, *args, rho_g=rho_g, grad_g=grad_g, tau_g=tau_g)
            sigma_g = None
            if family >= 2:
                sigma_g = np.stack([np.einsum('ki,ki->i', grad_g[s], grad_g[u]) for s, u in ((0, 0), (0, 1), (1, 1))])
            e_g, vrho_g, vsigma_g, vtau_g = eval_functionals_spin(native, libxc, rho_g, sigma_g,
                                                                  tau_g if family == 4 else None, ncores)
            efunc = float(np.dot(plan.weights, e_g))
            nelec = rho_g @ plan.weights
            _run_kernel_spin(plan, 2, nd, family, *args, rho_g=rho_g, grad_g=grad_g, tau_g=tau_g, vrho_g=vrho_g,
                             vsigma_g=vsigma_g, vtau_g=vtau_g)
        nbands = max(1, min(nbf, 8 * nthreads))
        v_alpha, v_beta = (_assemble_v(V_store[s], plan.store_ptr, plan.macro_bf_ptr, plan.macro_bf, nbf, nbands)
                           for s in range(2))

    numba.set_num_threads(nthreads)
    if print_nelec:
        print('Number of electrons: ', float(nelec[0] + nelec[1]))
    if debug:
        print('eval_xc_3_spin (s): ', round(timer() - t_start, 4), '| one-pass' if not libxc else '| two-pass',
              '| AO cache' if cache is not None else '| AO on the fly', flush=True)
    return efunc, v_alpha, v_beta
