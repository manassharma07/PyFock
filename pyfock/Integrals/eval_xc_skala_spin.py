"""
The Skala neural functional for a spin-polarized density on the CPU: energy, potential matrices and nuclear gradient.

The model takes the densities of the two spins and returns the energy and its derivatives with respect to rho_s, grad rho_s
and tau_s at every grid point, with the quadrature weights included. The densities before it and the contraction with the
basis functions after it are those of the spin-polarized meta-GGAs (:mod:`pyfock.Integrals.eval_xc_3_spin` and
:mod:`pyfock.Integrals.eval_xc_grad_3_spin`), on the same ``XCPlan``.
"""
import numba
import numpy as np
from threadpoolctl import threadpool_limits

from .eval_xc_3 import AOCache, _assemble_v
from .eval_xc_3_spin import _run_kernel_spin
from .eval_xc_grad_3_spin import contract_spins

__all__ = ['eval_xc_skala_spin', 'eval_xc_grad_skala_spin']

_NATIVE = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0))      # no functional


def _model_on_plan(plan, grids, skala, rho, grad, tau, max_points_per_chunk, nuclear_terms=False):
    """The energy and the derivatives of the model for densities on the points of the plan."""
    if getattr(grids, 'atomic_weights', None) is None:
        raise ValueError("Skala needs the native grids, e.g. Grids(mol, scheme='treutler', level=3).")
    return skala.exc_and_potential(rho, grad, tau, plan.coords, plan.weights, np.asarray(grids.atomic_weights)[plan.perm],
                                   np.asarray(grids.atom_idx, dtype=np.int64)[plan.perm],
                                   np.asarray(grids.mol.coordsBohrs, dtype=np.float64).reshape(-1, 3),
                                   max_points_per_chunk=max_points_per_chunk, nuclear_terms=nuclear_terms)


def eval_xc_skala_spin(basis, dmat_alpha, dmat_beta, grids, skala, plan, ncores=2, list_ao_values=None,
                       density_factors=(None, None), max_points_per_chunk=250000):
    """
    Exchange-correlation energy and the potential matrices of both spins, ``(efunc, v_alpha, v_beta)``.

    ``plan`` is the ``XCPlan`` of the points of ``grids`` and ``skala`` the loaded functional; the other arguments are those
    of :func:`pyfock.Integrals.eval_xc_3_spin` and :func:`pyfock.Integrals.eval_xc_skala`.
    """
    nthreads = min(max(1, int(ncores)), int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(nthreads)
    nbf, ng = plan.nbf, plan.ngrids
    if nbf != basis.bfs_nao:
        raise ValueError('The plan was built for a different basis.')
    dmats = [np.ascontiguousarray(d, dtype=np.float64) for d in (dmat_alpha, dmat_beta)]
    has_factor = np.array([f is not None for f in density_factors], dtype=np.int64)
    factors = [np.zeros((nbf, 0)) if f is None else np.ascontiguousarray(f, dtype=np.float64) for f in density_factors]
    occupied = np.array([bool(np.any(d)) for d in dmats], dtype=np.int64)
    cache = list_ao_values if isinstance(list_ao_values, AOCache) and list_ao_values.nd == 4 else None
    bins = plan.bins(nthreads, cache is not None, 4, int(np.ceil(np.mean([f.shape[1] for f in factors]))))
    V_store = np.empty((2, int(plan.store_ptr[-1])))
    args = (dmats, factors, has_factor, occupied, _NATIVE, cache, bins, nthreads, V_store, np.zeros(plan.nmacro),
            np.zeros((2, plan.nmacro)))
    rho, grad, tau = np.empty((2, ng)), np.empty((2, 3, ng)), np.empty((2, ng))
    with threadpool_limits(limits=1, user_api='blas'):
        _run_kernel_spin(plan, 1, 4, 4, *args, rho_g=rho, grad_g=grad, tau_g=tau)
    print('Number of electrons: ', float(np.sum(rho @ plan.weights)))
    efunc, vrho, vgrad, vtau = _model_on_plan(plan, grids, skala, rho, grad, tau, max_points_per_chunk)
    numba.set_num_threads(nthreads)
    # The kernel multiplies its "density gradients" with 2 v_ss: it gets dE/d(grad rho_s) with v_ss = 1/2 and v_ab = 0.
    vsigma = np.zeros((3, ng))
    vsigma[0] = vsigma[2] = 0.5
    with threadpool_limits(limits=1, user_api='blas'):
        _run_kernel_spin(plan, 2, 4, 4, *args, rho_g=rho, grad_g=vgrad, tau_g=tau, vrho_g=vrho, vsigma_g=vsigma, vtau_g=vtau,
                         weights=np.ones(ng))
        nbands = max(1, min(nbf, 8 * nthreads))
        v_alpha, v_beta = (_assemble_v(V_store[s], plan.store_ptr, plan.macro_bf_ptr, plan.macro_bf, nbf, nbands)
                           for s in range(2))
    return efunc, v_alpha, v_beta


def eval_xc_grad_skala_spin(basis, dmats, grids, skala, plan, ncores=2, max_points_per_chunk=250000, grid_response=True):
    """
    Contributions of Skala to the nuclear gradient for the density matrices ``dmats`` (alpha, beta): ``(dexc_dbf, atom_grad)``
    as returned by :func:`pyfock.Integrals.eval_xc_grad_skala`, summed over the spins.
    """
    nthreads = min(max(1, int(ncores)), int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(nthreads)
    nbf, ng = plan.nbf, plan.ngrids
    dmats = [np.ascontiguousarray(d, dtype=np.float64) for d in dmats]
    occupied = np.array([bool(np.any(d)) for d in dmats], dtype=np.int64)
    bins = plan.bins(nthreads, False)
    rho, grad, tau = np.empty((2, ng)), np.empty((2, 3, ng)), np.empty((2, ng))
    with threadpool_limits(limits=1, user_api='blas'):
        _run_kernel_spin(plan, 1, 4, 4, dmats, [np.zeros((nbf, 0))] * 2, np.zeros(2, dtype=np.int64), occupied, _NATIVE, None,
                         bins, nthreads, np.empty((2, int(plan.store_ptr[-1]))), np.zeros(plan.nmacro),
                         np.zeros((2, plan.nmacro)), rho_g=rho, grad_g=grad, tau_g=tau)
    _, vrho, vgrad, vtau, explicit, dweights = _model_on_plan(plan, grids, skala, rho, grad, tau, max_points_per_chunk,
                                                              nuclear_terms=True)
    numba.set_num_threads(nthreads)
    with threadpool_limits(limits=1, user_api='blas'):
        dexc_dbf, moving = contract_spins(plan, 4, dmats, occupied, np.ones(ng), vrho,
                                          [np.ascontiguousarray(vgrad[s]) for s in range(2)], vtau, grad, bins, nthreads,
                                          grids if grid_response else None)
    if not grid_response:
        return dexc_dbf, np.zeros_like(explicit)
    from pyfock.Grids import becke_weight_gradient, size_adjustment_table
    atom_idx = np.ascontiguousarray(grids.atom_idx, dtype=np.int64)
    atom_coords = np.asarray(grids.mol.coordsBohrs, dtype=np.float64).reshape(-1, 3)
    table = size_adjustment_table(grids.charges, getattr(grids, 'size_adjustment', 'treutler'))
    dweights_grid = np.empty(ng)
    dweights_grid[plan.perm] = dweights     # the order of the grid object
    response = becke_weight_gradient(grids.coords, atom_idx, atom_coords, table, dweights_grid * grids.atomic_weights)
    return dexc_dbf, explicit + moving + response
