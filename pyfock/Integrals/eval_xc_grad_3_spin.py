"""
Exchange-correlation contribution to the nuclear gradient of a spin-polarized density on the CPU: the counterpart of
:mod:`pyfock.Integrals.eval_xc_grad_3`, on the same ``XCPlan``.

The densities of both spins and the functional on them are evaluated on the whole grid first. The derivatives of the
basis functions are then contracted with one spin at a time by the closed-shell kernel, because the gradient is

    dE_xc/dR = sum_s sum_ij D_s,ij int [v_s d(phi_i phi_j) + c_s . d grad(phi_i phi_j) + v_tau_s / 2 d(grad phi_i . grad phi_j)]

with c_a = 2 v_aa grad rho_a + v_ab grad rho_b, which is a closed-shell gradient with the density matrix D_s and the
potentials v_s, c_s and v_tau_s.
"""
from timeit import default_timer as timer

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from .eval_xc_3 import _get_plan
from .eval_xc_3_spin import _EMPTY2, _EMPTY3, _run_kernel_spin, eval_functionals_spin, spin_functionals
from .eval_xc_grad_3 import (_EMPTY, _EMPTY_I, _HESS_INDEX, _macro_atoms, _reduce_atoms, _reduce_dexc, _xc3_grad_kernel,
                             grad_workspace_size)

__all__ = ['eval_xc_grad_3_spin']


def contract_spins(plan, family, dmats, occupied, weights, vrho, gradients, vtau, rho_grad, bins, nthreads, grids=None):
    """
    The derivatives of the basis functions contracted with the density matrices and the potentials of both spins:
    ``vrho[s]``, ``gradients[s]`` (c_s of the module documentation) and ``vtau[s]``, on the points of the plan.

    Returns ``dexc_dbf`` and, with ``grids``, the contribution of the points that move with their atom ``(natoms, 3)``,
    which needs the density gradients ``rho_grad[s]``. BLAS must be limited to one thread by the caller.
    """
    nbf, ng = plan.nbf, plan.ngrids
    moving = grids is not None
    macro_atom_ptr = np.zeros(plan.nmacro + 1, dtype=np.int64)
    point_atom_local = np.zeros(0, dtype=np.int64)
    atom_grad = None
    if moving:
        natoms = np.asarray(grids.mol.coordsBohrs).reshape(-1, 3).shape[0]
        macro_atom_ptr, macro_atoms, point_atom_local = _macro_atoms(plan, grids.atom_idx)
        point_atoms = np.asarray(grids.atom_idx, dtype=np.int64).reshape(-1)[plan.perm]
        atom_grad = np.zeros((natoms, 3))
    dexc_dbf = np.zeros((3, nbf))
    eps_unused = np.zeros(ng) if moving else _EMPTY
    dexc_store = np.zeros(3 * int(plan.macro_bf_ptr[-1]))
    atom_store = np.zeros(3 * int(macro_atom_ptr[-1]))
    # the kernel multiplies its "density gradient" with 2 v_sigma: it gets c_s with v_sigma = 1/2
    half = np.full(ng, 0.5) if family >= 2 else _EMPTY
    sd = plan.shell
    for s in range(2):
        if not occupied[s]:
            continue
        ws, iws = plan.workspace(nthreads, grad_workspace_size(plan.max_k, plan.max_nb, plan.max_nbM),
                                 plan.nsh + plan.max_nb)
        _xc3_grad_kernel(2, family, 1 if moving else 0, plan.coords, weights, dmats[s],
                         sd['sh_coords'], sd['sh_rcut2'], sd['sh_nprim'], sd['sh_expnts'], sd['sh_bf0'],
                         sd['sh_nbf'], sd['sh_L'], sd['bf_lmn'], sd['bf_coef'],
                         plan.leaf_lo, plan.leaf_hi, plan.leaf_sh_ptr, plan.leaf_sh,
                         plan.macro_leaf_lo, plan.macro_leaf_hi, plan.macro_sh_ptr, plan.macro_sh,
                         plan.macro_bf_ptr, plan.macro_bf, bins[0], bins[1], nthreads, _EMPTY_I, _EMPTY, _HESS_INDEX,
                         gradients[s], np.ascontiguousarray(vrho[s]), half,
                         np.ascontiguousarray(vtau[s]) if family == 4 else _EMPTY,
                         point_atom_local, macro_atom_ptr, dexc_store, atom_store, eps_unused, plan.max_k, plan.max_nb,
                         plan.max_nbM, ws, iws)
        dexc_dbf += _reduce_dexc(dexc_store, plan.macro_bf_ptr, plan.macro_bf, nbf)
        if moving:
            atom_grad += _reduce_atoms(atom_store, macro_atom_ptr, macro_atoms, natoms)
            if family >= 2:
                # its term v_s grad rho_s of the moving points used c_s in place of grad rho_s
                for d in range(3):
                    atom_grad[:, d] += np.bincount(point_atoms, weights * vrho[s] * (rho_grad[s][d] - gradients[s][d]), natoms)
    return dexc_dbf, atom_grad


def eval_xc_grad_3_spin(basis, dmats, weights, coords, funcid=(1, 7), use_libxc=False, ncores=2, debug=False, grids=None,
                        grid_response=False, plan=None, leaf_size=256, leaves_per_macro=16, xc_bf_screen=True):
    """
    Exchange-correlation contribution to the nuclear gradient for the density matrices ``dmats`` (alpha, beta).

    The other arguments and the return values are those of :func:`pyfock.Integrals.eval_xc_grad_3`: ``dexc_dbf`` of shape
    ``(3, nbf)``, summed over the spins, with ``dExc/dR_{A,d} = -2 sum_{mu in A} dexc_dbf[d, mu]`` on a fixed grid, and
    with ``grid_response=True`` (which needs ``grids``) the tuple ``(dexc_dbf, atom_grad)``.
    """
    if grid_response and grids is None:
        raise ValueError('grid_response=True needs the grids object (pass grids=...).')
    t_start = timer()
    nthreads = min(max(1, int(ncores)), int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(nthreads)
    native, libxc, family = spin_functionals(funcid, use_libxc)
    if plan is None:
        plan = _get_plan(basis, coords, weights, nthreads, leaf_size, leaves_per_macro, xc_bf_screen)
    if plan.nbf != basis.bfs_nao or plan.ngrids != np.asarray(coords).shape[0]:
        raise ValueError('The plan was built for a different basis or grid.')
    nbf, ng = plan.nbf, plan.ngrids
    dmats = [np.ascontiguousarray(d, dtype=np.float64) for d in dmats]
    occupied = np.array([bool(np.any(d)) for d in dmats], dtype=np.int64)
    bins = plan.bins(nthreads, False)

    with threadpool_limits(limits=1, user_api='blas'):
        # the densities and the functional on the whole grid
        rho = np.empty((2, ng))
        grad = np.empty((2, 3, ng)) if family >= 2 else _EMPTY3
        tau = np.empty((2, ng)) if family == 4 else _EMPTY2
        V_store = np.empty((2, int(plan.store_ptr[-1])))
        no_factors = [np.zeros((nbf, 0))] * 2
        _run_kernel_spin(plan, 1, 1 if family == 1 else 4, family, dmats, no_factors, np.zeros(2, dtype=np.int64), occupied,
                         native, None, bins, nthreads, V_store, np.zeros(plan.nmacro), np.zeros((2, plan.nmacro)),
                         rho_g=rho, grad_g=grad, tau_g=tau)
        del V_store
        sigma = None
        if family >= 2:
            sigma = np.stack([np.einsum('ki,ki->i', grad[s], grad[u]) for s, u in ((0, 0), (0, 1), (1, 1))])
        eps, vrho, vsigma, vtau = eval_functionals_spin(native, libxc, rho, sigma, tau if family == 4 else None, ncores)
        del rho, tau, sigma
        t_functional = timer()
        gradients = [_EMPTY2, _EMPTY2]
        if family >= 2:
            gradients = [np.ascontiguousarray(2.0 * vsigma[2 * s] * grad[s] + vsigma[1] * grad[1 - s]) for s in range(2)]
        dexc_dbf, atom_grad = contract_spins(plan, family, dmats, occupied, plan.weights, vrho, gradients, vtau, grad, bins,
                                             nthreads, grids if grid_response else None)

    numba.set_num_threads(nthreads)
    if grid_response:
        from .xc_grid_response import weight_response_term
        eps_grid = np.empty(ng)
        eps_grid[plan.perm] = eps       # the order of the grid object
        atom_grad += weight_response_term(grids, eps_grid)
    if debug:
        print('eval_xc_grad_3_spin (s): density and functional', round(t_functional - t_start, 4), 'total',
              round(timer() - t_start, 4), flush=True)
    return (dexc_dbf, atom_grad) if grid_response else dexc_dbf
