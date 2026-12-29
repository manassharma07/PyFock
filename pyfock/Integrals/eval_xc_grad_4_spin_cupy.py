"""
Exchange-correlation contribution to the nuclear gradient of a spin-polarized density on the GPU: the spin-polarized
counterpart of :mod:`pyfock.Integrals.eval_xc_grad_4_cupy` and the device counterpart of
:mod:`pyfock.Integrals.eval_xc_grad_3_spin`, with whose return values this function agrees.

The densities of both spins and the functional on them are evaluated on the whole grid first
(:func:`pyfock.Integrals.eval_xc_4_spin_cupy.density_pass_spin`). The gradient is then the sum over the spins of a
closed-shell gradient with the density matrix D_s and the cotangents

    cr = w v_s ,   cg = w (2 v_ss grad rho_s + v_ab grad rho_s') ,   ct = w v_tau_s

(:func:`pyfock.Integrals.eval_xc_grad_4_cupy.contract_batches`), and so is the part of the grid response from the points
that move with their atom. Everything is evaluated in double precision.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from .eval_xc_3_spin import spin_functionals
from .eval_xc_4_cupy import _Timer, _finite_or_zero, gpu_plan_data, resolve_plan
from .eval_xc_4_spin_cupy import _densities, density_pass_spin, functional_spin
from .eval_xc_grad_4_cupy import contract_batches

__all__ = ['eval_xc_grad_4_spin_cupy', 'contract_spins_cupy']


def contract_spins_cupy(gp, D, occupied, fam, cr, cg, ct, rho_grad, grid_response, nb_stream, mark, atom_idx=None,
                        natoms=0):
    """
    The derivatives of the basis functions contracted with the density matrices ``D`` and the cotangents of both spins:
    ``cr[2, N]``, ``cg[2, 3, N]`` and ``ct[2, N]`` at the points of the plan of ``gp``, which contain the quadrature
    weights (see the module documentation).

    Returns ``dexc_dbf`` (NumPy, ``(3, nbf)``) and, with ``grid_response``, the contribution of the points that move with
    their atom ``(natoms, 3)``, which needs the density gradients ``rho_grad[2, 3, N]`` and the atoms ``atom_idx`` of the
    points (device, in the order of the plan).
    """
    nbf, ng = gp.plan.nbf, gp.plan.ngrids
    dexc = cp.zeros((3, nbf))
    atom_trans = np.zeros((natoms, 3)) if grid_response else None
    for s in range(2):
        if not occupied[s]:
            continue
        cot = cp.zeros((4, ng))
        cot[0] = cr[s]
        if fam >= 2:
            cot[1:4] = cg[s]
        trans = contract_batches(gp, D[s], cot, ct[s] if fam == 4 else cp.zeros(1), fam, grid_response, nb_stream, mark,
                                 dexc)
        if grid_response:
            t0 = timer()
            for b in range(3):
                term = cot[0] * rho_grad[s, b]
                if trans is not None:
                    term = term + trans[b]
                atom_trans[:, b] += cp.asnumpy(cp.bincount(atom_idx, weights=term, minlength=natoms))[:natoms]
            mark('translation_sum', t0)
        del cot, trans
    return cp.asnumpy(dexc), atom_trans


def eval_xc_grad_4_spin_cupy(basis, dmats, weights, coords, funcid=(1, 7), use_libxc=False, ncores=1, grids=None,
                             grid_response=False, plan=None, cp_stream=None, debug=False, leaf_size=256,
                             xc_bf_screen=True, max_batch_bytes=None, host_functional=False, **ignored):
    """
    Exchange-correlation contribution to the nuclear gradient for the density matrices ``dmats`` (alpha, beta) on the GPU.

    The other arguments and the return values are those of :func:`pyfock.Integrals.eval_xc_grad_4_cupy`: ``dexc_dbf`` of
    shape ``(3, nbf)``, summed over the spins, with ``dExc/dR_{A,d} = -2 sum_{mu in A} dexc_dbf[d, mu]`` on a fixed grid,
    and with ``grid_response=True`` (which needs ``grids``) the tuple ``(dexc_dbf, atom_grad)``. ``host_functional``
    evaluates the native functionals with the CPU kernels (for tests).
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_grad_4_spin_cupy.')
    if grid_response and grids is None:
        raise ValueError('grid_response=True needs the grids object (pass grids=...).')
    t_start = timer()
    native, libxc, fam = spin_functionals(funcid, use_libxc)
    on_host = bool(libxc) or bool(host_functional)
    plan = resolve_plan(basis, coords, weights, plan, ncores, leaf_size, xc_bf_screen)
    ng = plan.ngrids
    gr = bool(grid_response)
    fam_density = max(fam, 2) if gr else fam      # the moving points need grad rho even for an LDA
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D, occupied = _densities(dmats, plan.nbf, np.float64)
        t0 = mark('setup', t_start)

        # ---- the densities of both spins and the functional on the whole grid
        rho, grad, tau = density_pass_spin(gp, D, fam_density, nb_stream, mark)
        t0 = timer()
        e, vrho, vsigma, vtau = functional_spin(native, libxc, fam, rho, grad, tau, ncores, on_host)
        w = gp.weights
        cr = cp.empty((2, ng))
        cg = cp.empty((2, 3, ng)) if fam >= 2 else None
        ct = cp.empty((2, ng)) if fam == 4 else None
        for s in range(2):
            cr[s] = _finite_or_zero(w * vrho[s])
            if fam >= 2:
                cg[s] = _finite_or_zero(2.0 * w * vsigma[2 * s]) * grad[s] + _finite_or_zero(w * vsigma[1]) * grad[1 - s]
            if fam == 4:
                ct[s] = _finite_or_zero(w * vtau[s])
        eps = _finite_or_zero(e) if gr else None
        del e, vrho, vsigma, vtau, rho, tau
        mark('functional', t0)

        # ---- the basis function derivatives with one spin at a time
        atom_idx_plan = None
        natm = 0
        if gr:
            natm = np.asarray(grids.mol.coordsBohrs).reshape(-1, 3).shape[0]
            atom_idx_plan = cp.asarray(np.ascontiguousarray(np.asarray(grids.atom_idx, dtype=np.int64)[plan.perm]))
        dexc_dbf, atom_trans = contract_spins_cupy(gp, D, occupied, fam, cr, cg, ct, grad, gr, nb_stream, mark,
                                                   atom_idx_plan, natm)
        eps_host = None
        if gr:
            eps_host = np.empty(ng)
            eps_host[plan.perm] = cp.asnumpy(eps)       # the order of the grid object
    if not gr:
        if debug:
            mark.timings['total'] = timer() - t_start
            print('eval_xc_grad_4_spin_cupy timings (s):', {k: round(v, 4) for k, v in mark.timings.items()})
        return dexc_dbf
    from .xc_grid_response import weight_response_term
    t0 = timer()
    atom_grad = atom_trans + weight_response_term(grids, eps_host)
    mark.timings['weight_response'] = timer() - t0
    if debug:
        mark.timings['total'] = timer() - t_start
        print('eval_xc_grad_4_spin_cupy timings (s):', {k: round(v, 4) for k, v in mark.timings.items()})
    return dexc_dbf, atom_grad
