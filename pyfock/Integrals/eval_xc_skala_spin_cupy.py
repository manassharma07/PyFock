"""
The Skala neural functional for a spin-polarized density on the GPU: energy, potential matrices and nuclear gradient,
the device counterpart of :mod:`pyfock.Integrals.eval_xc_skala_spin`.

The densities of the two spins before the model and the contraction with the basis functions after it are the passes of
the spin-polarized algorithm 4 (:mod:`pyfock.Integrals.eval_xc_4_spin_cupy` and
:mod:`pyfock.Integrals.eval_xc_grad_4_spin_cupy`) on the ``XCPlan`` of the grid. The model itself runs on the device it
was loaded on and takes the densities through the host, as for closed shells
(:mod:`pyfock.Integrals.eval_xc_skala_cupy`).
"""
import copy
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from .eval_xc_4_cupy import _Timer, gpu_plan_data
from .eval_xc_4_spin_cupy import _densities, density_pass_spin, potential_pass_spin
from .eval_xc_grad_4_spin_cupy import contract_spins_cupy
from .eval_xc_skala_spin import _model_on_plan

__all__ = ['eval_xc_skala_spin_cupy', 'eval_xc_grad_skala_spin_cupy']


def _host(array):
    return cp.asnumpy(array) if isinstance(array, cp.ndarray) else array


def _host_grids(grids):
    """``grids`` with the arrays the model reads on the host (a GPU SCF keeps the points on the device)."""
    host = copy.copy(grids)             # shallow: only the arrays below are replaced
    for name in ('coords', 'weights', 'atomic_weights', 'atom_idx'):
        setattr(host, name, _host(getattr(grids, name, None)))
    return host


def eval_xc_skala_spin_cupy(basis, dmat_alpha, dmat_beta, grids, skala, plan, max_points_per_chunk=250000,
                            cp_stream=None, debug=False, max_batch_bytes=None):
    """
    Exchange-correlation energy and the potential matrices of both spins, ``(efunc, v_alpha, v_beta)`` with CuPy
    matrices.

    ``plan`` is the ``XCPlan`` of the points of ``grids`` and ``skala`` the loaded functional, ideally on the same
    device (``XC.load_skala(name, use_gpu=True)``); the density matrices are in the Cartesian AO basis (host or device).
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_skala_spin_cupy.')
    if plan.nbf != basis.bfs_nao:
        raise ValueError('The plan was built for a different basis.')
    t_start = timer()
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug)
    host = _host_grids(grids)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D, _ = _densities((dmat_alpha, dmat_beta), plan.nbf, np.float64)
        rho, grad, tau = density_pass_spin(gp, D, 4, nb_stream, mark)
        print('Number of electrons: ', float(cp.sum(rho @ gp.weights)))
        rho, grad, tau = cp.asnumpy(rho), cp.asnumpy(grad), cp.asnumpy(tau)
    stream.synchronize()
    t_density = timer()
    efunc, vrho, vgrad, vtau = _model_on_plan(plan, host, skala, rho, grad, tau, max_points_per_chunk)
    t_model = timer()
    with stream:
        # The derivatives contain the quadrature weights
        v_alpha, v_beta = potential_pass_spin(gp, 4, cp.asarray(vrho), cp.asarray(vgrad), cp.asarray(vtau), nb_stream,
                                              mark)
    if debug:
        stream.synchronize()
        print('Skala timings (s): density %.3f, model %.3f, potential %.3f'
              % (t_density - t_start, t_model - t_density, timer() - t_model), flush=True)
    return efunc, v_alpha, v_beta


def eval_xc_grad_skala_spin_cupy(basis, dmats, grids, skala, plan, ncores=2, max_points_per_chunk=250000,
                                 grid_response=True, cp_stream=None, debug=False, max_batch_bytes=None):
    """
    Contributions of Skala to the nuclear gradient for the density matrices ``dmats`` (alpha, beta) on the GPU:
    ``(dexc_dbf, atom_grad)`` as returned by :func:`pyfock.Integrals.eval_xc_grad_skala_spin`, summed over the spins.
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_grad_skala_spin_cupy.')
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug)
    host = _host_grids(grids)
    ng = plan.ngrids
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D, occupied = _densities(dmats, plan.nbf, np.float64)
        rho_d, grad_d, tau_d = density_pass_spin(gp, D, 4, nb_stream, mark)
        rho, grad, tau = cp.asnumpy(rho_d), cp.asnumpy(grad_d), cp.asnumpy(tau_d)
        del rho_d, tau_d
    stream.synchronize()
    _, vrho, vgrad, vtau, explicit, dweights = _model_on_plan(plan, host, skala, rho, grad, tau, max_points_per_chunk,
                                                              nuclear_terms=True)
    with stream:
        atom_idx_plan = None
        natm = 0
        if grid_response:
            natm = np.asarray(host.mol.coordsBohrs).reshape(-1, 3).shape[0]
            atom_idx_plan = cp.asarray(np.ascontiguousarray(np.asarray(host.atom_idx, dtype=np.int64)[plan.perm]))
        # The derivatives contain the quadrature weights
        dexc_dbf, moving = contract_spins_cupy(gp, D, occupied, 4, cp.asarray(vrho), cp.asarray(vgrad), cp.asarray(vtau),
                                               grad_d, grid_response, nb_stream, mark, atom_idx_plan, natm)
    if not grid_response:
        return dexc_dbf, np.zeros_like(explicit)
    from pyfock.Grids import becke_weight_gradient, size_adjustment_table
    atom_idx = np.ascontiguousarray(host.atom_idx, dtype=np.int64)
    atom_coords = np.asarray(host.mol.coordsBohrs, dtype=np.float64).reshape(-1, 3)
    table = size_adjustment_table(host.charges, getattr(host, 'size_adjustment', 'treutler'))
    dweights_grid = np.empty(ng)
    dweights_grid[plan.perm] = dweights     # the order of the grid object
    response = becke_weight_gradient(host.coords, atom_idx, atom_coords, table, dweights_grid * host.atomic_weights)
    return dexc_dbf, explicit + moving + response
