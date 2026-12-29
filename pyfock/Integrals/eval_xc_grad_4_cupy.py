"""
Exchange-correlation contribution to the nuclear gradient on the GPU: algorithm 4.

The same plan, leaves and batches as :func:`pyfock.Integrals.eval_xc_4_cupy`, and the same formulae as the
CPU algorithm 3 (:func:`pyfock.Integrals.eval_xc_grad_3`), with whose return values and conventions this
function agrees: ``dexc_dbf`` of shape ``(3, nbf)`` with ``dExc/dR_{A,d} = -2 sum_{mu in A} dexc_dbf[d, mu]``
on a fixed grid and, with ``grid_response=True``, ``(dexc_dbf, atom_grad)``.

1. The density (and for a GGA or the grid response its gradient, for a meta-GGA tau) on the whole grid
   (pass 1 of the energy).
2. The functional on the whole grid, and from it the cotangents ``cr = w vrho``, ``cg = 2 w vsigma grad rho``,
   ``ct = w vtau`` (and the energy density ``rho e`` for the weight response).
3. Per batch of leaves: the basis functions with their first and (GGA, meta-GGA, grid response) second
   derivatives, together with ``W = cr chi + cg . grad chi``; ``F = chi D``, ``WD = W D`` and
   ``H_c = d_c chi D`` as strided-batched GEMMs; then one thread per function of a leaf sums its Pulay
   term over the leaf's points, and one warp per point forms the translation part of the grid response.
4. The per-atom sum of the translation term on the device; the Becke weight derivatives (the rest of the
   grid response) on the host, as for the other algorithms.

Everything is evaluated in double precision.
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from .eval_xc_2 import _xc_functionals
from . import eval_xc_4_cuda_kernels as K
from .eval_xc_4_cupy import (gpu_plan_data, resolve_plan, density_pass, functional_pass, gemm_runs, _nb, _Timer,
                             _finite_or_zero)

__all__ = ['eval_xc_grad_4_cupy', 'contract_batches']


def _work_bytes_grad(nd, fam, need_h):
    def per_leaf(kpad, npad):
        kn = kpad * npad
        return 8 * ((nd + 1 + (2 if fam >= 2 else 0) + (3 if need_h else 0)) * kn + npad * npad)
    return per_leaf


def contract_batches(gp, D, cot, ct, fam, grid_response, nb_stream, mark, dexc):
    """
    Step 3 of the module documentation for one density matrix ``D`` (device, float64) and the cotangents ``cot[4, N]``
    (``cr`` and ``cg``) and ``ct`` at the points of the plan of ``gp``: adds the Pulay terms to ``dexc[3, nbf]`` and
    returns the translation part of the grid response ``trans[3, N]`` of a GGA or meta-GGA (None otherwise). A
    spin-polarized gradient calls it once per spin with the density matrix and the cotangents of that spin
    (:mod:`pyfock.Integrals.eval_xc_grad_4_spin_cupy`).
    """
    dtype = np.dtype(np.float64)
    gr = bool(grid_response)
    ng = gp.plan.ngrids
    nb = gp.nb
    nd = 10 if fam >= 2 else 4                     # an LDA's grid response needs only grad rho
    need_h = fam == 4 or (gr and fam >= 2)
    nbD = _nb(D)
    nb_cot = _nb(cot)
    nb_cg = _nb(cot[1:4])
    nb_cr = _nb(cot[0])
    nb_ct = _nb(ct)
    nb_dexc = _nb(dexc)
    trans = cp.zeros((3, ng)) if (gr and fam >= 2) else None
    nb_trans = _nb(trans) if trans is not None else None
    ao_args = gp.ao_args(dtype)
    ao_kernel = K.ao_kernel[(dtype, nd, 1 if fam >= 2 else 0)]
    gather = K.gather_dmat_kernel[dtype]
    dummy = cp.zeros(1)
    batches = gp.batches(_work_bytes_grad(nd, fam, need_h), ('grad', nd, fam, need_h))
    gp.reserve(('grad', nd, fam, need_h))
    for ch in batches:
        t0 = timer()
        ao = cp.empty(nd * ch.total_kn)
        W = cp.empty(ch.total_kn) if fam >= 2 else dummy
        ao_kernel[ch.ntiles['ao'], K.AO_TILE, nb_stream](*gp.coord_args(), *ch.tiles('ao'), *ch.leaf_args(),
                                                         *ao_args, nd, _nb(ao), 1 if fam >= 2 else 0, nb_cot, _nb(W))
        Ds = cp.empty(ch.total_nn)
        gather[ch.ntiles['sq'], K.SQ_TILE, nb_stream](nbD, *ch.tiles('sq'), *ch.leaf_args(False),
                                                      nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], _nb(Ds))
        t0 = mark('ao_gather', t0)
        square = lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, nd * kp * n_, kp * n_)   # noqa: E731
        F = cp.empty(ch.total_kn)
        gemm_runs(ch, 'N', 'N', square, Ds, 0, 1, 'nn', ao, 0, nd, 'kn', F, 1, 'kn', dtype)
        WD = dummy
        if fam >= 2:
            WD = cp.empty(ch.total_kn)
            gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, kp * n_, kp * n_),
                      Ds, 0, 1, 'nn', W, 0, 1, 'kn', WD, 1, 'kn', dtype)
        H = dummy
        if need_h:
            H = cp.empty(3 * ch.total_kn)
            gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, 3 * kp, n_, n_, n_, n_, n_ * n_, nd * kp * n_, 3 * kp * n_),
                      Ds, 0, 1, 'nn', ao, 1, nd, 'kn', H, 3, 'kn', dtype)
        t0 = mark('gemm', t0)
        nb_ao, nb_F, nb_H = _nb(ao), _nb(F), _nb(H)
        K.grad_leaf_kernel[ch.ntiles['fn'], K.FN_TILE, nb_stream](
            nb_ao, nb_F, _nb(WD), nb_H, *ch.tiles('fn'), *ch.leaf_args(), nb['leaf_lo'], nb['leaf_k'],
            nb['leaf_nbf'], nb['leaf_bf_ptr'], nb['leaf_bf'], nd, fam, nb_cr, nb_cg, nb_ct, nb_dexc)
        if trans is not None:
            K.translation_kernel[ch.ntiles['pt'], 32 * K.PT_TILE, nb_stream](
                nb_ao, nb_F, nb_H, *ch.tiles('pt'), *ch.leaf_args(), nb['leaf_lo'], nb['leaf_k'], nb['leaf_nbf'],
                nd, fam, nb_cg, nb_ct, nb_trans)
        t0 = mark('pulay_translation', t0)
        del ao, W, Ds, F, WD, H
    return trans


def eval_xc_grad_4_cupy(basis, dmat, weights, coords, funcid=(1, 7), use_libxc=False, ncores=1, blocksize=None,
                        list_nonzero_indices=None, count_nonzero_indices=None, grids=None, grid_response=False,
                        plan=None, cp_stream=None, debug=False, leaf_size=256, xc_bf_screen=True,
                        max_batch_bytes=None, grid_functional=None, **ignored):
    """
    GPU counterpart of :func:`pyfock.Integrals.eval_xc_grad_3` (see the module documentation).

    ``plan`` may be the plan of the SCF (``dft.xc_plan``, built for the same grid); otherwise one is built from
    the host copy of the grid on ``ncores`` threads. ``blocksize``, ``list_nonzero_indices`` and
    ``count_nonzero_indices`` are accepted for compatibility and not used. ``grid_functional`` (see
    :func:`~pyfock.Integrals.eval_xc_4_cupy`) takes the place of ``funcid``.

    Returns
    -------
    dexc_dbf : (3, nbf) ndarray
        or ``(dexc_dbf, atom_grad)`` with ``grid_response=True`` (which needs ``grids``).
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_grad_4_cupy.')
    if grid_response and grids is None:
        raise ValueError('grid_response=True needs the grids object (pass grids=...).')
    t_start = timer()
    funcs, fam = _xc_functionals(funcid, use_libxc) if grid_functional is None else (None, 2)
    plan = resolve_plan(basis, coords, weights, plan, ncores, leaf_size, xc_bf_screen)
    nbf = plan.nbf
    ng = plan.ngrids
    gr = bool(grid_response)
    fam_density = max(fam, 2) if gr else fam      # the translation term needs grad rho even for an LDA
    dtype = np.dtype(np.float64)
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D = cp.ascontiguousarray(cp.asarray(dmat, dtype=cp.float64))
        if D.shape != (nbf, nbf):
            raise ValueError('dmat has the wrong shape.')
        t0 = mark('setup', t_start)

        # ---- density and functional on the whole grid
        rho, grad, tau = density_pass(gp, D, dtype, fam_density, nb_stream, mark)
        t0 = timer()
        if grid_functional is None:
            e, vrho, vsigma, vtau = functional_pass(funcs, fam, rho, grad, tau, need_energy=gr)
        else:
            e, vrho, vsigma = grid_functional(rho, grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2])
            vtau = None
        w = gp.weights
        cot = cp.zeros((4, ng))                     # cr, cg_x, cg_y, cg_z
        cot[0] = _finite_or_zero(w * vrho)
        if fam >= 2:
            fs = _finite_or_zero(2.0 * w * vsigma)
            cot[1] = fs * grad[0]
            cot[2] = fs * grad[1]
            cot[3] = fs * grad[2]
        ct = _finite_or_zero(w * vtau) if fam == 4 else cp.zeros(1)
        eps = (rho * _finite_or_zero(e)) if gr else None
        del vrho, vsigma, vtau, e, tau
        t0 = mark('functional', t0)

        # ---- per batch: basis functions and their derivatives, GEMMs, Pulay and translation terms
        dexc = cp.zeros((3, nbf))
        trans = contract_batches(gp, D, cot, ct, fam, gr, nb_stream, mark, dexc)
        dexc_dbf = cp.asnumpy(dexc)

        atom_trans = None
        eps_host = None
        if gr:
            t0 = timer()
            natm = np.asarray(grids.mol.coordsBohrs).reshape(-1, 3).shape[0]
            atom_idx_plan = cp.asarray(np.ascontiguousarray(np.asarray(grids.atom_idx, dtype=np.int64)[plan.perm]))
            atom_trans = np.zeros((natm, 3))
            for b in range(3):
                term = cot[0] * grad[b]
                if trans is not None:
                    term = term + trans[b]
                atom_trans[:, b] = cp.asnumpy(cp.bincount(atom_idx_plan, weights=term, minlength=natm))[:natm]
            eps_host = np.empty(ng)
            eps_host[plan.perm] = cp.asnumpy(eps)
            mark('translation_sum', t0)
    if not gr:
        if debug:
            mark.timings['total'] = timer() - t_start
            print('eval_xc_grad_4_cupy timings (s):', {k: round(v, 4) for k, v in mark.timings.items()})
        return dexc_dbf
    from .xc_grid_response import weight_response_term
    t0 = timer()
    atom_grad = atom_trans + weight_response_term(grids, eps_host)
    mark.timings['weight_response'] = timer() - t0
    if debug:
        mark.timings['total'] = timer() - t_start
        print('eval_xc_grad_4_cupy timings (s):', {k: round(v, 4) for k, v in mark.timings.items()})
    return dexc_dbf, atom_grad
