"""
Exchange-correlation energy and the two potential matrices of a spin-polarized density on the GPU: the spin-polarized
counterpart of algorithm 4 (:mod:`pyfock.Integrals.eval_xc_4_cupy`) and the device counterpart of
:mod:`pyfock.Integrals.eval_xc_3_spin`, with the plan, the chunks of leaves, the kernels and the AO cache of the
closed-shell algorithm.

Per chunk the basis functions are evaluated once for both spins. Pass 1 gathers the blocks of one density matrix
after the other, forms ``F = chi D_s`` (and ``H_c = d_c chi D_s`` for tau) and reduces the density, its gradient and tau
of that spin. The functional is evaluated on the points of the chunk for both spins together
(:func:`pyfock.XC.pointwise_spin_cupy.eval_native_spin_cupy`, or on the host where a functional has no native
spin-polarized version), and pass 2 contracts the basis functions with the derivatives of one spin after the other,

    V_s,ij = int [v_s phi_i phi_j + (2 v_ss grad rho_s + v_ab grad rho_s') . grad(phi_i phi_j) + v_tau_s / 2 grad phi_i . grad phi_j] ,

so the work arrays are those of one closed-shell evaluation, and a spin-polarized evaluation costs less than two of
them. ``precision=cupy.float32`` is the dynamic precision of the SCF, as for closed shells.

:func:`density_pass_spin` and :func:`potential_pass_spin` are the two passes on the whole grid, for a functional that is
not pointwise (Skala, :mod:`pyfock.Integrals.eval_xc_skala_spin_cupy`).
"""
from timeit import default_timer as timer

import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from . import eval_xc_4_cuda_kernels as K
from .eval_xc_3_spin import eval_functionals_spin, spin_functionals
from .eval_xc_4_cupy import (_Timer, _energy_key, _finite_or_zero, _nb, _work_bytes_energy, gemm_runs, gpu_plan_data,
                             resolve_plan)

__all__ = ['eval_xc_4_spin_cupy', 'density_pass_spin', 'potential_pass_spin', 'functional_spin']

if cp is not None:
    _factors_lda_spin = cp.ElementwiseKernel(
        'float64 w, float64 vrho', 'T f0',
        'double a = 0.5 * w * vrho; f0 = isfinite(a) ? (T)a : (T)0;', 'pyfock_xc4_spin_factors_lda')
    # f = w (2 v_ss grad rho_s + v_ab grad rho_other)
    _factors_gga_spin = cp.ElementwiseKernel(
        '''float64 w, float64 vrho, float64 vss, float64 vab, float64 gx, float64 gy, float64 gz,
           float64 ox, float64 oy, float64 oz''',
        'T f0, T fx, T fy, T fz',
        '''double a = 0.5 * w * vrho; double s = 2.0 * w * vss; double o = w * vab;
           if (!isfinite(a)) a = 0.0; if (!isfinite(s)) s = 0.0; if (!isfinite(o)) o = 0.0;
           f0 = (T)a; fx = (T)(s * gx + o * ox); fy = (T)(s * gy + o * oy); fz = (T)(s * gz + o * oz);''',
        'pyfock_xc4_spin_factors_gga')
    _factor_tau_spin = cp.ElementwiseKernel(
        'float64 w, float64 vtau', 'T gt', 'double a = 0.25 * w * vtau; gt = isfinite(a) ? (T)a : (T)0;',
        'pyfock_xc4_spin_factor_tau')
else:                                   # pragma: no cover - CPU-only install
    _factors_lda_spin = _factors_gga_spin = _factor_tau_spin = None


def _sigma_spin(grad):
    """sigma_aa, sigma_ab, sigma_bb ``[3, N]`` of the density gradients ``grad[2, 3, N]``."""
    sigma = cp.empty((3, grad.shape[2]))
    for i, (s, u) in enumerate(((0, 0), (0, 1), (1, 1))):
        sigma[i] = grad[s, 0] * grad[u, 0] + grad[s, 1] * grad[u, 1] + grad[s, 2] * grad[u, 2]
    return sigma


def functional_spin(native, libxc, fam, rho, grad, tau, ncores=1, on_host=None):
    """
    The functionals of :func:`pyfock.Integrals.spin_functionals` for the densities ``rho[2, N]``, their gradients
    ``grad[2, 3, N]`` and ``tau[2, N]`` on the device: ``(e, vrho[2, N], vsigma[3, N], vtau[2, N])`` with the energy per
    volume (None where the family has no such derivative). With a functional that only pylibxc has (``libxc``), or with
    ``on_host``, all of them are evaluated on the host.
    """
    sigma = _sigma_spin(grad) if fam >= 2 else None
    tau = tau if fam == 4 else None
    if on_host is None:
        on_host = bool(libxc)
    if not on_host:
        from pyfock.XC.pointwise_spin_cupy import eval_native_spin_cupy
        return eval_native_spin_cupy(native, rho, sigma, tau)
    e, vrho, vsigma, vtau = eval_functionals_spin(native, libxc, cp.asnumpy(rho),
                                                  None if sigma is None else cp.asnumpy(sigma),
                                                  None if tau is None else cp.asnumpy(tau), ncores)
    return (cp.asarray(e), cp.asarray(vrho), cp.asarray(vsigma) if fam >= 2 else None,
            cp.asarray(vtau) if fam == 4 else None)


def _chunk_ao(gp, ch, ich, dtype, nd1, cached, new_cache, nb_stream):
    """The basis functions of chunk ``ch``: from the AO cache, or evaluated (and added to a cache that is being built)."""
    if cached is not None:
        return cached[ich]
    ao = cp.empty(nd1 * ch.total_kn, dtype=dtype)
    gp.eval_ao(ch, dtype, nd1, ao, nb_stream)
    if new_cache is not None:
        new_cache.append(ao)
    return ao


def _chunk_density(gp, ch, ao, nbD, dtype, fam, nd1, lo, rho, grad, tau, nb_stream, mark):
    """Pass 1 of one spin on chunk ``ch``: the density (gradient, tau) of the density matrix ``nbD`` into ``rho[N]``,
    ``grad[3, N]`` and ``tau[N]`` at the offsets ``lo`` of the leaves."""
    nb = gp.nb
    t0 = timer()
    Ds = cp.empty(ch.total_nn, dtype=dtype)
    K.gather_dmat_kernel[dtype][ch.ntiles['sq'], K.SQ_TILE, nb_stream](
        nbD, *ch.tiles('sq'), *ch.leaf_args(False), nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], _nb(Ds))
    t0 = mark('pass1_ao_gather', t0)
    F = cp.empty(ch.total_kn, dtype=dtype)
    # column-major F^T (npad x kpad) = Ds (npad x npad) chi^T (npad x kpad)
    gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, kp * n_),
              Ds, 0, 1, 'nn', ao, 0, nd1, 'kn', F, 1, 'kn', dtype)
    H = cp.zeros(1, dtype=dtype)
    if fam == 4:
        H = cp.empty(3 * ch.total_kn, dtype=dtype)
        gemm_runs(ch, 'N', 'N', lambda kp, n_: (n_, 3 * kp, n_, n_, n_, n_, n_ * n_, nd1 * kp * n_, 3 * kp * n_),
                  Ds, 0, 1, 'nn', ao, 1, nd1, 'kn', H, 3, 'kn', dtype)
    t0 = mark('pass1_gemm', t0)
    K.density_kernel[(dtype, fam)][ch.ntiles['pt'], 32 * K.PT_TILE, nb_stream](
        _nb(F), _nb(ao), _nb(H), *ch.tiles('pt'), *ch.leaf_args(), lo, nb['leaf_k'], nb['leaf_nbf'], nd1, fam,
        _nb(rho), _nb(grad), _nb(tau))
    del Ds, F, H
    mark('pass1_density', t0)


def _chunk_potential(gp, ch, ao, fac, dtype, fam, nd1, lo, nb_V, nb_stream, mark):
    """Pass 2 of one spin on chunk ``ch``: ``Bm`` from the basis functions and the factors ``fac[5, n]`` of the points,
    ``M = chi^T Bm`` and its upper triangle into the potential matrix ``nb_V``."""
    nb = gp.nb
    nda = 4 if fam == 4 else 1
    t0 = timer()
    Bm = cp.empty(nda * ch.total_kn, dtype=dtype)
    K.bm_from_ao_kernel[(dtype, fam)][ch.ntiles['ao'], K.AO_TILE, nb_stream](
        _nb(ao), *ch.tiles('ao'), *ch.leaf_args(), lo, nb['leaf_k'], nb['leaf_nbf'], nd1, fam, nda, _nb(fac), _nb(Bm))
    t0 = mark('pass2_bm', t0)
    M = cp.empty(ch.total_nn, dtype=dtype)
    # column-major M^T (npad x npad) = Bm^T (npad x nda kpad) (chi^T)^T: the first nda components of chi
    gemm_runs(ch, 'N', 'T', lambda kp, n_: (n_, n_, nda * kp, n_, n_, n_, nda * kp * n_, nd1 * kp * n_, n_ * n_),
              Bm, 0, nda, 'kn', ao, 0, nd1, 'kn', M, 1, 'nn', dtype)
    t0 = mark('pass2_gemm', t0)
    K.scatter_upper_kernel[ch.ntiles['sq'], K.SQ_TILE, nb_stream](
        _nb(M), *ch.tiles('sq'), *ch.leaf_args(False), nb['leaf_bf_ptr'], nb['leaf_bf'], nb['leaf_nbf'], nb_V)
    del Bm, M
    mark('pass2_scatter', t0)


def _symmetric(Vu):
    """The symmetric matrix whose upper triangle (with the diagonal) is that of ``Vu``."""
    V = Vu + Vu.T
    diag = cp.arange(Vu.shape[0])
    V[diag, diag] -= Vu[diag, diag]
    return V


def _densities(dmats, nbf, dtype):
    D = [cp.ascontiguousarray(cp.asarray(d).astype(dtype, copy=False)) for d in dmats]
    if any(d.shape != (nbf, nbf) for d in D):
        raise ValueError('The density matrices have the wrong shape.')
    # a spin without electrons is not evaluated
    return D, [bool(cp.any(d)) for d in D]


def density_pass_spin(gp, dmats, fam, nb_stream, mark=None, dtype=np.float64):
    """
    Pass 1 on the whole grid: the densities ``rho[2, N]``, their gradients ``grad[2, 3, N]`` (``fam >= 2``) and
    ``tau[2, N]`` (``fam = 4``) of the density matrices ``dmats`` (alpha, beta) at the points of the plan of ``gp``
    (:func:`~pyfock.Integrals.eval_xc_4_cupy.gpu_plan_data`), in the order of the plan, as double-precision CuPy arrays.
    """
    dtype = np.dtype(dtype)
    mark = mark or _Timer(None, False)
    ng = gp.plan.ngrids
    D, occupied = _densities(dmats, gp.plan.nbf, dtype)
    nd1 = 1 if fam == 1 else 4
    rho = cp.zeros((2, ng))
    grad = cp.zeros((2, 3, ng if fam >= 2 else 1))
    tau = cp.zeros((2, ng if fam == 4 else 1))
    key = _energy_key(fam, dtype)
    chunks = gp.batches(_work_bytes_energy(fam, dtype.itemsize), key)
    gp.reserve(key)
    for ich, ch in enumerate(chunks):
        ao = _chunk_ao(gp, ch, ich, dtype, nd1, None, None, nb_stream)
        for s in range(2):
            if occupied[s]:
                _chunk_density(gp, ch, ao, _nb(D[s]), dtype, fam, nd1, gp.nb['leaf_lo'], rho[s], grad[s], tau[s],
                               nb_stream, mark)
        del ao
    return rho, grad, tau


def potential_pass_spin(gp, fam, vrho, vgrad, vtau, nb_stream, mark=None, dtype=np.float64):
    """
    Pass 2 on the whole grid: the potential matrices ``(V_alpha, V_beta)`` (CuPy, float64) from the derivatives of the
    energy with respect to the densities ``vrho[2, N]``, their gradients ``vgrad[2, 3, N]`` and tau ``vtau[2, N]`` at the
    points of the plan (in its order), which contain the quadrature weights:

        V_s,ij = int [vrho_s phi_i phi_j + vgrad_s . grad(phi_i phi_j) + vtau_s / 2 grad phi_i . grad phi_j] .
    """
    dtype = np.dtype(dtype)
    mark = mark or _Timer(None, False)
    nbf, ng = gp.plan.nbf, gp.plan.ngrids
    nd1 = 1 if fam == 1 else 4
    fac = cp.zeros((2, 5, ng), dtype=dtype)
    for s in range(2):
        fac[s, 0] = 0.5 * vrho[s]
        if fam >= 2:
            fac[s, 1:4] = vgrad[s]
        if fam == 4:
            fac[s, 4] = 0.25 * vtau[s]
    Vu = [cp.zeros((nbf, nbf)) for _ in range(2)]
    key = _energy_key(fam, dtype)
    chunks = gp.batches(_work_bytes_energy(fam, dtype.itemsize), key)
    gp.reserve(key)
    for ich, ch in enumerate(chunks):
        ao = _chunk_ao(gp, ch, ich, dtype, nd1, None, None, nb_stream)
        for s in range(2):
            _chunk_potential(gp, ch, ao, fac[s], dtype, fam, nd1, gp.nb['leaf_lo'], _nb(Vu[s]), nb_stream, mark)
        del ao
    return tuple(_symmetric(v) for v in Vu)


def eval_xc_4_spin_cupy(basis, dmat_alpha, dmat_beta, weights, coords, funcid=(1, 7), use_libxc=False, plan=None,
                        ncores=1, precision=None, debug=False, print_nelec=True, leaf_size=256, xc_bf_screen=True,
                        cp_stream=None, max_batch_bytes=None, return_numpy=False, timings=None, ao_cache=False,
                        host_functional=False, **ignored):
    """
    Exchange-correlation energy and the potential matrices of both spins on the GPU (see the module documentation).

    Parameters
    ----------
    basis : Basis
    dmat_alpha, dmat_beta : (nbf, nbf) array
        Density matrices of the two spins in the Cartesian AO basis (host or device).
    weights, coords : arrays
        The grid (host or device). The plan holds its own copy in its order.
    funcid : int or list of int
        Functional IDs, as for :func:`pyfock.Integrals.eval_xc_3_spin`.
    use_libxc : bool
        Evaluate every functional with pylibxc (on the host). Otherwise only those without a native spin-polarized
        version are; all functionals are then evaluated on the host.
    plan, precision, cp_stream, max_batch_bytes, return_numpy, timings, ao_cache
        As for :func:`pyfock.Integrals.eval_xc_4_cupy`. The AO cache is that of the closed-shell algorithm.
    host_functional : bool
        Evaluate the native functionals with the CPU kernels instead of the device ones (for tests).

    Returns
    -------
    efunc : float
        Exchange-correlation energy.
    v_alpha, v_beta : (nbf, nbf) cupy.ndarray (float64)
        Exchange-correlation potential matrices.
    """
    if cp is None:
        raise RuntimeError('CuPy is required for eval_xc_4_spin_cupy.')
    t_start = timer()
    dtype = np.dtype(np.float64 if precision is None else precision)
    if dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError('precision must be float64 or float32.')
    native, libxc, fam = spin_functionals(funcid, use_libxc)
    on_host = bool(libxc) or bool(host_functional)
    plan = resolve_plan(basis, coords, weights, plan, ncores, leaf_size, xc_bf_screen)
    nbf = plan.nbf
    stream = cp_stream if cp_stream is not None else cp.cuda.get_current_stream()
    mark = _Timer(stream, debug or timings is not None)
    with stream:
        nb_stream = cuda.external_stream(stream.ptr)
        gp = gpu_plan_data(plan, max_batch_bytes)
        D, occupied = _densities((dmat_alpha, dmat_beta), nbf, dtype)
        key = _energy_key(fam, dtype)
        nd1 = 1 if fam == 1 else 4          # components of the basis functions: values (and gradients)
        chunks = gp.batches(_work_bytes_energy(fam, dtype.itemsize), key)
        use_cache = bool(ao_cache)
        if use_cache and gp.cached_ao(key, nd1, dtype) is None and not gp.ao_cache_fits(key, nd1, dtype):
            if (key, dtype.name) not in gp._ao_cache_refused:
                gp._ao_cache_refused.add((key, dtype.name))
                print('The AO cache (' + str(round(gp.ao_cache_bytes(key, nd1, dtype) / 1e9, 2)) + ' GB in '
                      + dtype.name + ') does not fit on the device: the basis functions are recomputed.', flush=True)
            gp.release_ao_cache()           # a cache of the other precision would only hold memory from now on
            use_cache = False
        cached = gp.cached_ao(key, nd1, dtype) if use_cache else None
        new_cache = None
        if use_cache and cached is None:
            gp.release_ao_cache()           # a cache of the other precision gives its memory to this one
            new_cache = []
        gp.reserve(key)
        nbD = [_nb(d) for d in D]
        Vu = [cp.zeros((nbf, nbf)) for _ in range(2)]
        nb_V = [_nb(v) for v in Vu]
        exc_parts = []
        nelec_parts = []
        mark('setup', t_start)
        for ich, ch in enumerate(chunks):
            t0 = timer()
            pts = gp.chunk_points(ch)
            lo_local = ch.nb['leaf_lo_local']
            n_c = pts['n']
            w = pts['weights']
            ao = _chunk_ao(gp, ch, ich, dtype, nd1, cached, new_cache, nb_stream)
            # ---- pass 1: the densities of the two spins at the points of the chunk
            rho = cp.zeros((2, n_c))
            grad = cp.zeros((2, 3, n_c if fam >= 2 else 1))
            tau = cp.zeros((2, n_c if fam == 4 else 1))
            for s in range(2):
                if occupied[s]:
                    _chunk_density(gp, ch, ao, nbD[s], dtype, fam, nd1, lo_local, rho[s], grad[s], tau[s], nb_stream,
                                   mark)
            # ---- the functional at the points of the chunk (it is pointwise)
            t0 = timer()
            e, vrho, vsigma, vtau = functional_spin(native, libxc, fam, rho, grad, tau, ncores, on_host)
            exc_parts.append(cp.dot(w, _finite_or_zero(e)))
            nelec_parts.append(cp.stack((cp.dot(w, rho[0]), cp.dot(w, rho[1]))))
            fac = cp.zeros((2, 5, n_c), dtype=dtype)
            for s in range(2):
                if fam == 1:
                    _factors_lda_spin(w, vrho[s], fac[s, 0])
                else:
                    o = 1 - s
                    _factors_gga_spin(w, vrho[s], vsigma[2 * s], vsigma[1], grad[s, 0], grad[s, 1], grad[s, 2],
                                      grad[o, 0], grad[o, 1], grad[o, 2], fac[s, 0], fac[s, 1], fac[s, 2], fac[s, 3])
                if fam == 4:
                    _factor_tau_spin(w, vtau[s], fac[s, 4])
            del e, vrho, vsigma, vtau, rho, grad, tau
            mark('functional', t0)
            # ---- pass 2: the potential matrices of the two spins
            for s in range(2):
                _chunk_potential(gp, ch, ao, fac[s], dtype, fam, nd1, lo_local, nb_V[s], nb_stream, mark)
            del ao, fac
        if new_cache is not None:
            gp.ao_cache = {'key': key, 'nd': nd1, 'dtype': dtype, 'buffers': new_cache}
        t0 = timer()
        v_alpha, v_beta = (_symmetric(v) for v in Vu)
        del Vu
        exc = cp.sum(cp.stack(exc_parts)) if exc_parts else cp.zeros(())
        nelec = cp.sum(cp.stack(nelec_parts), axis=0) if nelec_parts else cp.zeros(2)
        exc_h, nel_a, nel_b = (float(x) for x in cp.asnumpy(cp.concatenate((exc.reshape(1), nelec))))
        mark('assemble', t0)
    if print_nelec:
        print('Number of electrons: ', nel_a + nel_b)
    mark.timings['total'] = timer() - t_start
    mark.timings['batches'] = len(chunks)
    if timings is not None:
        timings.update(mark.timings)
    if debug:
        print('eval_xc_4_spin_cupy timings (s):', {key: round(val, 4) for key, val in mark.timings.items()},
              '| ' + dtype.name)
    if return_numpy:
        return exc_h, cp.asnumpy(v_alpha), cp.asnumpy(v_beta)
    return exc_h, v_alpha, v_beta
