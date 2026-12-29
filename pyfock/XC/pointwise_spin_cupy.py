"""
The native functionals at any spin polarization on the GPU: the device counterpart of
:func:`pyfock.Integrals.eval_xc_3_spin_helpers.xc_native_eval_spin`.

Exchange follows from the closed-shell functionals on the device (:func:`pyfock.XC.func_compute`) at twice the density
of each spin, by the spin scaling of :mod:`pyfock.XC.pointwise_spin`. Correlation, and the B97 family, is the source of
the CPU kernels (:func:`pyfock.XC.pointwise_spin.correlation_spin_point`) compiled for the device: one kernel launch
for all of them, one thread per grid point.
"""
import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

from .pointwise_spin import correlation_spin_point
from .xcfunc_handler import func_compute, get_semilocal_family

__all__ = ['eval_native_spin_cupy']

_RHO_SPIN_MIN = 5e-13     # as in pyfock.Integrals.eval_xc_3_spin_helpers


@cuda.jit(cache=True)
def _correlation_kernel(fids, coefs, rho, sigma, tau, e, vrho, vsigma, vtau):
    """Adds the coefficient-weighted correlation functionals ``fids`` at every point (the arrays of
    :func:`eval_native_spin_cupy`; ``sigma`` and ``tau`` may have a single point, which stands for zeros)."""
    i = cuda.grid(1)
    if i < rho.shape[1]:
        ra = rho[0, i]
        rb = rho[1, i]
        saa = 0.0
        sab = 0.0
        sbb = 0.0
        ta = 0.0
        tb = 0.0
        if sigma.shape[1] > 1:
            saa = sigma[0, i]
            sab = sigma[1, i]
            sbb = sigma[2, i]
        if tau.shape[1] > 1:
            ta = tau[0, i]
            tb = tau[1, i]
        a = 0.0
        va = 0.0
        vb = 0.0
        vaa = 0.0
        vab = 0.0
        vbb = 0.0
        vta = 0.0
        vtb = 0.0
        for f in range(fids.shape[0]):
            c = coefs[f]
            x0, x1, x2, x3, x4, x5, x6, x7 = correlation_spin_point(fids[f], ra, rb, saa, sab, sbb, ta, tb)
            a += c * x0
            va += c * x1
            vb += c * x2
            vaa += c * x3
            vab += c * x4
            vbb += c * x5
            vta += c * x6
            vtb += c * x7
        e[i] += a
        vrho[0, i] += va
        vrho[1, i] += vb
        if vsigma.shape[1] > 1:
            vsigma[0, i] += vaa
            vsigma[1, i] += vab
            vsigma[2, i] += vbb
        if vtau.shape[1] > 1:
            vtau[0, i] += vta
            vtau[1, i] += vtb


if cp is not None:
    # e += rho_s eps, v_s += c v where the spin has a density; non-finite numbers count as zero
    _add_energy = cp.ElementwiseKernel(
        'float64 rho, float64 c, float64 eps, float64 v', 'float64 e, float64 vrho',
        '''if (rho > 5e-13) { double a = c * rho * eps; double b = c * v;
                              if (isfinite(a)) e += a; if (isfinite(b)) vrho += b; }''',
        'pyfock_spin_exchange_energy')
    _add_scaled = cp.ElementwiseKernel(
        'float64 rho, float64 c, float64 v', 'float64 out',
        'if (rho > 5e-13) { double a = c * v; if (isfinite(a)) out += a; }', 'pyfock_spin_exchange_scaled')
else:                                   # pragma: no cover - CPU-only install
    _add_energy = _add_scaled = None


def eval_native_spin_cupy(native, rho, sigma=None, tau=None):
    """
    Energy per volume and its derivatives for the native functionals ``native = (fids_x, coefs_x, fids_c, coefs_c)`` of
    :func:`pyfock.Integrals.spin_functionals` at the spin densities ``rho[2, N]`` (alpha, beta), ``sigma[3, N]`` (aa, ab,
    bb) and ``tau[2, N]``, CuPy float64 arrays on the current stream.

    Returns ``(e[N], vrho[2, N], vsigma[3, N], vtau[2, N])``; ``vsigma`` and ``vtau`` are None when ``sigma`` and
    ``tau`` are not given (LDA; LDA and GGA).
    """
    fids_x, coefs_x, fids_c, coefs_c = native
    n = int(rho.shape[1])
    e = cp.zeros(n)
    vrho = cp.zeros((2, n))
    vsigma = cp.zeros((3, n)) if sigma is not None else None
    vtau = cp.zeros((2, n)) if tau is not None else None
    if n == 0:
        return e, vrho, vsigma, vtau
    for s in range(2 if len(fids_x) else 0):
        rho_s = rho[s]
        r2 = cp.maximum(2.0 * rho_s, 2.0 * _RHO_SPIN_MIN)
        s4 = 4.0 * sigma[2 * s] if sigma is not None else None
        t2 = 2.0 * tau[s] if tau is not None else None
        for fid, coef in zip(fids_x, coefs_x):
            fid = int(fid)
            family = get_semilocal_family(fid)
            if family == 4:
                ret = func_compute(fid, r2, sigma=s4, tau=t2, use_gpu=True)
            elif family == 2:
                ret = func_compute(fid, r2, sigma=s4, use_gpu=True)
            else:
                ret = func_compute(fid, r2, use_gpu=True)
            _add_energy(rho_s, float(coef), ret[0], ret[1], e, vrho[s])
            if family >= 2:
                _add_scaled(rho_s, 2.0 * float(coef), ret[2], vsigma[2 * s])
            if family == 4:
                _add_scaled(rho_s, float(coef), ret[3], vtau[s])
            del ret
    if len(fids_c):
        one = cp.zeros((3, 1))
        stream = cuda.external_stream(cp.cuda.get_current_stream().ptr)
        arrays = (cp.ascontiguousarray(rho), one if sigma is None else cp.ascontiguousarray(sigma),
                  one[:2] if tau is None else cp.ascontiguousarray(tau), e, vrho,
                  one if vsigma is None else vsigma, one[:2] if vtau is None else vtau)
        _correlation_kernel[(n + 127) // 128, 128, stream](
            cuda.as_cuda_array(cp.asarray(np.ascontiguousarray(fids_c, dtype=np.int64)), sync=False),
            cuda.as_cuda_array(cp.asarray(np.ascontiguousarray(coefs_c, dtype=np.float64)), sync=False),
            *[cuda.as_cuda_array(a, sync=False) for a in arrays])
    return e, vrho, vsigma, vtau
