"""
The scalar functionals of ``b97_series.py``, ``mgga_scan.py``, ``short_range.py`` and ``gga_x_rpw86.py`` on the GPU: the
source of the CPU kernels compiled for the device, one kernel launch per functional and no array temporaries.
"""
import numpy as np
from numba import cuda

try:
    import cupy as cp
except Exception:
    cp = None

from .b97_series import WB97_SERIES, gga_xc_wb97_point, mgga_xc_b97m_v_point, mgga_xc_wb97m_v_point
from .gga_x_rpw86 import gga_x_rpw86_point
from .mgga_scan import mgga_c_scan_point, mgga_x_scan_point
from .pointwise import SR_B88_033
from .short_range import gga_x_sr_b88_point

__all__ = ['eval_pointwise_cupy']

_WB97 = WB97_SERIES[463]
_WB97X = WB97_SERIES[464]
_WB97X_D = WB97_SERIES[471]
_WB97X_D3 = WB97_SERIES[399]
_WB97X_V = WB97_SERIES[466]


@cuda.jit(cache=True)
def _wb97_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_xc_wb97_point(rho[i], sigma[i], _WB97)


@cuda.jit(cache=True)
def _wb97x_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_xc_wb97_point(rho[i], sigma[i], _WB97X)


@cuda.jit(cache=True)
def _wb97x_d_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_xc_wb97_point(rho[i], sigma[i], _WB97X_D)


@cuda.jit(cache=True)
def _wb97x_d3_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_xc_wb97_point(rho[i], sigma[i], _WB97X_D3)


@cuda.jit(cache=True)
def _wb97x_v_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_xc_wb97_point(rho[i], sigma[i], _WB97X_V)


@cuda.jit(cache=True)
def _rpw86_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_x_rpw86_point(rho[i], sigma[i])


@cuda.jit(cache=True)
def _sr_b88_kernel(rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i] = gga_x_sr_b88_point(rho[i], sigma[i], 0.33)


@cuda.jit(cache=True)
def _b97m_v_kernel(rho, sigma, tau, e, vrho, vsigma, vtau):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i], vtau[i] = mgga_xc_b97m_v_point(rho[i], sigma[i], tau[i])


@cuda.jit(cache=True)
def _wb97m_v_kernel(rho, sigma, tau, e, vrho, vsigma, vtau):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i], vtau[i] = mgga_xc_wb97m_v_point(rho[i], sigma[i], tau[i])


@cuda.jit(cache=True)
def _scan_x_kernel(rho, sigma, tau, e, vrho, vsigma, vtau):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i], vtau[i] = mgga_x_scan_point(rho[i], sigma[i], tau[i])


@cuda.jit(cache=True)
def _scan_c_kernel(rho, sigma, tau, e, vrho, vsigma, vtau):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        e[i], vrho[i], vsigma[i], vtau[i] = mgga_c_scan_point(rho[i], sigma[i], tau[i])


_GGA_KERNELS = {463: _wb97_kernel, 464: _wb97x_kernel, 471: _wb97x_d_kernel, 399: _wb97x_d3_kernel,
                466: _wb97x_v_kernel, 144: _rpw86_kernel, SR_B88_033: _sr_b88_kernel}
_MGGA_KERNELS = {254: _b97m_v_kernel, 531: _wb97m_v_kernel, 263: _scan_x_kernel, 267: _scan_c_kernel}


def eval_pointwise_cupy(fid, rho, sigma, tau=None):
    """Energy per particle and derivatives of the functional ``fid`` for CuPy arrays (float64), on the current stream:
    ``(e, vrho, vsigma)`` of a GGA and ``(e, vrho, vsigma, vtau)`` of a meta-GGA."""
    if cp is None:
        raise ImportError('CuPy is required for eval_pointwise_cupy')
    args = [cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64)).ravel()
            for a in ((rho, sigma) if fid in _GGA_KERNELS else (rho, sigma, tau))]
    n = args[0].shape[0]
    out = [cp.empty(n, dtype=cp.float64) for _ in range(len(args) + 1)]
    if n:
        kernel = _GGA_KERNELS[fid] if fid in _GGA_KERNELS else _MGGA_KERNELS[fid]
        stream = cuda.external_stream(cp.cuda.get_current_stream().ptr)
        kernel[(n + 127) // 128, 128, stream](*[cuda.as_cuda_array(a, sync=False) for a in args + out])
    return tuple(out)
