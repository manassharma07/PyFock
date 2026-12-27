"""
The power-series functionals of the B97 form with short-range exchange and VV10-type nonlocal correlation, one grid
point at a time: wB97, wB97X, wB97X-D, wB97X-D3, wB97X-V (GGA), B97M-V and wB97M-V (meta-GGA). Only the semilocal part
is here; the exact exchange and the nonlocal correlation are added by the SCF (:mod:`pyfock.DFT`).

Exchange is the (attenuated) exchange of the uniform gas and correlation the PW92 energies of the parallel and of the
opposite spins, each multiplied by an inhomogeneity correction factor

    g = sum_ij c_ij w^i u^j,   u = gamma x^2 / (1 + gamma x^2),   x^2 = |grad rho_s|^2 / rho_s^(8/3),
    w = (t - 1) / (t + 1),     t = (3/5) (6 pi^2)^(2/3) rho_s^(5/3) / (2 tau_s)

with gamma = 0.004 (exchange), 0.2 (parallel spins) and 0.006 (opposite spins); the GGAs have i = 0 only.

J.-D. Chai and M. Head-Gordon, J. Chem. Phys. 128, 084106 (2008) [wB97, wB97X];
J.-D. Chai and M. Head-Gordon, Phys. Chem. Chem. Phys. 10, 6615 (2008) [wB97X-D];
Y.-S. Lin, G.-D. Li, S.-P. Mao and J.-D. Chai, J. Chem. Theory Comput. 9, 263 (2013) [wB97X-D3];
N. Mardirossian and M. Head-Gordon, Phys. Chem. Chem. Phys. 16, 9904 (2014) [wB97X-V];
N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 142, 074111 (2015) [B97M-V];
N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 144, 214110 (2016) [wB97M-V].

The scalar functions serve the CPU kernels (:mod:`pyfock.XC.pointwise`) and, compiled for the device, the GPU
(:mod:`pyfock.XC.pointwise_cupy`).
"""
import numpy as np
from numba import njit

from .mgga_helpers import (PW92_POLARIZED, PW92_POLARIZED_ROUNDED, PW92_UNPOLARIZED, PW92_UNPOLARIZED_ROUNDED)
from .pointwise_helpers import _NB, _NBI, _cbrt, _gga_potentials, _potentials, _pw92, RHO_MIN, SIGMA_MIN, TAU_MIN
from .short_range import attenuation_factor

__all__ = ['WB97_SERIES', 'gga_xc_wb97_point', 'mgga_xc_b97m_v_point', 'mgga_xc_wb97m_v_point']

_GAMMA_X = 0.004
_GAMMA_SS = 0.2
_GAMMA_OS = 0.006
# 0.6 (6 pi^2)^(2/3): 2 tau / rho^(5/3) of the uniform gas, for one spin
_CF2 = 0.6 * (6.0 * np.pi * np.pi) ** (2.0 / 3.0)

# LibXC ID: (omega, exchange, parallel-spin and opposite-spin coefficients of u^0 ... u^4)
WB97_SERIES = {
    463: (0.4, (1.00000, 1.13116, -2.74915, 12.0900, -5.71642),
          (1.00000, -2.55352, 11.8926, -26.9452, 17.0927), (1.00000, 3.99051, -17.0066, 1.07292, 8.88211)),
    464: (0.3, (0.842294, 0.726479, 1.04760, -5.70635, 13.2794),
          (1.00000, -4.33879, 18.2308, -31.7430, 17.2901), (1.00000, 2.37031, -11.3995, 6.58405, -3.78132)),
    471: (0.2, (0.777964, 0.661160, 0.574541, -5.25671, 11.6386),
          (1.00000, -6.90539, 31.3343, -51.0533, 26.4423), (1.00000, 1.79413, -12.0477, 14.0847, -8.50809)),
    399: (0.25, (0.804272, 0.698900, 0.508940, -3.744903, 10.060790),
          (1.00000, -4.868902, 21.295726, -36.020866, 19.177018),
          (1.00000, 2.433266, -15.446008, 17.644390, -8.879494)),
    466: (0.3, (0.833, 0.603, 1.194, 0.0, 0.0), (0.556, -0.257, 0.0, 0.0, 0.0), (1.219, -1.850, 0.0, 0.0, 0.0)),
}


@njit(**_NBI)
def _uniform_energies(rho13, omega, pw92_polarized, pw92_unpolarized):
    """
    Energies per particle of the uniform gas and rho times their derivatives: (attenuated) exchange, PW92
    correlation of the parallel spins (both of them) and of the opposite spins.
    """
    ex = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    if omega > 0.0:
        a = omega / (2.0 * (3.0 * np.pi * np.pi) ** (1.0 / 3.0) * rho13)
        f, df = attenuation_factor(a)
        dex = ex * (f - a * df) / 3.0
        ex = ex * f
    else:
        dex = ex / 3.0
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    rs_ss = 2.0 ** (1.0 / 3.0) * rs
    e_ss, de_ss = _pw92(rs_ss, pw92_polarized)
    e_os, de_os = _pw92(rs, pw92_unpolarized)
    de_ss = -de_ss * rs_ss / 3.0
    de_os = -de_os * rs / 3.0 - de_ss
    return ex, dex, e_ss, de_ss, e_os - e_ss, de_os


@njit(**_NBI)
def _u_of_x2(x2, gamma):
    """u = gamma x^2 / (1 + gamma x^2) and du/dx^2."""
    v = 1.0 / (1.0 + gamma * x2)
    return gamma * x2 * v, gamma * v * v


@njit(**_NBI)
def _series5(u, c):
    """The polynomial c0 + c1 u + ... + c4 u^4 and its derivative."""
    g = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * c[4])))
    dg = c[1] + u * (2.0 * c[2] + u * (3.0 * c[3] + u * 4.0 * c[4]))
    return g, dg


@njit(**_NBI)
def gga_xc_wb97_point(rho, sigma, params):
    """eps, vrho, vsigma of the semilocal part of a member of the wB97 family (an entry of ``WB97_SERIES``)."""
    omega, cx, css, cos = params
    r = max(rho, RHO_MIN)
    s = max(sigma, SIGMA_MIN)
    rho13 = _cbrt(r)
    dx2 = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x2 = s * dx2
    ex, dex, e_ss, de_ss, e_os, de_os = _uniform_energies(rho13, omega, PW92_POLARIZED_ROUNDED,
                                                          PW92_UNPOLARIZED_ROUNDED)
    u, du = _u_of_x2(x2, _GAMMA_X)
    gx, dgx = _series5(u, cx)
    dgx *= du
    u, du = _u_of_x2(x2, _GAMMA_SS)
    gss, dgss = _series5(u, css)
    dgss *= du
    u, du = _u_of_x2(x2, _GAMMA_OS)
    gos, dgos = _series5(u, cos)
    dgos *= du
    deps_dx2 = ex * dgx + e_ss * dgss + e_os * dgos
    return _gga_potentials(rho, sigma, ex * gx + e_ss * gss + e_os * gos,
                           (dex * gx + de_ss * gss + de_os * gos - 8.0 / 3.0 * x2 * deps_dx2) / r,
                           deps_dx2 * dx2)


@njit(**_NBI)
def _b97m_v_factors(w, ux, us, uo):
    """The correction factors of B97M-V and their derivatives: (g, dg/dw, dg/du) of exchange, parallel and
    opposite spins."""
    gx = 1.000 + ux * (1.308 + ux * 1.901) + w * (0.416 + 3.070 * ux)
    gx_w = 0.416 + 3.070 * ux
    gx_u = 1.308 + 2.0 * 1.901 * ux + 3.070 * w
    w2 = w * w
    w3 = w2 * w
    us2 = us * us
    q = -1.855 + w3 * (-20.497 - 20.364 * w)
    gs = 1.000 - 5.668 * w + us2 * q
    gs_w = -5.668 - us2 * w2 * (3.0 * 20.497 + 4.0 * 20.364 * w)
    gs_u = 2.0 * us * q
    uo2 = uo * uo
    go = 1.000 + uo * 1.573 - 6.298 * uo2 * uo + 2.535 * w - 6.427 * w3 * uo2
    go_w = 2.535 - 3.0 * 6.427 * w2 * uo2
    go_u = 1.573 - 3.0 * 6.298 * uo2 - 2.0 * 6.427 * w3 * uo
    return gx, gx_w, gx_u, gs, gs_w, gs_u, go, go_w, go_u


@njit(**_NBI)
def _wb97m_v_factors(w, ux, us, uo):
    """The correction factors of wB97M-V and their derivatives, as in :func:`_b97m_v_factors`."""
    gx = 0.85 + 1.007 * ux + 0.259 * w
    gx_w = 0.259
    gx_u = 1.007
    w2 = w * w
    w3 = w2 * w
    us2 = us * us
    us3 = us2 * us
    gs = 0.443 + w * (-4.535 - 3.390 * w) - 1.437 * us2 * us2 + 4.278 * w2 * w2 * us3
    gs_w = -4.535 - 2.0 * 3.390 * w + 4.0 * 4.278 * w3 * us3
    gs_u = -4.0 * 1.437 * us3 + 3.0 * 4.278 * w2 * w2 * us2
    w5 = w3 * w2
    go = 1.000 + w * (1.358 + 2.924 * w) - 8.812 * w2 * uo + w5 * w * (-1.390 + 9.142 * uo)
    go_w = 1.358 + 2.0 * 2.924 * w - 2.0 * 8.812 * w * uo + 6.0 * w5 * (-1.390 + 9.142 * uo)
    go_u = -8.812 * w2 + 9.142 * w5 * w
    return gx, gx_w, gx_u, gs, gs_w, gs_u, go, go_w, go_u


@njit(**_NBI)
def _b97m_point(rho, sigma, tau, omega, range_separated):
    r = max(rho, RHO_MIN)
    s = max(sigma, SIGMA_MIN)
    t = max(tau, TAU_MIN)
    rho13 = _cbrt(r)
    dx2 = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x2 = s * dx2
    dy = 2.0 * 2.0 ** (2.0 / 3.0) / rho13 ** 5
    y = t * dy
    v = 1.0 / (_CF2 + y)
    w = (_CF2 - y) * v
    dw_dy = -2.0 * _CF2 * v * v
    ex, dex, e_ss, de_ss, e_os, de_os = _uniform_energies(rho13, omega, PW92_POLARIZED, PW92_UNPOLARIZED)
    ux, dux = _u_of_x2(x2, _GAMMA_X)
    us, dus = _u_of_x2(x2, _GAMMA_SS)
    uo, duo = _u_of_x2(x2, _GAMMA_OS)
    if range_separated:
        gx, gx_w, gx_u, gs, gs_w, gs_u, go, go_w, go_u = _wb97m_v_factors(w, ux, us, uo)
    else:
        gx, gx_w, gx_u, gs, gs_w, gs_u, go, go_w, go_u = _b97m_v_factors(w, ux, us, uo)
    deps_dx2 = ex * gx_u * dux + e_ss * gs_u * dus + e_os * go_u * duo
    deps_dy = (ex * gx_w + e_ss * gs_w + e_os * go_w) * dw_dy
    return _potentials(rho, sigma, tau, ex * gx + e_ss * gs + e_os * go,
                       (dex * gx + de_ss * gs + de_os * go - (8.0 * x2 * deps_dx2 + 5.0 * y * deps_dy) / 3.0) / r,
                       deps_dx2 * dx2, deps_dy * dy)


@njit(**_NB)
def mgga_xc_b97m_v_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of the semilocal part of B97M-V (LibXC 254) at one point."""
    return _b97m_point(rho, sigma, tau, 0.0, False)


@njit(**_NB)
def mgga_xc_wb97m_v_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of the semilocal part of wB97M-V (LibXC 531) at one point."""
    return _b97m_point(rho, sigma, tau, 0.3, True)
