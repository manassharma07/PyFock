"""
SCAN exchange (LibXC 263) and correlation (267), one grid point at a time, with analytic derivatives:
J. Sun, A. Ruzsinszky and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015).

The structure is that of r2SCAN (``mgga_r2scan_task.py``), without its regularizations: the iso-orbital indicator is
alpha = (tau - tau_W) / tau_unif, the switching functions are the original exponentials, which are flat to all orders at
alpha = 1, and the interpolated exchange carries the (1 - alpha) terms of the fourth-order gradient expansion.

The scalar functions serve the CPU kernels (:mod:`pyfock.XC.pointwise`) and, compiled for the device, the GPU
(:mod:`pyfock.XC.pointwise_cupy`).
"""
import math

import numpy as np
from numba import njit

from .mgga_helpers import PBE_BETA, PBE_GAMMA, PW92_UNPOLARIZED
from .mgga_r2scan_task import (_R2SCAN_C_LOW, _R2SCAN_C_SWITCH, _R2SCAN_X_A1, _R2SCAN_X_H0, _R2SCAN_X_K1, _R2SCAN_X_MU,
                               _R2SCAN_X_SWITCH)
from .pointwise_helpers import _NB, _NBI, _cbrt, _potentials, _pw92, RHO_MIN, SIGMA_MIN, TAU_MIN

__all__ = ['mgga_x_scan_point', 'mgga_c_scan_point']

_B2 = math.sqrt(5913.0 / 405000.0)
_B1 = 511.0 / 13500.0 / (2.0 * _B2)
_B3 = 0.5
_B4 = _R2SCAN_X_MU ** 2 / _R2SCAN_X_K1 - 1606.0 / 18225.0 - _B1 ** 2


@njit(**_NBI)
def _scan_variables(rho, sigma, tau):
    """rho above the cut-off, rho^(1/3), and p = s^2 and alpha with their derivatives."""
    r = max(rho, RHO_MIN)
    s = max(sigma, SIGMA_MIN)
    t = max(tau, TAU_MIN)
    kf2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    rho13 = _cbrt(r)
    dp_dsigma = 1.0 / (4.0 * kf2 * rho13 ** 8)
    p = s * dp_dsigma
    tau_unif = 0.3 * kf2 * rho13 ** 5
    tau_w = s / (8.0 * r)
    inside = tau_w < t
    alpha = (t - tau_w) / tau_unif if inside else 0.0
    dalpha_drho = (tau_w / tau_unif - 5.0 / 3.0 * alpha) / r if inside else 0.0
    dalpha_dsigma = -1.0 / (8.0 * r * tau_unif) if inside else 0.0
    dalpha_dtau = 1.0 / tau_unif if inside else 0.0
    return r, rho13, p, -8.0 / 3.0 * p / r, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau


@njit(**_NBI)
def _scan_switch(alpha, params):
    """f(alpha) and df/dalpha: exp(-c1 a / (1 - a)) below 1 and -d exp(c2 / (1 - a)) above."""
    c1, c2, d = params
    one = 1.0 - alpha
    if abs(one) < 1e-3:         # exp(-c / |1 - alpha|) < 1e-270
        return 0.0, 0.0
    u = 1.0 / one
    if one > 0.0:
        f = math.exp(-c1 * alpha * u)
        return f, -c1 * u * u * f
    f = -d * math.exp(c2 * u)
    return f, c2 * u * u * f


@njit(**_NB)
def mgga_x_scan_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of SCAN exchange (LibXC 263) at one point (analytic derivatives)."""
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _scan_variables(rho, sigma, tau)
    f, df = _scan_switch(alpha, _R2SCAN_X_SWITCH)
    k1 = _R2SCAN_X_K1
    h0 = _R2SCAN_X_H0

    c4 = _B4 * math.exp(-abs(_B4) / _R2SCAN_X_MU * p)
    one = 1.0 - alpha
    e3 = _B2 * math.exp(-_B3 * one * one)
    q1 = _B1 * p + one * e3
    y = p * (_R2SCAN_X_MU + c4 * p) + q1 * q1
    dy_dp = _R2SCAN_X_MU + c4 * p * (2.0 - abs(_B4) / _R2SCAN_X_MU * p) + 2.0 * q1 * _B1
    dy_dalpha = -2.0 * q1 * e3 * (1.0 - 2.0 * _B3 * one * one)
    h1 = 1.0 + k1 * y / (k1 + y)
    dh1 = (k1 / (k1 + y)) ** 2

    q = p ** -0.25
    ex = math.exp(-_R2SCAN_X_A1 * q)
    g = 1.0 - ex
    dg = -0.25 * _R2SCAN_X_A1 * ex * q / p if ex > 0.0 else 0.0

    h = h1 + f * (h0 - h1)
    dF_dp = (1.0 - f) * dh1 * dy_dp * g + h * dg
    dF_dalpha = (df * (h0 - h1) + (1.0 - f) * dh1 * dy_dalpha) * g
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return _potentials(rho, sigma, tau, cx * h * g,
                       cx * (h * g / (3.0 * r) + dF_dp * dp_drho + dF_dalpha * dalpha_drho),
                       cx * (dF_dp * dp_dsigma + dF_dalpha * dalpha_dsigma),
                       cx * dF_dalpha * dalpha_dtau)


@njit(**_NB)
def mgga_c_scan_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of SCAN correlation (267, zeta = 0) at one point (analytic derivatives)."""
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _scan_variables(rho, sigma, tau)
    f, df = _scan_switch(alpha, _R2SCAN_C_SWITCH)
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    srs = math.sqrt(rs)
    gamma = PBE_GAMMA

    # the single-orbital limit, alpha = 0
    b1c, b2c, b3c, chi = _R2SCAN_C_LOW
    d = 1.0 + b2c * srs + b3c * rs
    e0 = -b1c / d
    de0 = b1c * (0.5 * b2c / srs + b3c) / (d * d)
    w0 = math.expm1(-e0 / b1c)
    u = 1.0 + 4.0 * chi * p
    g0 = u ** -0.25
    n0 = 1.0 + w0 * (1.0 - g0)
    eps0 = e0 + b1c * math.log(n0)
    deps0_drs = de0 - (w0 + 1.0) * de0 * (1.0 - g0) / n0
    deps0_dp = b1c * w0 * chi * g0 / (u * n0)

    # the slowly varying limit, alpha = 1
    e, de = _pw92(rs, PW92_UNPOLARIZED)
    w1 = math.expm1(-e / gamma)
    dw1 = -(w1 + 1.0) * de / gamma
    beta = PBE_BETA * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    yp = beta * 0.25 * np.pi * (2.25 * np.pi) ** (1.0 / 3.0) / (gamma * w1 * rs)
    dyp = yp * (0.1 / (1.0 + 0.1 * rs) - 0.1778 / (1.0 + 0.1778 * rs) - dw1 / w1 - 1.0 / rs)
    u = 1.0 + 4.0 * p * yp
    g1 = u ** -0.25
    n1 = 1.0 + w1 * (1.0 - g1)
    dg1 = w1 * g1 / u
    eps1 = e + gamma * math.log(n1)
    deps1_drs = de + gamma * (dw1 * (1.0 - g1) + dg1 * p * dyp) / n1
    deps1_dp = gamma * dg1 * yp / n1

    deps_drs = deps1_drs + f * (deps0_drs - deps1_drs)
    deps_dp = deps1_dp + f * (deps0_dp - deps1_dp)
    deps_dalpha = df * (eps0 - eps1)
    return _potentials(rho, sigma, tau, eps1 + f * (eps0 - eps1),
                       -deps_drs * rs / (3.0 * r) + deps_dp * dp_drho + deps_dalpha * dalpha_drho,
                       deps_dp * dp_dsigma + deps_dalpha * dalpha_dsigma,
                       deps_dalpha * dalpha_dtau)
