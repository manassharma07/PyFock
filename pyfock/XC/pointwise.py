"""
Point-wise (scalar) Numba versions of the native functionals that are not compiled array functions: the
meta-GGAs, PW91 correlation, the wB97/B97M-V families, short-range B88 and rPW86 exchange. They are what :mod:`pyfock.Integrals.eval_xc_3` evaluates inside its parallel
kernel, one grid point at a time, so that no array temporaries are created.

They are transcriptions of the array versions in ``mgga_x_tpss.py``, ``mgga_c_tpss.py``,
``mgga_m06_l.py``, ``mgga_r2scan_task.py``, ``mgga_helpers.py`` and ``gga_c_pw91.py``, with the
derivatives obtained in the same way (analytically for the meta-GGAs, by a complex step for PW91),
so the two agree to rounding (``tests/test_eval_xc_3.py`` checks it). Any change to one of the
array versions must be carried over here.

The functionals of ``b97_series.py``, ``mgga_scan.py``, ``short_range.py`` and ``gga_x_rpw86.py`` exist only in scalar form:
the CPU kernels, :func:`eval_pointwise_arrays` and the GPU (:mod:`pyfock.XC.pointwise_cupy`) compile the same source.
"""
import math
import numpy as np
from numba import njit

from .mgga_r2scan_task import (_R2SCAN_ETA, _R2SCAN_DP4, _R2SCAN_X_SWITCH, _R2SCAN_X_POLY, _R2SCAN_X_K1, _R2SCAN_X_H0,
                               _R2SCAN_X_A1, _R2SCAN_X_MU, _R2SCAN_X_C2, _R2SCAN_C_SWITCH, _R2SCAN_C_POLY,
                               _R2SCAN_C_LOW, _R2SCAN_C_DF2, _TASK_C, _TASK_D, _TASK_H0X, _TASK_ANU, _TASK_BNU)
from .mgga_m06_l import (_M06L_X_A, _M06L_X_D, _M06L_C_CSS, _M06L_C_CAB, _M06L_C_DSS, _M06L_C_DAB, _M06L_CF2)
from .mgga_x_tpss import _TPSS_X_PARAMS
from .mgga_helpers import PBE_BETA, PBE_GAMMA, PW92_POLARIZED, PW92_UNPOLARIZED
from .b97_series import WB97_SERIES, gga_xc_wb97_point, mgga_xc_b97m_v_point, mgga_xc_wb97m_v_point
from .gga_x_rpw86 import gga_x_rpw86_point
from .mgga_scan import mgga_c_scan_point, mgga_x_scan_point
from .short_range import gga_x_sr_b88_point
from .pointwise_helpers import _NB, _NBI, _cbrt, _finite, _potentials, _pw92, _pw92_second_derivative

__all__ = ['POINTWISE_IDS', 'mgga_x_tpss_point', 'mgga_c_tpss_point', 'mgga_x_m06_l_point', 'mgga_c_m06_l_point',
           'mgga_x_r2scan_point', 'mgga_c_r2scan_point', 'mgga_x_task_point', 'gga_c_pw91_point',
           'eval_pointwise_mgga', 'eval_pointwise_gga', 'eval_pointwise_arrays', 'POINTWISE_GGA_IDS', 'SR_B88_033']

_PW91_RHO_CUTOFF = 1e-12
_PW91_COMPLEX_STEP = 1e-30


# ---------------------------------------------------------------------------------------
# r2SCAN and TASK (mgga_r2scan_task.py)
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def _r2scan_variables(rho, sigma, tau):
    rho = max(rho, 1e-12)
    sigma = max(sigma, 1e-30)
    tau = max(tau, 1e-14)
    kf2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    rho13 = _cbrt(rho)
    dp_dsigma = 1.0 / (4.0 * kf2 * rho13 ** 8)
    p = sigma * dp_dsigma
    dp_drho = -8.0 / 3.0 * p / rho
    tau_unif = 0.3 * kf2 * rho13 ** 5
    tau_w = sigma / (8.0 * rho)
    denom = tau_unif + _R2SCAN_ETA * tau_w
    alpha = (tau - tau_w) / denom
    dalpha_drho = (tau_w - alpha * (5.0 / 3.0 * tau_unif - _R2SCAN_ETA * tau_w)) / (rho * denom)
    dalpha_dsigma = -(1.0 + _R2SCAN_ETA * alpha) / (8.0 * rho * denom)
    dalpha_dtau = 1.0 / denom
    return rho, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau


@njit(**_NBI)
def _r2scan_switch(alpha, params, poly):
    c1, c2, d = params
    if alpha <= 0.0:
        u = 1.0 / (1.0 - alpha)
        f = math.exp(-c1 * alpha * u)
        return f, -c1 * u * u * f
    if alpha > 2.5:
        u = 1.0 / (1.0 - alpha)
        f = -d * math.exp(c2 * u)
        return f, c2 * u * u * f
    f = poly[7]
    df = 0.0
    for k in range(6, -1, -1):
        df = df * alpha + f
        f = f * alpha + poly[k]
    return f, df


@njit(**_NB)
def mgga_x_r2scan_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of r2SCAN exchange (LibXC 497) at one point (analytic derivatives)."""
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _r2scan_variables(rho, sigma, tau)
    f, df = _r2scan_switch(alpha, _R2SCAN_X_SWITCH, _R2SCAN_X_POLY)
    k1 = _R2SCAN_X_K1
    h0 = _R2SCAN_X_H0

    p2 = p * p / _R2SCAN_DP4
    c2 = _R2SCAN_X_C2 * math.exp(-p2)
    y = (c2 + _R2SCAN_X_MU) * p
    h1 = 1.0 + k1 * y / (k1 + y)
    dh1 = (k1 / (k1 + y)) ** 2 * (c2 * (1.0 - 2.0 * p2) + _R2SCAN_X_MU)

    q = p ** -0.25
    ex = math.exp(-_R2SCAN_X_A1 * q)
    g = 1.0 - ex
    dg = -0.25 * _R2SCAN_X_A1 * ex * q / p if ex > 0.0 else 0.0

    h = h1 + f * (h0 - h1)
    dF_dp = (1.0 - f) * dh1 * g + h * dg
    dF_dalpha = df * (h0 - h1) * g
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return _potentials(rho, sigma, tau, cx * h * g,
                       cx * (h * g / (3.0 * r) + dF_dp * dp_drho + dF_dalpha * dalpha_drho),
                       cx * (dF_dp * dp_dsigma + dF_dalpha * dalpha_dsigma),
                       cx * dF_dalpha * dalpha_dtau)


@njit(**_NB)
def mgga_c_r2scan_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of r2SCAN correlation (498) at one point (analytic derivatives)."""
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _r2scan_variables(rho, sigma, tau)
    f, df = _r2scan_switch(alpha, _R2SCAN_C_SWITCH, _R2SCAN_C_POLY)
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    srs = math.sqrt(rs)
    gamma = PBE_GAMMA

    # e(rs) of PW92 and its first two derivatives
    e, de = _pw92(rs, PW92_UNPOLARIZED)
    d2e = _pw92_second_derivative(rs, PW92_UNPOLARIZED)

    # e0(rs) and its first two derivatives, and eps0
    b1c, b2c, b3c, chi = _R2SCAN_C_LOW
    d = 1.0 + b2c * srs + b3c * rs
    dd = 0.5 * b2c / srs + b3c
    d2d = -0.25 * b2c / (rs * srs)
    e0 = -b1c / d
    de0 = b1c * dd / (d * d)
    d2e0 = b1c * (d2d - 2.0 * dd * dd / d) / (d * d)
    w0 = math.expm1(-e0 / b1c)
    g0 = (1.0 + 4.0 * chi * p) ** -0.25
    n0 = 1.0 + w0 * (1.0 - g0)
    eps0 = e0 + b1c * math.log(n0)
    deps0_drs = de0 - (w0 + 1.0) * de0 * (1.0 - g0) / n0
    deps0_dp = b1c * w0 * chi * g0 / ((1.0 + 4.0 * chi * p) * n0)

    # eps1: y = yp p and dy = dyp p exp(-p^2 / dp2^4)
    w1 = math.expm1(-e / gamma)
    dw1 = -(w1 + 1.0) * de / gamma
    beta = PBE_BETA * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    yp = beta * 0.25 * np.pi * (2.25 * np.pi) ** (1.0 / 3.0) / (gamma * w1 * rs)
    dyp_y = yp * (0.1 / (1.0 + 0.1 * rs) - 0.1778 / (1.0 + 0.1778 * rs) - dw1 / w1 - 1.0 / rs)
    cdy = _R2SCAN_C_DF2 / (27.0 * gamma)
    dyp = cdy * (20.0 * rs * (de0 - de) - 45.0 * _R2SCAN_ETA * (e0 - e)) / w1
    ddyp = (cdy * ((20.0 - 45.0 * _R2SCAN_ETA) * (de0 - de) + 20.0 * rs * (d2e0 - d2e)) - dyp * dw1) / w1
    p2 = p * p / _R2SCAN_DP4
    damp = math.exp(-p2)
    u = 1.0 + 4.0 * p * (yp - dyp * damp)
    g1 = u ** -0.25
    n1 = 1.0 + w1 * (1.0 - g1)
    dg1 = w1 * g1 / u
    eps1 = e + gamma * math.log(n1)
    deps1_drs = de + gamma * (dw1 * (1.0 - g1) + dg1 * p * (dyp_y - ddyp * damp)) / n1
    deps1_dp = gamma * dg1 * (yp - dyp * damp * (1.0 - 2.0 * p2)) / n1

    deps_drs = deps1_drs + f * (deps0_drs - deps1_drs)
    deps_dp = deps1_dp + f * (deps0_dp - deps1_dp)
    deps_dalpha = df * (eps0 - eps1)
    return _potentials(rho, sigma, tau, eps1 + f * (eps0 - eps1),
                       -deps_drs * rs / (3.0 * r) + deps_dp * dp_drho + deps_dalpha * dalpha_drho,
                       deps_dp * dp_dsigma + deps_dalpha * dalpha_dsigma,
                       deps_dalpha * dalpha_dtau)


@njit(**_NB)
def mgga_x_task_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of TASK exchange (707) at one point (analytic derivatives)."""
    rho_c = max(rho, 1e-12)
    sigma_c = max(sigma, 1e-30)
    tau_c = max(tau, 1e-14)

    pi = np.pi
    kf2 = (3.0 * pi * pi) ** (2.0 / 3.0)
    cx = -0.75 * (3.0 / pi) ** (1.0 / 3.0)
    h0 = _TASK_H0X
    a0, a1, a2 = _TASK_ANU
    b0, b1, b2, b3, b4 = _TASK_BNU

    rho13 = _cbrt(rho_c)
    p = sigma_c / (4.0 * kf2 * rho13 ** 8)
    tau_unif = 0.3 * kf2 * rho13 ** 5

    q = p ** -0.25
    ex = math.exp(-_TASK_C * q)
    g = 1.0 - ex
    dg = -0.25 * _TASK_C * ex * q / p if ex > 0.0 else 0.0
    gd1 = g ** (_TASK_D - 1.0)
    gd = gd1 * g

    y = (p - 1.0) / (p + 1.0)
    h1 = a0 + a1 * y + a2 * (2.0 * y * y - 1.0)
    dh1 = (a1 + 4.0 * a2 * y) * 2.0 / ((p + 1.0) * (p + 1.0))

    z = 1.0 - sigma_c / (8.0 * rho_c * tau_c)
    above = z > 1e-10
    alpha = tau_c * (z if above else 1e-10) / tau_unif
    x = (alpha - 1.0) / (alpha + 1.0)
    x2 = x * x
    f = b0 + b1 * x + b2 * (2.0 * x2 - 1.0) + b3 * (4.0 * x2 - 3.0) * x + b4 * (8.0 * x2 * x2 - 8.0 * x2 + 1.0)
    df = (b1 + 4.0 * b2 * x + b3 * (12.0 * x2 - 3.0) + b4 * (32.0 * x2 - 16.0) * x) * 2.0 / (
        (alpha + 1.0) * (alpha + 1.0))

    F = h0 * g + (1.0 - f) * (h1 - h0) * gd
    dF_dp = h0 * dg + (1.0 - f) * (dh1 * gd + (h1 - h0) * _TASK_D * gd1 * dg)
    dF_dalpha = -df * (h1 - h0) * gd

    dp_drho = -8.0 / 3.0 * p / rho_c
    dp_dsigma = p / sigma_c
    if above:
        dalpha_drho = sigma_c / (8.0 * rho_c * rho_c * tau_unif) - 5.0 / 3.0 * alpha / rho_c
        dalpha_dsigma = -1.0 / (8.0 * rho_c * tau_unif)
        dalpha_dtau = 1.0 / tau_unif
    else:
        dalpha_drho = -5.0 / 3.0 * alpha / rho_c
        dalpha_dsigma = 0.0
        dalpha_dtau = 1e-10 / tau_unif

    return _potentials(rho, sigma, tau, cx * rho13 * F,
                       cx * rho13 * (F / (3.0 * rho_c) + dF_dp * dp_drho + dF_dalpha * dalpha_drho),
                       cx * rho13 * (dF_dp * dp_dsigma + dF_dalpha * dalpha_dsigma),
                       cx * rho13 * dF_dalpha * dalpha_dtau)


# ---------------------------------------------------------------------------------------
# TPSS (mgga_x_tpss.py, mgga_c_tpss.py)
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def mgga_x_tpss_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of TPSS exchange (202) at one point (analytic derivatives)."""
    b, c, e, kappa, mu = _TPSS_X_PARAMS
    r = max(rho, 1e-12)
    s = max(sigma, 1e-30)
    t = max(tau, 1e-14)

    kf2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    rho13 = _cbrt(r)
    dp_dsigma = 1.0 / (4.0 * kf2 * rho13 ** 8)
    p = s * dp_dsigma
    tau_w = s / (8.0 * r)
    tau_unif = 0.3 * kf2 * rho13 ** 5
    inside = tau_w < t
    z = tau_w / t if inside else 1.0
    alpha = (t - tau_w) / tau_unif if inside else 0.0

    # num(p, z, alpha)
    mu_ge = 10.0 / 81.0
    c_qq = 146.0 / 2025.0
    c_q = 73.0 / 405.0
    sqe = math.sqrt(e)
    z2 = z * z
    z21 = 1.0 + z2
    d = 1.0 + b * alpha * (alpha - 1.0)
    sqd = math.sqrt(d)
    qb = 0.45 * (alpha - 1.0) / sqd + 2.0 / 3.0 * p
    dqb_dalpha = 0.45 * (1.0 + 0.5 * b * (alpha - 1.0)) / (d * sqd)
    root = math.sqrt(0.5 * (0.36 * z2 + p * p))
    num = ((mu_ge + c * z2 / (z21 * z21)) * p + (c_qq * qb - c_q * root) * qb
           + mu_ge * mu_ge * p * p / kappa + 0.72 * sqe * mu_ge * z2 + e * mu * p * p * p)
    dnum_dp = (mu_ge + c * z2 / (z21 * z21) + 2.0 / 3.0 * (2.0 * c_qq * qb - c_q * root) - 0.5 * c_q * qb * p / root
               + 2.0 * mu_ge * mu_ge * p / kappa + 3.0 * e * mu * p * p)
    dnum_dz = z * (2.0 * c * p * (1.0 - z2) / (z21 * z21 * z21) - 0.18 * c_q * qb / root + 1.44 * sqe * mu_ge)
    dnum_dalpha = (2.0 * c_qq * qb - c_q * root) * dqb_dalpha

    # F(x)
    den = 1.0 + sqe * p
    x = num / (den * den)
    u = 1.0 / (1.0 + x / kappa)
    F = 1.0 + kappa - kappa * u
    dF = u * u / (den * den)
    dF_dp = dF * (dnum_dp - 2.0 * sqe * num / den)
    dF_dz = dF * dnum_dz if inside else 0.0
    dF_dalpha = dF * dnum_dalpha if inside else 0.0

    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return _potentials(rho, sigma, tau, cx * F,
                       cx * (F / 3.0 - 8.0 / 3.0 * p * dF_dp - z * dF_dz
                             + (tau_w / tau_unif - 5.0 / 3.0 * alpha) * dF_dalpha) / r,
                       cx * (dF_dp * dp_dsigma + (dF_dz / t - dF_dalpha / tau_unif) / (8.0 * r)),
                       cx * (dF_dalpha / tau_unif - z * dF_dz / t))


@njit(**_NBI)
def _pbe_c(rho, sigma, params, phi):
    rho13 = _cbrt(rho)
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    e, de = _pw92(rs, params)
    phi3 = phi * phi * phi
    dt2_dsigma = np.pi / (16.0 * phi * phi * (3.0 * np.pi * np.pi) ** (1.0 / 3.0) * rho13 * rho * rho)
    t2 = sigma * dt2_dsigma
    w = math.expm1(-e / (PBE_GAMMA * phi3))
    A = PBE_BETA / (PBE_GAMMA * w)
    y = A * t2
    q = 1.0 + y + y * y
    h = 1.0 + PBE_BETA / PBE_GAMMA * t2 * (1.0 + y) / q
    pre = PBE_BETA * phi3 / (h * q * q)
    dH_dt2 = pre * (1.0 + 2.0 * y)
    dH_dA = -pre * t2 * t2 * y * (2.0 + y)
    dA_de = A * A * (w + 1.0) / (PBE_BETA * phi3)
    eps = e + PBE_GAMMA * phi3 * math.log(h)
    deps_drho = -((1.0 + dH_dA * dA_de) * de * rs + 7.0 * dH_dt2 * t2) / (3.0 * rho)
    return eps, deps_drho, dH_dt2 * dt2_dsigma


@njit(**_NB)
def mgga_c_tpss_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of TPSS correlation (231) at one point (analytic derivatives)."""
    c = 0.53
    d = 2.8
    r = max(rho, 1e-12)
    s = max(sigma, 1e-30)
    t = max(tau, 1e-14)
    z = s / (8.0 * r * t)
    inside = z < 1.0
    if not inside:
        z = 1.0
    z2 = z * z

    e0, e0_rho, e0_sigma = _pbe_c(r, s, PW92_UNPOLARIZED, 1.0)
    e1, e1_rho, e1_sigma = _pbe_c(0.5 * r, 0.25 * s, PW92_POLARIZED, 2.0 ** (-1.0 / 3.0))
    if e1 > e0:
        e1_rho = 0.5 * e1_rho
        e1_sigma = 0.25 * e1_sigma
    else:
        e1 = e0
        e1_rho = e0_rho
        e1_sigma = e0_sigma

    P = e0 * (1.0 + c * z2) - (1.0 + c) * z2 * e1
    deps_dP = 1.0 + 2.0 * d * P * z2 * z
    deps_dz = deps_dP * 2.0 * z * (c * e0 - (1.0 + c) * e1) + 3.0 * d * P * P * z2 if inside else 0.0
    return _potentials(rho, sigma, tau, P * (1.0 + d * P * z2 * z),
                       deps_dP * (e0_rho * (1.0 + c * z2) - (1.0 + c) * z2 * e1_rho) - deps_dz * z / r,
                       deps_dP * (e0_sigma * (1.0 + c * z2) - (1.0 + c) * z2 * e1_sigma) + deps_dz / (8.0 * r * t),
                       -deps_dz * z / t)


# ---------------------------------------------------------------------------------------
# M06-L (mgga_m06_l.py)
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def _m06_l_kinetic(x, y, alpha, d):
    d0, d1, d2, d3, d4, d5 = d
    v = 1.0 / (1.0 + alpha * (x + y))
    a1 = d1 * x + d2 * y
    a2 = d3 * x * x + d4 * x * y + d5 * y * y
    du = -alpha * v * v * (d0 + v * (2.0 * a1 + 3.0 * v * a2))
    h = v * (d0 + v * (a1 + v * a2))
    dh_dx = du + v * v * (d1 + v * (2.0 * d3 * x + d4 * y))
    dh_dy = du + v * v * (d2 + v * (d4 * x + 2.0 * d5 * y))
    return h, dh_dx, dh_dy


@njit(**_NBI)
def _m06_l_series(x, gamma, c):
    v = 1.0 / (1.0 + gamma * x)
    y = gamma * x * v
    g = c[0] + y * (c[1] + y * (c[2] + y * (c[3] + y * c[4])))
    dg = c[1] + y * (2.0 * c[2] + y * (3.0 * c[3] + y * 4.0 * c[4]))
    return g, dg * gamma * v * v


@njit(**_NB)
def mgga_x_m06_l_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of M06-L exchange (203) at one point (analytic derivatives)."""
    r = max(rho, 1e-12)
    s = max(sigma, 1e-30)
    t = max(tau, 1e-14)
    rho13 = _cbrt(r)
    dx_dsigma = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x = s * dx_dsigma
    dy_dtau = 2.0 * 2.0 ** (2.0 / 3.0) / rho13 ** 5
    y2 = t * dy_dtau

    cpbe = 0.0091464571985215458336 * 6.0 ** (1.0 / 3.0) / (np.pi * np.pi) ** (2.0 / 3.0)
    v = 1.0 / (0.804 + cpbe * x)
    F = 1.804 - 0.646416 * v
    dF = 0.646416 * cpbe * v * v
    v = 1.0 / (_M06L_CF2 + y2)
    w = (_M06L_CF2 - y2) * v
    f = _M06L_X_A[11]
    df = 0.0
    for k in range(10, -1, -1):
        df = df * w + f
        f = f * w + _M06L_X_A[k]
    h, dh_dx, dh_dy = _m06_l_kinetic(x, y2 - _M06L_CF2, 0.00186726, _M06L_X_D)

    G = F * f + h
    dG_dx = dF * f + dh_dx
    dG_dy = -2.0 * _M06L_CF2 * v * v * F * df + dh_dy
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return _potentials(rho, sigma, tau, cx * G,
                       cx * (G - 8.0 * x * dG_dx - 5.0 * y2 * dG_dy) / (3.0 * r),
                       cx * dG_dx * dx_dsigma,
                       cx * dG_dy * dy_dtau)


@njit(**_NB)
def mgga_c_m06_l_point(rho, sigma, tau):
    """eps, vrho, vsigma, vtau of M06-L correlation (233) at one point (analytic derivatives)."""
    r = max(rho, 1e-12)
    s = max(sigma, 1e-30)
    t = max(tau, 1e-14)
    rho13 = _cbrt(r)
    dx_dsigma = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x = s * dx_dsigma
    dy_dtau = 2.0 * 2.0 ** (2.0 / 3.0) / rho13 ** 5
    y2 = t * dy_dtau
    y = y2 - _M06L_CF2

    # 2 e_ss and e_ab, and rho times their derivatives
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    rs_ss = 2.0 ** (1.0 / 3.0) * rs
    e_ss, de_ss = _pw92(rs_ss, PW92_POLARIZED)
    e_ab, de_ab = _pw92(rs, PW92_UNPOLARIZED)
    de_ss = -de_ss * rs_ss / 3.0
    de_ab = -de_ab * rs / 3.0 - de_ss
    e_ab = e_ab - e_ss

    k = (1e10 * y2) ** 2
    ek = math.exp(-k)
    q = 1.0 - ek
    g, dg = _m06_l_series(x, 0.06, _M06L_C_CSS)
    h, dh_dx, dh_dy = _m06_l_kinetic(x, y, 0.00515088, _M06L_C_DSS)
    S = g * q + h
    dS_dx = dg * q + dh_dx
    dS_dy = 2.0 * g * ek * k / y2 + dh_dy
    dD_dsigma = -1.0 / (8.0 * r * t)
    D = 1.0 + s * dD_dsigma

    g, dg = _m06_l_series(2.0 * x, 0.0031, _M06L_C_CAB)
    h, dh_dx, dh_dy = _m06_l_kinetic(2.0 * x, 2.0 * y, 0.00304966, _M06L_C_DAB)
    O = g + h
    deps_dx = e_ss * D * dS_dx + 2.0 * e_ab * (dg + dh_dx)
    deps_dy = e_ss * D * dS_dy + 2.0 * e_ab * dh_dy
    return _potentials(rho, sigma, tau, e_ss * S * D + e_ab * O,
                       (de_ss * S * D + de_ab * O + e_ss * S * (1.0 - D)
                        - 8.0 / 3.0 * x * deps_dx - 5.0 / 3.0 * y2 * deps_dy) / r,
                       deps_dx * dx_dsigma + e_ss * S * dD_dsigma,
                       deps_dy * dy_dtau + e_ss * S * (1.0 - D) / t)


# ---------------------------------------------------------------------------------------
# PW91 correlation (gga_c_pw91.py): complex-step derivatives
# ---------------------------------------------------------------------------------------
@njit(**_NB)
def _gga_c_pw91_energy_density(rho, sigma):
    """LibXC-equivalent unpolarized PW91 correlation energy density."""
    sigma = np.asarray(sigma)

    third = 1.0 / 3.0
    cbrt2 = 2.0**third
    cbrt3 = 3.0**third
    cbrt4 = 4.0**third
    cbrt9 = 9.0**third
    invpi = 1.0 / np.pi

    t3 = invpi**third
    t4 = cbrt3 * t3
    t6 = cbrt4 * cbrt4
    t7 = rho**third
    t10 = t4 * t6 / t7
    t12 = 1.0 + 0.053425 * t10
    t13 = np.sqrt(t10)
    t16 = t10**1.5
    t18 = cbrt3 * cbrt3
    t19 = t3 * t3
    t20 = t18 * t19
    t21 = t7 * t7
    t24 = t20 * cbrt4 / t21
    t26 = 3.79785 * t13 + 0.8969 * t10 + 0.204775 * t16 + 0.123235 * t24
    t29 = 1.0 + 16.081824322151104822 / t26
    t32 = 0.062182 * t12 * np.log(t29)
    ec_lda = -t32

    pi2_cbrt = (np.pi * np.pi) ** third
    pi2_cbrt2 = pi2_cbrt * pi2_cbrt
    t61 = t18 * pi2_cbrt2
    t66 = 1.0 / pi2_cbrt
    t67 = t18 * t66
    rho2 = rho * rho
    t70 = 1.0 / (t7 * rho2)
    t72 = sigma * t70 * cbrt2
    t75 = 1.0 / t3
    t76 = t75 * cbrt4
    t77 = t18 * t76
    t83 = 1.0 / pi2_cbrt2
    t87 = np.exp(-128.97460341341234505 * ec_lda * cbrt3 * t83)
    t88 = t87 - 1.0
    t89 = 1.0 / t88
    t90 = t66 * t89
    sigma2 = sigma * sigma
    rho4 = rho2 * rho2
    t94 = 1.0 / (t21 * rho4)
    t95 = sigma2 * t94
    t97 = cbrt2 * cbrt2
    t101 = 1.0 / t19
    t102 = t101 * t6
    t103 = t97 * t102
    t106 = t72 * t77 / 96.0 + 0.0027166129655589868296 * t90 * t95 * t103
    t107 = cbrt3 * t66
    t109 = t107 * t89 * sigma
    t110 = t70 * cbrt2
    t112 = t75 * cbrt4
    t116 = t18 * t83
    t118 = 1.0 / (t88 * t88)
    t120 = t116 * t118 * sigma2
    t121 = t94 * t97
    t123 = t101 * t6
    t124 = t121 * t123
    t127 = (
        1.0
        + 0.086931614897887578546 * t109 * t110 * t112
        + 0.0075571056687546295931 * t120 * t124
    )
    t132 = 1.0 + 2.7818116767324025134 * t67 * t106 / t127
    h0 = 0.0025844881434903430496 * t61 * np.log(t132)

    t137 = invpi * pi2_cbrt
    t140 = 2.568 + 5.8165 * t10 + 0.00184725 * t24
    t143 = 1000.0 + 2180.75 * t10 + 118.0 * t24
    t146 = t140 / t143 - 0.0018535714285714285714
    t149 = t137 * t146 * sigma
    t152 = cbrt9 * cbrt9
    t156 = 1.0 / (t21 * rho2)
    t158 = sigma * cbrt2
    t162 = np.exp(-25.0 / 18.0 * invpi * cbrt4 * t152 * t3 * t156 * t158)
    h1 = t149 * (t110 * t76 * t162) / 2.0

    return ec_lda + h0 + h1


@njit(**_NB)
def gga_c_pw91_point(rho, sigma):
    """ec, vrho, vsigma of PW91 correlation (134) at one point (complex-step derivatives)."""
    rho = max(rho, _PW91_RHO_CUTOFF)
    h = _PW91_COMPLEX_STEP
    ec = _gga_c_pw91_energy_density(rho, sigma)
    vrho = ((rho + 1j * h) * _gga_c_pw91_energy_density(rho + 1j * h, sigma)).imag / h
    vsigma = (rho * _gga_c_pw91_energy_density(rho, sigma + 1j * h)).imag / h
    if not math.isfinite(ec):
        ec = 0.0
    if not math.isfinite(vrho):
        vrho = 0.0
    if not math.isfinite(vsigma):
        vsigma = 0.0
    return ec, vrho, vsigma


# The short-range B88 exchange at the omega of CAM-B3LYP and LC-BLYP, a component of these two functionals. It has no
# LibXC ID of its own (GGA_X_ITYH, 529, has another default omega), so it gets one of PyFock's (900000 + ...).
SR_B88_033 = 900529
_WB97 = WB97_SERIES[463]
_WB97X = WB97_SERIES[464]
_WB97X_D = WB97_SERIES[471]
_WB97X_D3 = WB97_SERIES[399]
_WB97X_V = WB97_SERIES[466]

POINTWISE_GGA_IDS = frozenset((134, 144, 399, 463, 464, 466, 471, SR_B88_033))
POINTWISE_IDS = POINTWISE_GGA_IDS | frozenset((202, 203, 231, 233, 254, 263, 267, 497, 498, 531, 707))
"""LibXC IDs of the functionals this module evaluates."""


@njit(**_NB)
def _pointwise_mgga(fid, r, s, t):
    if fid == 497:
        return mgga_x_r2scan_point(r, s, t)
    if fid == 498:
        return mgga_c_r2scan_point(r, s, t)
    if fid == 531:
        return mgga_xc_wb97m_v_point(r, s, t)
    if fid == 254:
        return mgga_xc_b97m_v_point(r, s, t)
    if fid == 263:
        return mgga_x_scan_point(r, s, t)
    if fid == 267:
        return mgga_c_scan_point(r, s, t)
    if fid == 202:
        return mgga_x_tpss_point(r, s, t)
    if fid == 231:
        return mgga_c_tpss_point(r, s, t)
    if fid == 203:
        return mgga_x_m06_l_point(r, s, t)
    if fid == 233:
        return mgga_c_m06_l_point(r, s, t)
    if fid == 707:
        return mgga_x_task_point(r, s, t)
    return 0.0, 0.0, 0.0, 0.0


@njit(**_NB)
def _pointwise_gga(fid, r, s):
    if fid == 134:
        return gga_c_pw91_point(r, s)
    if fid == 144:
        return gga_x_rpw86_point(r, s)
    if fid == SR_B88_033:
        return gga_x_sr_b88_point(r, s, 0.33)
    if fid == 463:
        return gga_xc_wb97_point(r, s, _WB97)
    if fid == 464:
        return gga_xc_wb97_point(r, s, _WB97X)
    if fid == 466:
        return gga_xc_wb97_point(r, s, _WB97X_V)
    if fid == 471:
        return gga_xc_wb97_point(r, s, _WB97X_D)
    if fid == 399:
        return gga_xc_wb97_point(r, s, _WB97X_D3)
    return 0.0, 0.0, 0.0


@njit(**_NB)
def eval_pointwise_mgga(fid, c, rho, sigma, tau, e, vrho, vsigma, vtau):
    """Add ``c`` times the meta-GGA ``fid`` (one of ``POINTWISE_IDS``) at every point."""
    for i in range(rho.shape[0]):
        a, b, d, f = _pointwise_mgga(fid, rho[i], sigma[i], tau[i])
        e[i] += c * a
        vrho[i] += c * b
        vsigma[i] += c * d
        vtau[i] += c * f


@njit(**_NB)
def eval_pointwise_gga(fid, c, rho, sigma, e, vrho, vsigma):
    """Add ``c`` times the GGA ``fid`` (one of ``POINTWISE_GGA_IDS``) at every point."""
    for i in range(rho.shape[0]):
        a, b, d = _pointwise_gga(fid, rho[i], sigma[i])
        e[i] += c * a
        vrho[i] += c * b
        vsigma[i] += c * d


def eval_pointwise_arrays(fid, rho, sigma, tau=None):
    """Energy per particle and derivatives of the functional ``fid`` for NumPy arrays: ``(e, vrho, vsigma)`` of a GGA
    and ``(e, vrho, vsigma, vtau)`` of a meta-GGA."""
    rho = np.ascontiguousarray(rho, dtype=np.float64).ravel()
    sigma = np.ascontiguousarray(sigma, dtype=np.float64).ravel()
    if fid in POINTWISE_GGA_IDS:
        out = tuple(np.zeros(rho.shape[0]) for _ in range(3))
        eval_pointwise_gga(fid, 1.0, rho, sigma, *out)
    else:
        out = tuple(np.zeros(rho.shape[0]) for _ in range(4))
        eval_pointwise_mgga(fid, 1.0, rho, sigma, np.ascontiguousarray(tau, dtype=np.float64).ravel(), *out)
    return out
