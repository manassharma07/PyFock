try:
    import cupy as cp
except Exception:
    cp = None
import numpy as np

from .mgga_helpers import PBE_BETA, PBE_GAMMA, PW92_UNPOLARIZED, potentials, pw92, pw92_second_derivative


# r2SCAN (Furness, Kaplan, Ning, Perdew and Sun, J. Phys. Chem. Lett. 11, 8208 (2020))
_R2SCAN_ETA = 0.001
_R2SCAN_DP4 = 0.361 ** 4
# the switching functions f(alpha) of exchange and correlation: (c1, c2, d) and the polynomial of 0 < alpha <= 2.5
_R2SCAN_X_SWITCH = (0.667, 0.8, 1.24)
_R2SCAN_X_POLY = (1.0, -0.667, -0.4445555, -0.663086601049, 1.45129704449, -0.887998041597, 0.234528941479,
                  -0.023185843322)
_R2SCAN_C_SWITCH = (0.64, 1.5, 0.7)
_R2SCAN_C_POLY = (1.0, -0.64, -0.4352, -1.535685604549, 3.061560252175, -1.915710236206, 0.516884468372,
                  -0.051848879792)
# exchange: k1, h0, a1, mu and the coefficient of p exp(-p^2 / dp2^4)
_R2SCAN_X_K1 = 0.065
_R2SCAN_X_H0 = 1.174
_R2SCAN_X_A1 = 4.9479
_R2SCAN_X_MU = 10.0 / 81.0
_R2SCAN_X_C2 = -0.162742215233874 * (20.0 / 27.0 + 5.0 * _R2SCAN_ETA / 3.0)
# correlation: the single-orbital limit (b1, b2, b3, chi_inf) and the slope of the polynomial above at alpha = 1
_R2SCAN_C_LOW = (0.0285764, 0.0889, 0.125541, 0.12802585262625815)
_R2SCAN_C_DF2 = sum(k * c for k, c in enumerate(_R2SCAN_C_POLY))

# TASK (Aschebrock and Kuemmel, Phys. Rev. Research 1, 033082 (2019))
_TASK_C = 4.9479
_TASK_D = 10.0
_TASK_H0X = 1.174
_TASK_ANU = (0.938719, -0.076371, -0.0150899)
_TASK_BNU = (-0.628591, -2.10315, -0.5, 0.103153, 0.128591)


def _r2scan_variables(rho, sigma, tau, xp):
    """rho and rho^(1/3) above the cut-off, and p = s^2 and the regularized alpha of r2SCAN with their derivatives.

    alpha = (tau - tau_W) / (tau_unif + eta tau_W), p = sigma / (4 (3 pi^2)^(2/3) rho^(8/3)).
    """
    rho = xp.maximum(rho, 1e-12)
    sigma = xp.maximum(sigma, 1e-30)
    tau = xp.maximum(tau, 1e-14)
    kf2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    rho13 = rho ** (1.0 / 3.0)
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


def _r2scan_switch(alpha, params, poly, xp):
    """f(alpha) and df/dalpha: exp(-c1 a / (1 - a)) below 0, a polynomial up to 2.5, -d exp(c2 / (1 - a)) above."""
    c1, c2, d = params
    below = alpha <= 0.0
    above = alpha > 2.5
    a_low = xp.where(below, alpha, 0.0)
    u_low = 1.0 / (1.0 - a_low)
    f_low = xp.exp(-c1 * a_low * u_low)
    u_high = 1.0 / (1.0 - xp.where(above, alpha, 3.0))
    f_high = -d * xp.exp(c2 * u_high)
    a_mid = xp.where(below | above, 0.0, alpha)
    f_mid = poly[7] + 0.0 * a_mid
    df_mid = 0.0 * a_mid
    for k in range(6, -1, -1):
        df_mid = df_mid * a_mid + f_mid
        f_mid = f_mid * a_mid + poly[k]
    f = xp.where(below, f_low, xp.where(above, f_high, f_mid))
    df = xp.where(below, -c1 * u_low * u_low * f_low, xp.where(above, c2 * u_high * u_high * f_high, df_mid))
    return f, df


def _r2scan_x(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of r2SCAN exchange (LibXC 497) with analytic derivatives.

    eps = -(3/4) (3/pi)^(1/3) rho^(1/3) [h1(p) + f(alpha) (h0 - h1(p))] g(p), with
    h1 = 1 + k1 y / (k1 + y), y = (c2 exp(-p^2 / dp2^4) + mu) p and g = 1 - exp(-a1 p^(-1/4)).

    The potentials are the exact derivatives of rho * eps, which the analytical nuclear gradient relies on
    (docs/developers/xc_algo3.md, section 4.1).
    """
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _r2scan_variables(
        rho, sigma, tau, xp)
    f, df = _r2scan_switch(alpha, _R2SCAN_X_SWITCH, _R2SCAN_X_POLY, xp)
    k1 = _R2SCAN_X_K1
    h0 = _R2SCAN_X_H0

    p2 = p * p / _R2SCAN_DP4
    c2 = _R2SCAN_X_C2 * xp.exp(-p2)
    y = (c2 + _R2SCAN_X_MU) * p
    h1 = 1.0 + k1 * y / (k1 + y)
    dh1 = (k1 / (k1 + y)) ** 2 * (c2 * (1.0 - 2.0 * p2) + _R2SCAN_X_MU)

    q = p ** -0.25
    ex = xp.exp(-_R2SCAN_X_A1 * q)
    g = 1.0 - ex
    dg = xp.where(ex > 0.0, -0.25 * _R2SCAN_X_A1 * ex * q / p, 0.0)

    h = h1 + f * (h0 - h1)
    dF_dp = (1.0 - f) * dh1 * g + h * dg
    dF_dalpha = df * (h0 - h1) * g
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return potentials(rho, sigma, tau, cx * h * g,
                      cx * (h * g / (3.0 * r) + dF_dp * dp_drho + dF_dalpha * dalpha_drho),
                      cx * (dF_dp * dp_dsigma + dF_dalpha * dalpha_dsigma),
                      cx * dF_dalpha * dalpha_dtau, xp)


def _r2scan_c(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of r2SCAN correlation (LibXC 498, zeta = 0) with analytic derivatives.

    eps = eps1 + f(alpha) (eps0 - eps1), where eps0 is the single-orbital limit (alpha = 0) and eps1 the
    slowly varying one (alpha = 1):

        eps0 = e0 + b1 ln[1 + w0 (1 - (1 + 4 chi p)^(-1/4))],     e0 = -b1 / (1 + b2 rs^(1/2) + b3 rs),
        eps1 = e + gamma ln[1 + w1 (1 - (1 + 4 (y - dy))^(-1/4))],   e = PW92 at zeta = 0,
        w0 = exp(-e0 / b1) - 1,   w1 = exp(-e / gamma) - 1,   y = beta(rs) t^2 / (gamma w1),
        dy = df2 / (27 gamma w1) [20 rs d(e0 - e)/drs - 45 eta (e0 - e)] p exp(-p^2 / dp2^4).

    Everything but alpha depends on rs and p only (t^2 is proportional to p / rs), so the derivatives are
    taken in rs, p and alpha; dy needs the second derivatives of e and e0.
    """
    r, rho13, p, dp_drho, dp_dsigma, alpha, dalpha_drho, dalpha_dsigma, dalpha_dtau = _r2scan_variables(
        rho, sigma, tau, xp)
    f, df = _r2scan_switch(alpha, _R2SCAN_C_SWITCH, _R2SCAN_C_POLY, xp)
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    srs = xp.sqrt(rs)
    gamma = PBE_GAMMA

    # e(rs) of PW92 and its first two derivatives
    e, de = pw92(rs, PW92_UNPOLARIZED, xp)
    d2e = pw92_second_derivative(rs, PW92_UNPOLARIZED, xp)

    # e0(rs) and its first two derivatives, and eps0
    b1c, b2c, b3c, chi = _R2SCAN_C_LOW
    d = 1.0 + b2c * srs + b3c * rs
    dd = 0.5 * b2c / srs + b3c
    d2d = -0.25 * b2c / (rs * srs)
    e0 = -b1c / d
    de0 = b1c * dd / (d * d)
    d2e0 = b1c * (d2d - 2.0 * dd * dd / d) / (d * d)
    w0 = xp.expm1(-e0 / b1c)
    g0 = (1.0 + 4.0 * chi * p) ** -0.25
    n0 = 1.0 + w0 * (1.0 - g0)
    eps0 = e0 + b1c * xp.log(n0)
    deps0_drs = de0 - (w0 + 1.0) * de0 * (1.0 - g0) / n0
    deps0_dp = b1c * w0 * chi * g0 / ((1.0 + 4.0 * chi * p) * n0)

    # eps1: y = yp p and dy = dyp p exp(-p^2 / dp2^4)
    w1 = xp.expm1(-e / gamma)
    dw1 = -(w1 + 1.0) * de / gamma
    beta = PBE_BETA * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    yp = beta * 0.25 * np.pi * (2.25 * np.pi) ** (1.0 / 3.0) / (gamma * w1 * rs)
    dyp_y = yp * (0.1 / (1.0 + 0.1 * rs) - 0.1778 / (1.0 + 0.1778 * rs) - dw1 / w1 - 1.0 / rs)
    cdy = _R2SCAN_C_DF2 / (27.0 * gamma)
    dyp = cdy * (20.0 * rs * (de0 - de) - 45.0 * _R2SCAN_ETA * (e0 - e)) / w1
    ddyp = (cdy * ((20.0 - 45.0 * _R2SCAN_ETA) * (de0 - de) + 20.0 * rs * (d2e0 - d2e)) - dyp * dw1) / w1
    p2 = p * p / _R2SCAN_DP4
    damp = xp.exp(-p2)
    u = 1.0 + 4.0 * p * (yp - dyp * damp)
    g1 = u ** -0.25
    n1 = 1.0 + w1 * (1.0 - g1)
    dg1 = w1 * g1 / u
    eps1 = e + gamma * xp.log(n1)
    deps1_drs = de + gamma * (dw1 * (1.0 - g1) + dg1 * p * (dyp_y - ddyp * damp)) / n1
    deps1_dp = gamma * dg1 * (yp - dyp * damp * (1.0 - 2.0 * p2)) / n1

    deps_drs = deps1_drs + f * (deps0_drs - deps1_drs)
    deps_dp = deps1_dp + f * (deps0_dp - deps1_dp)
    deps_dalpha = df * (eps0 - eps1)
    return potentials(rho, sigma, tau, eps1 + f * (eps0 - eps1),
                      -deps_drs * rs / (3.0 * r) + deps_dp * dp_drho + deps_dalpha * dalpha_drho,
                      deps_dp * dp_dsigma + deps_dalpha * dalpha_dsigma,
                      deps_dalpha * dalpha_dtau, xp)


def _task_x(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of TASK exchange (LibXC 707) with analytic derivatives.

    TASK (Aschebrock and Kuemmel, Phys. Rev. Research 1, 033082 (2019)) has the enhancement factor

        F_x(p, alpha) = h0 g(p) + (1 - f(alpha)) (h1(p) - h0) g(p)^d,
        g(p) = 1 - exp(-c p^(-1/4)),
        h1(p) = sum_n a_n T_n((p - 1) / (p + 1)),   f(alpha) = sum_n b_n T_n((alpha - 1) / (alpha + 1)),

    with T_n the Chebyshev polynomials, p = s^2 = sigma / (4 (3 pi^2)^(2/3) rho^(8/3)) and
    alpha = (tau - tau_W) / tau_unif written as (tau / tau_unif) max(1 - sigma / (8 rho tau), 1e-10).
    The energy per particle is eps = -(3/4) (3/pi)^(1/3) rho^(1/3) F_x. The potentials are the exact
    derivatives of rho * eps, which the analytical nuclear gradient relies on (docs/developers/xc_algo3.md,
    section 4.1).
    """
    rho_c = xp.maximum(rho, 1e-12)
    sigma_c = xp.maximum(sigma, 1e-30)
    tau_c = xp.maximum(tau, 1e-14)

    pi = np.pi
    kf2 = (3.0 * pi * pi) ** (2.0 / 3.0)
    cx = -0.75 * (3.0 / pi) ** (1.0 / 3.0)
    h0 = _TASK_H0X
    a0, a1, a2 = _TASK_ANU
    b0, b1, b2, b3, b4 = _TASK_BNU

    rho13 = rho_c ** (1.0 / 3.0)
    p = sigma_c / (4.0 * kf2 * rho13 ** 8)
    tau_unif = 0.3 * kf2 * rho13 ** 5

    # g(p) and dg/dp; dg vanishes with the exponential (guarded, so that it is never 0 * inf)
    q = p ** -0.25
    ex = xp.exp(-_TASK_C * q)
    g = 1.0 - ex
    dg = xp.where(ex > 0.0, -0.25 * _TASK_C * ex * q / p, 0.0)
    gd1 = g ** (_TASK_D - 1.0)
    gd = gd1 * g

    # h1(p) and dh1/dp
    y = (p - 1.0) / (p + 1.0)
    h1 = a0 + a1 * y + a2 * (2.0 * y * y - 1.0)
    dh1 = (a1 + 4.0 * a2 * y) * 2.0 / ((p + 1.0) * (p + 1.0))

    # alpha, f(alpha) and df/dalpha
    z = 1.0 - sigma_c / (8.0 * rho_c * tau_c)
    above = z > 1e-10
    alpha = tau_c * xp.where(above, z, 1e-10) / tau_unif
    x = (alpha - 1.0) / (alpha + 1.0)
    x2 = x * x
    f = b0 + b1 * x + b2 * (2.0 * x2 - 1.0) + b3 * (4.0 * x2 - 3.0) * x + b4 * (8.0 * x2 * x2 - 8.0 * x2 + 1.0)
    df = (b1 + 4.0 * b2 * x + b3 * (12.0 * x2 - 3.0) + b4 * (32.0 * x2 - 16.0) * x) * 2.0 / (
        (alpha + 1.0) * (alpha + 1.0))

    F = h0 * g + (1.0 - f) * (h1 - h0) * gd
    dF_dp = h0 * dg + (1.0 - f) * (dh1 * gd + (h1 - h0) * _TASK_D * gd1 * dg)
    dF_dalpha = -df * (h1 - h0) * gd

    # derivatives of p and alpha
    dp_drho = -8.0 / 3.0 * p / rho_c
    dp_dsigma = p / sigma_c
    dalpha_drho = xp.where(above, sigma_c / (8.0 * rho_c * rho_c * tau_unif), 0.0) - 5.0 / 3.0 * alpha / rho_c
    dalpha_dsigma = xp.where(above, -1.0 / (8.0 * rho_c * tau_unif), 0.0)
    dalpha_dtau = xp.where(above, 1.0 / tau_unif, 1e-10 / tau_unif)

    eps = cx * rho13 * F
    deps_drho = cx * (rho13 / (3.0 * rho_c) * F + rho13 * (dF_dp * dp_drho + dF_dalpha * dalpha_drho))
    deps_dsigma = cx * rho13 * (dF_dp * dp_dsigma + dF_dalpha * dalpha_dsigma)
    deps_dtau = cx * rho13 * dF_dalpha * dalpha_dtau

    return potentials(rho, sigma, tau, eps, deps_drho, deps_dsigma, deps_dtau, xp)


def mgga_x_r2scan(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _r2scan_x(rho, sigma, tau, np)


def mgga_x_r2scan_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_x_r2scan_cupy")
    return _r2scan_x(rho, sigma, tau, cp)


def mgga_c_r2scan(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _r2scan_c(rho, sigma, tau, np)


def mgga_c_r2scan_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_c_r2scan_cupy")
    return _r2scan_c(rho, sigma, tau, cp)


def mgga_x_task(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _task_x(rho, sigma, tau, np)


def mgga_x_task_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_x_task_cupy")
    return _task_x(rho, sigma, tau, cp)
