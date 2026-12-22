try:
    import cupy as cp
except Exception:
    cp = None
import numpy as np

from .mgga_helpers import PW92_POLARIZED, PW92_UNPOLARIZED, potentials, pw92


_M06L_X_A = (
    0.3987756, 0.2548219, 0.3923994, -2.103655, -6.302147, 10.97615,
    30.97273, -23.18489, -56.73480, 21.60364, 34.21814, -9.049762,
)
_M06L_X_D = (
    0.6012244, 0.004748822, -0.008635108,
    -0.000009308062, 0.00004482811, 0.0,
)

_M06L_C_CSS = (5.349466e-01, 5.396620e-01, -3.161217e+01, 5.149592e+01, -2.919613e+01)
_M06L_C_CAB = (6.042374e-01, 1.776783e+02, -2.513252e+02, 7.635173e+01, -1.255699e+01)
_M06L_C_DSS = (4.650534e-01, 1.617589e-01, 1.833657e-01, 4.692100e-04, -4.990573e-03, 0.0)
_M06L_C_DAB = (3.957626e-01, -5.614546e-01, 1.403963e-02, 9.831442e-04, -3.577176e-03, 0.0)


# 0.6 (6 pi^2)^(2/3) = 2 tau / rho^(5/3) of the uniform gas, for one spin
_M06L_CF2 = 0.6 * (6.0 * np.pi * np.pi) ** (2.0 / 3.0)


def _m06_l_kinetic(x, y, alpha, d):
    """The kinetic-energy-density expansion h(x, y) and its derivatives with respect to x and y.

    h = d0 / u + (d1 x + d2 y) / u^2 + (d3 x^2 + d4 x y + d5 y^2) / u^3 with u = 1 + alpha (x + y).
    """
    d0, d1, d2, d3, d4, d5 = d
    v = 1.0 / (1.0 + alpha * (x + y))
    a1 = d1 * x + d2 * y
    a2 = d3 * x * x + d4 * x * y + d5 * y * y
    du = -alpha * v * v * (d0 + v * (2.0 * a1 + 3.0 * v * a2))
    h = v * (d0 + v * (a1 + v * a2))
    dh_dx = du + v * v * (d1 + v * (2.0 * d3 * x + d4 * y))
    dh_dy = du + v * v * (d2 + v * (d4 * x + 2.0 * d5 * y))
    return h, dh_dx, dh_dy


def _m06_l_series(x, gamma, c):
    """The gradient expansion sum_n c_n y^n, y = gamma x / (1 + gamma x), and its derivative with respect to x."""
    v = 1.0 / (1.0 + gamma * x)
    y = gamma * x * v
    g = c[0] + y * (c[1] + y * (c[2] + y * (c[3] + y * c[4])))
    dg = c[1] + y * (2.0 * c[2] + y * (3.0 * c[3] + y * 4.0 * c[4]))
    return g, dg * gamma * v * v


def _m06_l_x(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of M06-L exchange (LibXC 203) with analytic derivatives.

    Zhao and Truhlar, J. Chem. Phys. 125, 194101 (2006): eps = -(3/4) (3/pi)^(1/3) rho^(1/3) [F(x) f(w) + h(x, y)]
    in the variables of one spin, x = |grad rho_s|^2 / rho_s^(8/3) and y = 2 tau_s / rho_s^(5/3) - 0.6 (6 pi^2)^(2/3),
    with the PBE enhancement factor F and the polynomial f of w = (t - y') / (t + y').
    """
    r = xp.maximum(rho, 1e-12)
    s = xp.maximum(sigma, 1e-30)
    t = xp.maximum(tau, 1e-14)
    rho13 = r ** (1.0 / 3.0)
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
    return potentials(rho, sigma, tau, cx * G,
                      cx * (G - 8.0 * x * dG_dx - 5.0 * y2 * dG_dy) / (3.0 * r),
                      cx * dG_dx * dx_dsigma,
                      cx * dG_dy * dy_dtau, xp)


def _m06_l_c(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of M06-L correlation (LibXC 233, zeta = 0) with analytic derivatives.

    Zhao and Truhlar, J. Chem. Phys. 125, 194101 (2006): with x and y as in the exchange,
    eps = 2 e_ss [g_ss(x) q + h_ss(x, y)] D + e_ab [g_ab(2 x) + h_ab(2 x, 2 y)], where e_ss and e_ab are the PW92
    energies of the parallel and the opposite spins, D = 1 - sigma / (8 rho tau) removes the self-interaction,
    and q = 1 - exp(-K), K = (y2 / 1e-10)^2, switches g_ss off for a vanishing tau.
    """
    r = xp.maximum(rho, 1e-12)
    s = xp.maximum(sigma, 1e-30)
    t = xp.maximum(tau, 1e-14)
    rho13 = r ** (1.0 / 3.0)
    dx_dsigma = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x = s * dx_dsigma
    dy_dtau = 2.0 * 2.0 ** (2.0 / 3.0) / rho13 ** 5
    y2 = t * dy_dtau
    y = y2 - _M06L_CF2

    # 2 e_ss and e_ab, and rho times their derivatives
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    rs_ss = 2.0 ** (1.0 / 3.0) * rs
    e_ss, de_ss = pw92(rs_ss, PW92_POLARIZED, xp)
    e_ab, de_ab = pw92(rs, PW92_UNPOLARIZED, xp)
    de_ss = -de_ss * rs_ss / 3.0
    de_ab = -de_ab * rs / 3.0 - de_ss
    e_ab = e_ab - e_ss

    k = (1e10 * y2) ** 2
    ek = xp.exp(-k)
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
    return potentials(rho, sigma, tau, e_ss * S * D + e_ab * O,
                      (de_ss * S * D + de_ab * O + e_ss * S * (1.0 - D)
                       - 8.0 / 3.0 * x * deps_dx - 5.0 / 3.0 * y2 * deps_dy) / r,
                      deps_dx * dx_dsigma + e_ss * S * dD_dsigma,
                      deps_dy * dy_dtau + e_ss * S * (1.0 - D) / t, xp)


def mgga_x_m06_l(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _m06_l_x(rho, sigma, tau, np)


def mgga_x_m06_l_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_x_m06_l_cupy")
    return _m06_l_x(rho, sigma, tau, cp)


def mgga_c_m06_l(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _m06_l_c(rho, sigma, tau, np)


def mgga_c_m06_l_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_c_m06_l_cupy")
    return _m06_l_c(rho, sigma, tau, cp)
