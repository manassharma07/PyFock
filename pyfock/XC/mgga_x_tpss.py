try:
    import cupy as cp
except Exception:
    cp = None
import numpy as np

from .mgga_helpers import potentials

# b, c, e, kappa, mu
_TPSS_X_PARAMS = (0.40, 1.59096, 1.537, 0.804, 0.21951)


def _tpss_x(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of TPSS exchange (LibXC 202) with analytic derivatives.

    Tao, Perdew, Staroverov and Scuseria, Phys. Rev. Lett. 91, 146401 (2003):
    eps = -(3/4) (3/pi)^(1/3) rho^(1/3) [1 + kappa - kappa / (1 + x / kappa)] with x = num / (1 + sqrt(e) p)^2,
    a function of p = s^2, z = tau_W / tau and alpha = (tau - tau_W) / tau_unif. Where tau < tau_W, z = 1 and
    alpha = 0.
    """
    b, c, e, kappa, mu = _TPSS_X_PARAMS
    r = xp.maximum(rho, 1e-12)
    s = xp.maximum(sigma, 1e-30)
    t = xp.maximum(tau, 1e-14)

    kf2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    rho13 = r ** (1.0 / 3.0)
    dp_dsigma = 1.0 / (4.0 * kf2 * rho13 ** 8)
    p = s * dp_dsigma
    tau_w = s / (8.0 * r)
    tau_unif = 0.3 * kf2 * rho13 ** 5
    inside = tau_w < t
    z = xp.where(inside, tau_w / t, 1.0)
    alpha = xp.where(inside, (t - tau_w) / tau_unif, 0.0)

    # num(p, z, alpha)
    mu_ge = 10.0 / 81.0
    c_qq = 146.0 / 2025.0
    c_q = 73.0 / 405.0
    sqe = e ** 0.5
    z2 = z * z
    z21 = 1.0 + z2
    d = 1.0 + b * alpha * (alpha - 1.0)
    sqd = xp.sqrt(d)
    qb = 0.45 * (alpha - 1.0) / sqd + 2.0 / 3.0 * p
    dqb_dalpha = 0.45 * (1.0 + 0.5 * b * (alpha - 1.0)) / (d * sqd)
    root = xp.sqrt(0.5 * (0.36 * z2 + p * p))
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
    dF_dz = xp.where(inside, dF * dnum_dz, 0.0)
    dF_dalpha = xp.where(inside, dF * dnum_dalpha, 0.0)

    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return potentials(rho, sigma, tau, cx * F,
                      cx * (F / 3.0 - 8.0 / 3.0 * p * dF_dp - z * dF_dz
                            + (tau_w / tau_unif - 5.0 / 3.0 * alpha) * dF_dalpha) / r,
                      cx * (dF_dp * dp_dsigma + (dF_dz / t - dF_dalpha / tau_unif) / (8.0 * r)),
                      cx * (dF_dalpha / tau_unif - z * dF_dz / t), xp)


def mgga_x_tpss(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _tpss_x(rho, sigma, tau, np)


def mgga_x_tpss_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_x_tpss_cupy")
    return _tpss_x(rho, sigma, tau, cp)
