try:
    import cupy as cp
except Exception:
    cp = None
import numpy as np

from .mgga_helpers import PBE_BETA, PBE_GAMMA, PW92_POLARIZED, PW92_UNPOLARIZED, potentials, pw92


def _pbe_c(rho, sigma, params, phi, xp):
    """eps of PBE correlation and its derivatives with respect to rho and sigma, unpolarized (PW92_UNPOLARIZED,
    phi = 1) or fully polarized (PW92_POLARIZED, phi = 2^(-1/3)).

    eps = e(rs) + gamma phi^3 ln[1 + (beta / gamma) t^2 (1 + y) / (1 + y + y^2)], y = A t^2 and
    A = beta / (gamma (exp(-e / (gamma phi^3)) - 1)).
    """
    rho13 = rho ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho13
    e, de = pw92(rs, params, xp)
    phi3 = phi * phi * phi
    dt2_dsigma = np.pi / (16.0 * phi * phi * (3.0 * np.pi * np.pi) ** (1.0 / 3.0) * rho13 * rho * rho)
    t2 = sigma * dt2_dsigma
    w = xp.expm1(-e / (PBE_GAMMA * phi3))
    A = PBE_BETA / (PBE_GAMMA * w)
    y = A * t2
    q = 1.0 + y + y * y
    h = 1.0 + PBE_BETA / PBE_GAMMA * t2 * (1.0 + y) / q
    pre = PBE_BETA * phi3 / (h * q * q)
    dH_dt2 = pre * (1.0 + 2.0 * y)
    dH_dA = -pre * t2 * t2 * y * (2.0 + y)
    dA_de = A * A * (w + 1.0) / (PBE_BETA * phi3)
    eps = e + PBE_GAMMA * phi3 * xp.log(h)
    deps_drho = -((1.0 + dH_dA * dA_de) * de * rs + 7.0 * dH_dt2 * t2) / (3.0 * rho)
    return eps, deps_drho, dH_dt2 * dt2_dsigma


def _tpss_c(rho, sigma, tau, xp):
    """eps, vrho, vsigma, vtau of TPSS correlation (LibXC 231, zeta = 0) with analytic derivatives.

    Tao, Perdew, Staroverov and Scuseria, Phys. Rev. Lett. 91, 146401 (2003): with z = tau_W / tau (at most 1),
    e0 the PBE correlation energy, e1 the larger one of e0 and that of the fully polarized spin density,
    eps = P (1 + d P z^3) and P = e0 (1 + C z^2) - (1 + C) z^2 e1.
    """
    c = 0.53
    d = 2.8
    r = xp.maximum(rho, 1e-12)
    s = xp.maximum(sigma, 1e-30)
    t = xp.maximum(tau, 1e-14)
    z = s / (8.0 * r * t)
    inside = z < 1.0
    z = xp.where(inside, z, 1.0)
    z2 = z * z

    e0, e0_rho, e0_sigma = _pbe_c(r, s, PW92_UNPOLARIZED, 1.0, xp)
    e1, e1_rho, e1_sigma = _pbe_c(0.5 * r, 0.25 * s, PW92_POLARIZED, 2.0 ** (-1.0 / 3.0), xp)
    larger = e1 > e0
    e1 = xp.where(larger, e1, e0)
    e1_rho = xp.where(larger, 0.5 * e1_rho, e0_rho)
    e1_sigma = xp.where(larger, 0.25 * e1_sigma, e0_sigma)

    P = e0 * (1.0 + c * z2) - (1.0 + c) * z2 * e1
    deps_dP = 1.0 + 2.0 * d * P * z2 * z
    deps_dz = xp.where(inside, deps_dP * 2.0 * z * (c * e0 - (1.0 + c) * e1) + 3.0 * d * P * P * z2, 0.0)
    return potentials(rho, sigma, tau, P * (1.0 + d * P * z2 * z),
                      deps_dP * (e0_rho * (1.0 + c * z2) - (1.0 + c) * z2 * e1_rho) - deps_dz * z / r,
                      deps_dP * (e0_sigma * (1.0 + c * z2) - (1.0 + c) * z2 * e1_sigma) + deps_dz / (8.0 * r * t),
                      -deps_dz * z / t, xp)


def mgga_c_tpss(rho, sigma, tau):
    rho = np.asarray(rho)
    sigma = np.asarray(sigma)
    tau = np.asarray(tau)
    return _tpss_c(rho, sigma, tau, np)


def mgga_c_tpss_cupy(rho, sigma, tau):
    if cp is None:
        raise ImportError("CuPy is required for mgga_c_tpss_cupy")
    return _tpss_c(rho, sigma, tau, cp)
