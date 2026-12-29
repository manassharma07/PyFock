"""
What the native meta-GGAs share: the PW92 correlation energy with its derivatives and the step from the
derivatives of the energy per particle to the potentials.

The functionals of ``mgga_x_tpss.py``, ``mgga_c_tpss.py``, ``mgga_m06_l.py`` and ``mgga_r2scan_task.py`` have
analytic first derivatives, which the analytical nuclear gradient relies on (docs/developers/xc_algo3.md, section 4.1).
``xp`` is NumPy or CuPy; the scalar versions for Numba are in ``pointwise.py``.
"""
import numpy as np

# Perdew and Wang, Phys. Rev. B 45, 13244 (1992): a = 2 A, alpha1, beta1 ... beta4 and 1 / a
PW92_UNPOLARIZED = (0.0621814, 0.2137, 7.5957, 3.5876, 1.6382, 0.49294, 16.081979498692535067)
PW92_POLARIZED = (0.0310907, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, 32.163958997385070134)
# the same with A rounded as printed in the paper, which is what the wB97 family of GGAs was fitted with
PW92_UNPOLARIZED_ROUNDED = (0.062182, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0 / 0.062182)
PW92_POLARIZED_ROUNDED = (0.031090, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, 1.0 / 0.031090)
# gamma and beta of the PBE correlation functional, Perdew, Burke and Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996)
PBE_GAMMA = (1.0 - np.log(2.0)) / np.pi ** 2
PBE_BETA = 0.066724550603149220


def pw92(rs, params, xp):
    """Correlation energy per particle e(rs) of PW92 and de/drs."""
    a, a1, b1, b2, b3, b4, ainv = params
    srs = xp.sqrt(rs)
    q = srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)))
    dq = 0.5 * b1 / srs + b2 + 1.5 * b3 * srs + 2.0 * b4 * rs
    ln = xp.log1p(ainv / q)
    e = -a * (1.0 + a1 * rs) * ln
    de = -a * (a1 * ln - (1.0 + a1 * rs) * ainv * dq / (q * (q + ainv)))
    return e, de


def pw92_second_derivative(rs, params, xp):
    """d2e/drs2 of PW92."""
    a, a1, b1, b2, b3, b4, ainv = params
    srs = xp.sqrt(rs)
    q = srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)))
    dq = 0.5 * b1 / srs + b2 + 1.5 * b3 * srs + 2.0 * b4 * rs
    d2q = -0.25 * b1 / (rs * srs) + 0.75 * b3 / srs + 2.0 * b4
    qq = q * (q + ainv)
    dln = -ainv * dq / qq
    d2ln = -ainv * (d2q - dq * dq * (2.0 * q + ainv) / qq) / qq
    return -a * (2.0 * a1 * dln + (1.0 + a1 * rs) * d2ln)


def potentials(rho, sigma, tau, eps, deps_drho, deps_dsigma, deps_dtau, xp):
    """eps, vrho, vsigma, vtau from the derivatives of eps at the cut-off values of rho, sigma and tau.

    The potentials are those of rho * eps; a variable held at its cut-off does not contribute.
    """
    vrho = eps + rho * xp.where(rho > 1e-12, deps_drho, 0.0)
    vsigma = rho * xp.where(sigma > 1e-30, deps_dsigma, 0.0)
    vtau = rho * xp.where(tau > 1e-14, deps_dtau, 0.0)
    return tuple(xp.where(xp.isfinite(v), v, 0.0) for v in (eps, vrho, vsigma, vtau))
