"""
Short-range (erfc-attenuated) exchange of the range-separated hybrids, one grid point at a time.

A range-separated hybrid splits 1/r = erfc(omega r)/r + erf(omega r)/r. The long-range part of the exchange is
(mostly) exact exchange; the short-range part is a density functional, multiplied by the attenuation factor of the
uniform electron gas,

    F(a) = 1 - (8/3) a [sqrt(pi) erf(1/(2a)) - 3a + 4a^3 + (2a - 4a^3) exp(-1/(4a^2))],   a = omega / (2 k_F).

A. Savin, in Recent Developments and Applications of Modern Density Functional Theory (Elsevier, 1996), p. 327;
P. M. W. Gill, R. D. Adamson and J. A. Pople, Mol. Phys. 88, 1005 (1996).

For a GGA the Fermi momentum is replaced by k_F / sqrt(E), E the enhancement factor of the functional
(H. Iikura, T. Tsuneda, T. Yanai and K. Hirao, J. Chem. Phys. 115, 3540 (2001)): with Becke's 1988 exchange this is
the short-range exchange of CAM-B3LYP and LC-BLYP.

The scalar functions below serve the CPU kernels (:mod:`pyfock.XC.pointwise`) and, compiled for the device, the GPU
(:mod:`pyfock.XC.pointwise_cupy`).
"""
import math

import numpy as np
from numba import njit

from .pointwise_helpers import _NB, _NBI, _cbrt, _gga_potentials, RHO_MIN, SIGMA_MIN

__all__ = ['attenuation_factor', 'gga_x_sr_b88_point']


@njit(**_NBI)
def attenuation_factor(a):
    """F(a) and dF/da of the module documentation; the series in 1/a^2 where the closed form cancels."""
    if a < 1.35:
        a2 = a * a
        ex = math.exp(-0.25 / a2) if a2 > 0.0 else 0.0
        er = math.sqrt(np.pi) * math.erf(0.5 / a) if a > 0.0 else math.sqrt(np.pi)
        f = 1.0 - 8.0 / 3.0 * a * (er - 3.0 * a + 4.0 * a2 * a + (2.0 * a - 4.0 * a2 * a) * ex)
        df = -8.0 / 3.0 * (er - 6.0 * a + 16.0 * a2 * a + (2.0 * a - 16.0 * a2 * a) * ex)
        return f, df
    y = 1.0 / (a * a)
    f = y * (1.0 / 36.0 + y * (-1.0 / 960.0 + y * (1.0 / 26880.0 + y * (-1.0 / 829440.0 + y * (
        1.0 / 28385280.0 + y * (-1.0 / 1073479680.0 + y * (1.0 / 44590694400.0 + y * (-1.0 / 2021444812800.0 + y * (
            1.0 / 99407521382400.0)))))))))
    df = y * (1.0 / 36.0 + y * (-2.0 / 960.0 + y * (3.0 / 26880.0 + y * (-4.0 / 829440.0 + y * (
        5.0 / 28385280.0 + y * (-6.0 / 1073479680.0 + y * (7.0 / 44590694400.0 + y * (-8.0 / 2021444812800.0 + y * (
            9.0 / 99407521382400.0)))))))))
    return f, -2.0 * df / a


@njit(**_NBI)
def _b88_enhancement(x2):
    """Enhancement factor of B88 exchange and its derivative with respect to x^2 = |grad rho_s|^2 / rho_s^(8/3)."""
    beta = 0.0042
    c = 1.5 * (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    x = math.sqrt(x2)
    sq = math.sqrt(1.0 + x2)
    ash = math.log1p(x + x2 / (1.0 + sq))
    d = 1.0 / (1.0 + 6.0 * beta * x * ash)
    e = 1.0 + beta / c * x2 * d
    de = beta / c * d * (1.0 - 3.0 * beta * x * d * (ash + x / sq))
    return e, de


@njit(**_NB)
def gga_x_sr_b88_point(rho, sigma, omega):
    """eps, vrho, vsigma of the short-range B88 exchange (LibXC GGA_X_ITYH) at one point."""
    r = max(rho, RHO_MIN)
    s = max(sigma, SIGMA_MIN)
    rho13 = _cbrt(r)
    dx2 = 2.0 ** (2.0 / 3.0) / rho13 ** 8
    x2 = s * dx2
    e, de = _b88_enhancement(x2)
    se = math.sqrt(e)
    a = omega / (2.0 * (3.0 * np.pi * np.pi) ** (1.0 / 3.0) * rho13) * se
    f, df = attenuation_factor(a)
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    # d(E F)/dx^2 = E' F + E F' a E' / (2 E)
    g = de * (f + 0.5 * a * df)
    return _gga_potentials(rho, sigma, cx * e * f,
                           cx * (e * f - e * df * a - 8.0 * x2 * g) / (3.0 * r),
                           cx * g * dx2)
