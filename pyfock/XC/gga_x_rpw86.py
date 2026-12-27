"""
Refitted PW86 exchange (LibXC GGA_X_RPW86, ID 144), the exchange partner of the VV10 functional:
E. D. Murray, K. Lee and D. C. Langreth, J. Chem. Theory Comput. 5, 2754 (2009).
"""
import numpy as np
from numba import njit

from .pointwise_helpers import _NB, _cbrt, _gga_potentials, RHO_MIN, SIGMA_MIN

__all__ = ['gga_x_rpw86_point']


@njit(**_NB)
def gga_x_rpw86_point(rho, sigma):
    """eps, vrho, vsigma at one point: F(s) = (1 + 1.851 s^2 + 17.33 s^4 + 0.163 s^6)^(1/15)."""
    r = max(rho, RHO_MIN)
    s = max(sigma, SIGMA_MIN)
    rho13 = _cbrt(r)
    dp = 1.0 / (4.0 * (3.0 * np.pi * np.pi) ** (2.0 / 3.0) * rho13 ** 8)
    p = s * dp
    u = 1.0 + p * (1.851 + p * (17.33 + p * 0.163))
    du = 1.851 + p * (2.0 * 17.33 + p * 3.0 * 0.163)
    f = u ** (1.0 / 15.0)
    df = f * du / (15.0 * u)
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho13
    return _gga_potentials(rho, sigma, cx * f, cx * (f - 8.0 * p * df) / (3.0 * r), cx * df * dp)
