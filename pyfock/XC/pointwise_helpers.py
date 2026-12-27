"""
Scalar Numba helpers shared by the point-wise functionals (``pointwise.py``, ``short_range.py``,
``b97_series.py``, ``mgga_scan.py`` and ``gga_x_rpw86.py``): cut-offs, the PW92 correlation energy and the step
from the derivatives of the energy per particle to the potentials.
"""
import math
import numpy as np
from numba import njit

RHO_MIN = 1e-12
SIGMA_MIN = 1e-30
TAU_MIN = 1e-14

# No fastmath here: the isfinite guards must see the exact IEEE results, and error_model='numpy'
# turns division by zero into inf/nan as NumPy does.
_NB = dict(cache=True, nogil=True, error_model='numpy')
_NBI = dict(cache=True, nogil=True, error_model='numpy', inline='always')


@njit(**_NBI)
def _cbrt(x):
    return x ** (1.0 / 3.0)


# ---------------------------------------------------------------------------------------
# Shared by the meta-GGAs (mgga_helpers.py); see the array versions for the equations
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def _finite(x):
    return x if math.isfinite(x) else 0.0


@njit(**_NBI)
def _potentials(rho, sigma, tau, eps, deps_drho, deps_dsigma, deps_dtau):
    vrho = eps + (rho * deps_drho if rho > 1e-12 else 0.0)
    vsigma = rho * deps_dsigma if sigma > 1e-30 else 0.0
    vtau = rho * deps_dtau if tau > 1e-14 else 0.0
    return _finite(eps), _finite(vrho), _finite(vsigma), _finite(vtau)


@njit(**_NBI)
def _pw92(rs, params):
    a, a1, b1, b2, b3, b4, ainv = params
    srs = math.sqrt(rs)
    q = srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)))
    dq = 0.5 * b1 / srs + b2 + 1.5 * b3 * srs + 2.0 * b4 * rs
    ln = math.log1p(ainv / q)
    e = -a * (1.0 + a1 * rs) * ln
    de = -a * (a1 * ln - (1.0 + a1 * rs) * ainv * dq / (q * (q + ainv)))
    return e, de


@njit(**_NBI)
def _pw92_second_derivative(rs, params):
    a, a1, b1, b2, b3, b4, ainv = params
    srs = math.sqrt(rs)
    q = srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)))
    dq = 0.5 * b1 / srs + b2 + 1.5 * b3 * srs + 2.0 * b4 * rs
    d2q = -0.25 * b1 / (rs * srs) + 0.75 * b3 / srs + 2.0 * b4
    qq = q * (q + ainv)
    dln = -ainv * dq / qq
    d2ln = -ainv * (d2q - dq * dq * (2.0 * q + ainv) / qq) / qq
    return -a * (2.0 * a1 * dln + (1.0 + a1 * rs) * d2ln)


@njit(**_NBI)
def _gga_potentials(rho, sigma, eps, deps_drho, deps_dsigma):
    """eps, vrho, vsigma of ``rho * eps`` from the derivatives of eps at the cut-off values of rho and sigma."""
    vrho = eps + (rho * deps_drho if rho > RHO_MIN else 0.0)
    vsigma = rho * deps_dsigma if sigma > SIGMA_MIN else 0.0
    return _finite(eps), _finite(vrho), _finite(vsigma)
