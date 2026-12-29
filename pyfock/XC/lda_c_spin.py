"""
LDA correlation at any spin polarization, one grid point at a time, with analytic derivatives: PW92 (LibXC 12 and 13),
VWN5 (7), VWN with the RPA parameters (8) and PZ81 (9 and 10).

Every one of them interpolates the correlation energy per electron between the unpolarized (P) and the fully polarized
(F) uniform gas in zeta = (rho_a - rho_b) / rho with

    f(zeta) = [(1 + zeta)^(4/3) + (1 - zeta)^(4/3) - 2] / (2^(4/3) - 2):

    PW92, VWN5   e = e_P + e_stiff f (1 - zeta^4) / f''(0) + (e_F - e_P) f zeta^4   (e_stiff: the spin stiffness)
    VWN(RPA), PZ e = e_P + (e_F - e_P) f.

S. H. Vosko, L. Wilk and M. Nusair, Can. J. Phys. 58, 1200 (1980);
J. P. Perdew and A. Zunger, Phys. Rev. B 23, 5048 (1981);
J. P. Perdew and Y. Wang, Phys. Rev. B 45, 13244 (1992).

The functions return the energy per electron and its derivatives with respect to r_s and to zeta. The scalar functions
serve the CPU kernels (:mod:`pyfock.XC.pointwise_spin`) and can be compiled for the GPU as they are.
"""
import math

import numpy as np
from numba import njit

from .mgga_helpers import PW92_POLARIZED, PW92_UNPOLARIZED
from .pointwise_helpers import _NBI, _cbrt, _pw92

__all__ = ['PW92', 'PW92_ROUNDED', 'VWN5', 'VWN_RPA', 'PZ81', 'PZ81_CONTINUOUS', 'spin_interpolation', 'lda_c_pw92_spin',
           'lda_c_vwn5_spin', 'lda_c_vwn_rpa_spin', 'lda_c_pz81_spin']

_F_NORM = 1.0 / (2.0 ** (4.0 / 3.0) - 2.0)
_F_CURVATURE = 4.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))      # f''(0)

# Spin stiffness of PW92 (the parameters are those of -e_stiff), in the order of PW92_UNPOLARIZED
_PW92_STIFFNESS = (0.0337738, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, 1.0 / 0.0337738)
# (unpolarized, polarized, stiffness, f''(0)); LDA_C_PW and PW91 correlation use the digits printed in the paper
PW92 = (PW92_UNPOLARIZED, PW92_POLARIZED, _PW92_STIFFNESS, _F_CURVATURE)
PW92_ROUNDED = ((0.062182, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0 / 0.062182),
                (0.031090, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, 1.0 / 0.031090),
                (0.033774, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, 1.0 / 0.033774), 1.709921)

# (A, b, c, x0)
VWN5 = ((0.0310907, 3.72744, 12.9352, -0.10498), (0.01554535, 7.06042, 18.0578, -0.32500),
        (-1.0 / (6.0 * np.pi ** 2), 1.13107, 13.0045, -0.0047584))
VWN_RPA = ((0.0310907, 13.0720, 42.7198, -0.409286), (0.01554535, 20.1231, 101.578, -0.743294))


# (gamma, beta1, beta2, A, B, C, D) of the unpolarized and of the polarized gas
PZ81 = ((-0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020, -0.0116),
        (-0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.0007, -0.0048))
# LDA_C_PZ_MOD: C and D from the continuity of e and de/dr_s at r_s = 1. LibXC has 0.00069255... for the C of the
# polarized gas, where the continuity gives 0.00069755...; its value defines the functional and is kept.
PZ81_CONTINUOUS = ((-0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020191519406228, -0.0116320663789130),
                   (-0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.00069255121311694, -0.00480126353790614))


@njit(**_NBI)
def spin_interpolation(up, down):
    """f(zeta) and its derivative; ``up`` = 1 + zeta and ``down`` = 1 - zeta."""
    cu = _cbrt(up)
    cd = _cbrt(down)
    return (up * cu + down * cd - 2.0) * _F_NORM, 4.0 / 3.0 * (cu - cd) * _F_NORM


@njit(**_NBI)
def _three_term(up, down, e0, de0, e1, de1, stiff, dstiff, curvature):
    """The interpolation of PW92 and VWN5."""
    zeta = 0.5 * (up - down)
    f, df = spin_interpolation(up, down)
    z3 = zeta * zeta * zeta
    z4 = z3 * zeta
    g = f * (1.0 - z4) / curvature
    dg = (df * (1.0 - z4) - 4.0 * z3 * f) / curvature
    h = f * z4
    dh = df * z4 + 4.0 * z3 * f
    return e0 + stiff * g + (e1 - e0) * h, de0 + dstiff * g + (de1 - de0) * h, stiff * dg + (e1 - e0) * dh


@njit(**_NBI)
def lda_c_pw92_spin(rs, up, down, params):
    """e, de/dr_s, de/dzeta of PW92; ``params`` is ``PW92`` or ``PW92_ROUNDED``."""
    p0, p1, p2, curvature = params
    e0, de0 = _pw92(rs, p0)
    e1, de1 = _pw92(rs, p1)
    e2, de2 = _pw92(rs, p2)
    return _three_term(up, down, e0, de0, e1, de1, -e2, -de2, curvature)


@njit(**_NBI)
def _vwn_fit(rs, params):
    """The VWN fitting function and its derivative with respect to r_s."""
    a, b, c, x0 = params
    x = math.sqrt(rs)
    q = math.sqrt(4.0 * c - b * b)
    fx = rs + b * x + c
    f2 = b * x0 / (x0 * x0 + b * x0 + c)
    b2 = 2.0 * x0 + b
    tx = 2.0 * x + b
    at = math.atan(q / tx)
    tt = tx * tx + q * q
    e = a * (math.log(rs / fx) + 2.0 * b / q * at - f2 * (math.log((x - x0) ** 2 / fx) + 2.0 * b2 / q * at))
    de = a * (2.0 / x - tx / fx - 4.0 * b / tt - f2 * (2.0 / (x - x0) - tx / fx - 4.0 * b2 / tt))
    return e, de / (2.0 * x)


@njit(**_NBI)
def lda_c_vwn5_spin(rs, up, down):
    """e, de/dr_s, de/dzeta of VWN5."""
    p0, p1, p2 = VWN5
    e0, de0 = _vwn_fit(rs, p0)
    e1, de1 = _vwn_fit(rs, p1)
    e2, de2 = _vwn_fit(rs, p2)
    return _three_term(up, down, e0, de0, e1, de1, e2, de2, _F_CURVATURE)


@njit(**_NBI)
def lda_c_vwn_rpa_spin(rs, up, down):
    """e, de/dr_s, de/dzeta of VWN with the RPA parameters."""
    p0, p1 = VWN_RPA
    e0, de0 = _vwn_fit(rs, p0)
    e1, de1 = _vwn_fit(rs, p1)
    f, df = spin_interpolation(up, down)
    return e0 + f * (e1 - e0), de0 + f * (de1 - de0), df * (e1 - e0)


@njit(**_NBI)
def _pz81_fit(rs, params):
    gamma, beta1, beta2, a, b, c, d = params
    if rs >= 1.0:
        srs = math.sqrt(rs)
        v = 1.0 / (1.0 + beta1 * srs + beta2 * rs)
        return gamma * v, -gamma * v * v * (0.5 * beta1 / srs + beta2)
    ln = math.log(rs)
    return a * ln + b + c * rs * ln + d * rs, a / rs + c * (ln + 1.0) + d


@njit(**_NBI)
def lda_c_pz81_spin(rs, up, down, params):
    """e, de/dr_s, de/dzeta of PZ81; ``params`` is ``PZ81`` or ``PZ81_CONTINUOUS``."""
    p0, p1 = params
    e0, de0 = _pz81_fit(rs, p0)
    e1, de1 = _pz81_fit(rs, p1)
    f, df = spin_interpolation(up, down)
    return e0 + f * (e1 - e0), de0 + f * (de1 - de0), df * (e1 - e0)
