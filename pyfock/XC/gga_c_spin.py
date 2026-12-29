"""
GGA correlation at any spin polarization, one grid point at a time, with analytic derivatives: PBE (LibXC 130), PBEsol
(133), PW91 (134), P86 (132) and LYP (131).

J. P. Perdew, K. Burke and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996) [PBE];
J. P. Perdew et al., Phys. Rev. Lett. 100, 136406 (2008) [PBEsol];
J. P. Perdew et al., Phys. Rev. B 46, 6671 (1992) [PW91];
J. P. Perdew, Phys. Rev. B 33, 8822 (1986) [P86];
C. Lee, W. Yang and R. G. Parr, Phys. Rev. B 37, 785 (1988) and B. Miehlich, A. Savin, H. Stoll and H. Preuss,
Chem. Phys. Lett. 157, 200 (1989) [LYP, in the form without the Laplacian of the density].

All but LYP depend on the gradients only through sigma = |grad rho|^2 of the total density. The functions of these
return the energy per electron and its derivatives with respect to r_s, zeta and sigma at fixed rho, and to rho at
fixed r_s; :func:`gga_c_lyp_spin` returns the energy per volume and its derivatives directly.
"""
import math

import numpy as np
from numba import njit

from .lda_c_spin import PW92, PW92_ROUNDED, PZ81, lda_c_pw92_spin, lda_c_pz81_spin
from .mgga_helpers import PBE_BETA, PBE_GAMMA
from .pointwise_helpers import _NBI, _cbrt

# d(phi)/d(zeta) diverges as (1 - |zeta|)^(-1/3) where one spin channel is empty. Its divergent term is left out for
# 1 - |zeta| below this; it only enters the potential of the empty channel.
_ONE_ZETA_MIN = 1e-10

__all__ = ['gga_c_pbe_spin', 'gga_c_pw91_spin', 'gga_c_p86_spin', 'gga_c_lyp_spin', 'PBE_SPIN', 'PBE_SOL_SPIN']

# beta and gamma of the gradient correction
PBE_SPIN = (PBE_BETA, PBE_GAMMA)
PBE_SOL_SPIN = (0.046, PBE_GAMMA)
_PW91_NU = 16.0 / np.pi * (3.0 * np.pi ** 2) ** (1.0 / 3.0)
_PW91_BETA = _PW91_NU * 0.004235
_PW91_H0 = (_PW91_BETA, _PW91_BETA ** 2 / (2.0 * 0.09))
_PW91_A1 = -100.0 * 4.0 / np.pi * (4.0 / (9.0 * np.pi)) ** (1.0 / 3.0)


@njit(**_NBI)
def spin_scaling_phi(up, down):
    """phi(zeta) = [(1 + zeta)^(2/3) + (1 - zeta)^(2/3)] / 2 and its derivative."""
    cu = _cbrt(up)
    cd = _cbrt(down)
    d_up = 1.0 / cu if up > _ONE_ZETA_MIN else 0.0
    d_down = 1.0 / cd if down > _ONE_ZETA_MIN else 0.0
    return 0.5 * (cu * cu + cd * cd), (d_up - d_down) / 3.0


@njit(**_NBI)
def _gradient_correction(e, t2, phi, params):
    """
    H(e, t^2, phi) = gamma phi^3 ln[1 + (beta/gamma) t^2 (1 + A t^2) / (1 + A t^2 + A^2 t^4)] of PBE (and of PW91 with
    its own beta and gamma) and its derivatives with respect to the three variables.
    """
    beta, gamma = params
    phi3 = phi * phi * phi
    w = math.expm1(-e / (gamma * phi3))
    A = beta / (gamma * w)
    y = A * t2
    q = 1.0 + y + y * y
    h = 1.0 + beta / gamma * t2 * (1.0 + y) / q
    H = gamma * phi3 * math.log(h)
    pre = beta * phi3 / (h * q * q)
    dH_dA = -pre * t2 * t2 * y * (2.0 + y)
    dA_de = A * A * (w + 1.0) / (beta * phi3)
    return H, dH_dA * dA_de, pre * (1.0 + 2.0 * y), 3.0 / phi * (H - dH_dA * dA_de * e)


@njit(**_NBI)
def _t2_of_sigma(rho, phi):
    """d(t^2)/d(sigma), t = |grad rho| / (2 phi k_s rho)."""
    return np.pi / (16.0 * phi * phi * (3.0 * np.pi * np.pi) ** (1.0 / 3.0) * _cbrt(rho) * rho * rho)


@njit(**_NBI)
def gga_c_pbe_spin(rho, rs, up, down, sigma, params):
    """e, de/dr_s, de/dzeta, de/dsigma, de/drho of PBE correlation; ``params`` is ``PBE_SPIN`` or ``PBE_SOL_SPIN``."""
    e, e_rs, e_z = lda_c_pw92_spin(rs, up, down, PW92)
    phi, dphi = spin_scaling_phi(up, down)
    dt2 = _t2_of_sigma(rho, phi)
    t2 = sigma * dt2
    H, H_e, H_t2, H_phi = _gradient_correction(e, t2, phi, params)
    return (e + H, e_rs * (1.0 + H_e), e_z * (1.0 + H_e) + (H_phi - 2.0 * H_t2 * t2 / phi) * dphi, H_t2 * dt2,
            -7.0 / 3.0 * H_t2 * t2 / rho)


@njit(**_NBI)
def gga_c_pw91_spin(rho, rs, up, down, sigma):
    """e, de/dr_s, de/dzeta, de/dsigma, de/drho of PW91 correlation."""
    e, e_rs, e_z = lda_c_pw92_spin(rs, up, down, PW92_ROUNDED)
    phi, dphi = spin_scaling_phi(up, down)
    dt2 = _t2_of_sigma(rho, phi)
    t2 = sigma * dt2
    H, H_e, H_t2, H_phi = _gradient_correction(e, t2, phi, _PW91_H0)
    # H1 = nu [C(r_s) - C(0) - 3 C_x / 7] phi^3 t^2 exp(a1 r_s phi^4 t^2), C_x = -0.001667
    # The denominator of C(r_s) is that of LibXC and of the unpolarized kernel (gga_c_pw91.py), without the r_s^3 term of P86.
    n = 2.568 + rs * (23.266 + rs * 0.007389)
    dn = 23.266 + 2.0 * 0.007389 * rs
    d = 1000.0 * (1.0 + rs * (8.723 + rs * 0.472))
    dd = 1000.0 * (8.723 + rs * 2.0 * 0.472)
    c = _PW91_NU * (n / d - 0.002568 + 3.0 * 0.001667 / 7.0)
    dc = _PW91_NU * (dn * d - n * dd) / (d * d)
    phi3 = phi * phi * phi
    k = _PW91_A1 * phi3 * phi
    ex = math.exp(k * rs * t2)
    G = phi3 * t2 * ex
    H1_t2 = c * phi3 * ex * (1.0 + k * rs * t2)
    H1_phi = c * G * (3.0 + 4.0 * k * rs * t2) / phi
    H_t2 += H1_t2
    H_phi += H1_phi
    return (e + H + c * G, e_rs * (1.0 + H_e) + dc * G + c * G * k * t2,
            e_z * (1.0 + H_e) + (H_phi - 2.0 * H_t2 * t2 / phi) * dphi, H_t2 * dt2, -7.0 / 3.0 * H_t2 * t2 / rho)


@njit(**_NBI)
def gga_c_p86_spin(rho, rs, up, down, sigma):
    """e, de/dr_s, de/dzeta, de/dsigma, de/drho of P86 correlation."""
    e, e_rs, e_z = lda_c_pz81_spin(rs, up, down, PZ81)
    n = 0.002568 + rs * (0.023266 + rs * 7.389e-6)
    dn = 0.023266 + 2.0 * 7.389e-6 * rs
    d = 1.0 + rs * (8.723 + rs * (0.472 + rs * 0.07389))
    dd = 8.723 + rs * (2.0 * 0.472 + rs * 3.0 * 0.07389)
    c = 0.001667 + n / d
    dc = (dn * d - n * dd) / (d * d)
    cu = _cbrt(up)
    cd = _cbrt(down)
    s53 = up * cu * cu + down * cd * cd
    dz = math.sqrt(0.5 * s53)                                   # d(zeta), 1 at zeta = 0
    dlog_dz = 5.0 / 6.0 * (cu * cu - cd * cd) / s53
    rho13 = _cbrt(rho)
    phi = 1.745 * 0.11 * (0.001667 + 0.002568) / c * math.sqrt(sigma) / (rho * math.sqrt(rho13))
    G = math.exp(-phi) / (dz * rho * rho * rho13)               # Delta e = C sigma G
    corr = c * sigma * G
    return (e + corr, e_rs + corr * dc / c * (1.0 + phi), e_z - corr * dlog_dz, c * G * (1.0 - 0.5 * phi),
            corr * (7.0 / 6.0 * phi - 7.0 / 3.0) / rho)


@njit(**_NBI)
def gga_c_lyp_spin(ra, rb, saa, sab, sbb):
    """Energy per volume of LYP correlation and its derivatives with respect to the arguments."""
    a = 0.04918
    b = 0.132
    c = 0.2533
    d = 0.349
    cf = 2.0 ** (11.0 / 3.0) * 0.3 * (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    n = ra + rb
    x = 1.0 / _cbrt(n)
    g = 1.0 / (1.0 + d * x)
    delta = c * x + d * x * g
    ddelta = -(c * x + d * x * g * g) / (3.0 * n)
    omega = a * b * math.exp(-c * x) * g * x ** 11
    domega = omega * (delta - 11.0) / (3.0 * n)
    p = ra * rb
    fa = ra / n
    fb = rb / n
    ca = _cbrt(ra)
    cb = _cbrt(rb)
    ra53 = ra * ca * ca
    rb53 = rb * cb * cb
    s83 = ra53 * ra + rb53 * rb

    # - a b omega [ cf p s83 + kaa saa + kab sab + kbb sbb ] - 4 a g p / n
    k = (1.0 - 3.0 * delta) / 9.0
    m = (delta - 11.0) / 9.0
    kaa = p * (k - m * fa) - rb * rb
    kbb = p * (k - m * fb) - ra * ra
    kab = p * (47.0 - 7.0 * delta) / 9.0 - 4.0 / 3.0 * n * n
    bracket = cf * p * s83 + kaa * saa + kab * sab + kbb * sbb
    e = -4.0 * a * g * p / n - omega * bracket

    # derivatives of the bracket at fixed n and of its dependence on n through delta and 1/n
    k_d = -1.0 / 3.0
    m_d = 1.0 / 9.0
    bracket_n = (p * ((k_d - m_d * fa) * ddelta + m * fa / n) * saa + p * ((k_d - m_d * fb) * ddelta + m * fb / n) * sbb
                 - (7.0 / 9.0 * p * ddelta + 8.0 / 3.0 * n) * sab)
    bracket_a = (cf * rb * (s83 + 8.0 / 3.0 * ra * ra53) + (rb * (k - m * fa) - m * p / n) * saa
                 + (rb * (k - m * fb) - 2.0 * ra) * sbb + rb * (47.0 - 7.0 * delta) / 9.0 * sab)
    bracket_b = (cf * ra * (s83 + 8.0 / 3.0 * rb * rb53) + (ra * (k - m * fa) - 2.0 * rb) * saa
                 + (ra * (k - m * fb) - m * p / n) * sbb + ra * (47.0 - 7.0 * delta) / 9.0 * sab)
    first_n = -4.0 * a * g * p / n * (d * x * g / 3.0 - 1.0) / n
    common = first_n - domega * bracket - omega * bracket_n
    va = -4.0 * a * g * fb + common - omega * bracket_a
    vb = -4.0 * a * g * fa + common - omega * bracket_b
    return e, va, vb, -omega * kaa, -omega * kab, -omega * kbb
