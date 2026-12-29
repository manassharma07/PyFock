"""
Meta-GGA correlation at any spin polarization, one grid point at a time, with analytic derivatives: TPSS (LibXC 231),
SCAN (267), r2SCAN (498) and M06-L (233).

J. Tao, J. P. Perdew, V. N. Staroverov and G. E. Scuseria, Phys. Rev. Lett. 91, 146401 (2003) [TPSS];
J. Sun, A. Ruzsinszky and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015) [SCAN];
J. W. Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) [r2SCAN];
Y. Zhao and D. G. Truhlar, J. Chem. Phys. 125, 194101 (2006) [M06-L].

Every function takes rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b and returns the energy per volume and its
derivatives with respect to these variables, in this order. The unpolarized limit is that of ``pointwise.py``.
"""
import math

import numpy as np
from numba import njit

from .gga_c_spin import PBE_SPIN, gga_c_pbe_spin, spin_scaling_phi
from .lda_c_spin import PW92, _three_term, lda_c_pw92_spin
from .mgga_helpers import PBE_BETA, PBE_GAMMA, PW92_POLARIZED
from .mgga_m06_l import _M06L_C_CAB, _M06L_C_CSS, _M06L_C_DAB, _M06L_C_DSS, _M06L_CF2
from .mgga_r2scan_task import (_R2SCAN_C_DF2, _R2SCAN_C_LOW, _R2SCAN_C_POLY, _R2SCAN_C_SWITCH, _R2SCAN_DP4, _R2SCAN_ETA)
from .mgga_scan import _scan_switch
from .pointwise import _m06_l_kinetic, _m06_l_series, _pbe_c, _r2scan_switch
from .pointwise_helpers import _NB, _NBI, _cbrt, _pw92, _pw92_second_derivative, SIGMA_MIN, TAU_MIN

__all__ = ['mgga_c_tpss_spin', 'mgga_c_scan_spin', 'mgga_c_r2scan_spin', 'mgga_c_m06_l_spin', 'RHO_SPIN_MIN',
           'SIGMA_SPIN_MIN', 'TAU_SPIN_MIN', 'spin_variables', 'opposite_spin_energy']

RHO_SPIN_MIN = 5e-13
"""A spin channel with a lower density is treated as empty."""
SIGMA_SPIN_MIN = 1e-40
TAU_SPIN_MIN = 1e-24
"""Lower limits for one spin, below those of the whole density, because one spin channel can be almost empty."""
_ONE_ZETA_MIN = 1e-10
_RS = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
_KF2 = (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
_SCAN_GC = 2.363       # of G_c(zeta); printed as 2.3631 in the paper of SCAN, 2.363 is the value in use (LibXC)


# ---------------------------------------------------------------------------------------
# TPSS
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def _tpss_c_of_zeta(rho, up, down, saa, sab, sbb):
    """C(zeta, xi) of TPSS and its derivatives with respect to rho, zeta, sigma_aa, sigma_ab and sigma_bb."""
    zeta = 0.5 * (up - down)
    z2 = zeta * zeta
    c0 = 0.53 + z2 * (0.87 + z2 * (0.50 + z2 * 2.26))
    dc0 = zeta * (1.74 + z2 * (2.0 + z2 * 13.56))
    if up < _ONE_ZETA_MIN or down < _ONE_ZETA_MIN:
        return c0, 0.0, dc0, 0.0, 0.0, 0.0
    # xi^2 = |grad zeta|^2 / (4 (3 pi^2 rho)^(2/3)), rho^2 |grad zeta|^2 = q
    rho13 = _cbrt(rho)
    k = 1.0 / (4.0 * _KF2 * rho13 ** 8)
    q = max(down * down * saa - 2.0 * up * down * sab + up * up * sbb, 0.0)
    dq = -2.0 * down * saa + 4.0 * zeta * sab + 2.0 * up * sbb
    fu = 1.0 / (up * _cbrt(up))
    fd = 1.0 / (down * _cbrt(down))
    f = 0.5 * (fu + fd)
    df = -2.0 / 3.0 * (fu / up - fd / down)
    v = 1.0 / (1.0 + k * q * f)
    c = c0 * v ** 4
    g = -4.0 * c * v * k
    return (c, g * f * q * (-8.0 / 3.0) / rho, dc0 * v ** 4 + g * (dq * f + q * df), g * f * down * down,
            -2.0 * g * f * up * down, g * f * up * up)


@njit(**_NB)
def mgga_c_tpss_spin(ra, rb, saa, sab, sbb, ta, tb):
    """TPSS correlation (231)."""
    d = 2.8
    rho = ra + rb
    up = 2.0 * ra / rho
    down = 2.0 * rb / rho
    sigma = max(saa + 2.0 * sab + sbb, SIGMA_MIN)
    tau = max(ta + tb, TAU_MIN)
    rs = _RS / _cbrt(rho)
    z = sigma / (8.0 * rho * tau)
    inside = z < 1.0
    if not inside:
        z = 1.0
    z2 = z * z

    e, e_rs, e_z, e_s, e_r = gga_c_pbe_spin(rho, rs, up, down, sigma, PBE_SPIN)
    e_r -= e_rs * rs / (3.0 * rho)
    c, c_r, c_z, c_aa, c_ab, c_bb = _tpss_c_of_zeta(rho, up, down, saa, sab, sbb)

    # the energies of the two spins alone, not below that of the whole
    phi_f = 2.0 ** (-1.0 / 3.0)
    ea = e
    eb = e
    ea_r = 0.0
    ea_s = 0.0
    eb_r = 0.0
    eb_s = 0.0
    whole = 1.0      # d(sum_s rho_s e_s / rho)/de at fixed densities
    if ra > RHO_SPIN_MIN:
        x, x_r, x_s = _pbe_c(ra, max(saa, SIGMA_SPIN_MIN), PW92_POLARIZED, phi_f)
        if x > e:
            ea = x
            ea_r = x_r
            ea_s = x_s
            whole -= 0.5 * up
    if rb > RHO_SPIN_MIN:
        x, x_r, x_s = _pbe_c(rb, max(sbb, SIGMA_SPIN_MIN), PW92_POLARIZED, phi_f)
        if x > e:
            eb = x
            eb_r = x_r
            eb_s = x_s
            whole -= 0.5 * down
    mean = 0.5 * (up * ea + down * eb)

    P = e * (1.0 + c * z2) - (1.0 + c) * z2 * mean
    P_e = 1.0 + c * z2 - (1.0 + c) * z2 * whole
    P_c = z2 * (e - mean)
    P_own = -(1.0 + c) * z2
    eps_P = 1.0 + 2.0 * d * P * z2 * z
    eps = P * (1.0 + d * P * z2 * z)
    eps_z = eps_P * 2.0 * z * (c * e - (1.0 + c) * mean) + 3.0 * d * P * P * z2 if inside else 0.0

    v = eps + rho * eps_P * (P_e * e_r + P_c * c_r) - eps_z * z
    vz = eps_P * (P_e * e_z + P_c * c_z + 0.5 * P_own * (ea - eb))
    vs = rho * (eps_P * P_e * e_s + eps_z / (8.0 * rho * tau))
    vt = -rho * eps_z * z / tau
    k = eps_P * P_own
    kc = rho * eps_P * P_c
    return (rho * eps, v + vz * down + k * ra * ea_r, v - vz * up + k * rb * eb_r, vs + kc * c_aa + k * ra * ea_s,
            2.0 * vs + kc * c_ab, vs + kc * c_bb + k * rb * eb_s, vt, vt)


# ---------------------------------------------------------------------------------------
# SCAN and r2SCAN
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def _scan_family(regularized, ra, rb, saa, sab, sbb, ta, tb):
    rho = ra + rb
    up = 2.0 * ra / rho
    down = 2.0 * rb / rho
    zeta = 0.5 * (up - down)
    sigma = max(saa + 2.0 * sab + sbb, SIGMA_MIN)
    tau = max(ta + tb, TAU_MIN)
    rho13 = _cbrt(rho)
    rs = _RS / rho13
    srs = math.sqrt(rs)
    cu = _cbrt(up)
    cd = _cbrt(down)

    # p = s^2, alpha and the switching function
    p_s = 1.0 / (4.0 * _KF2 * rho13 ** 8)
    p = sigma * p_s
    ds = 0.5 * (up * cu * cu + down * cd * cd)
    ds_z = 5.0 / 6.0 * (cu * cu - cd * cd)
    eta = _R2SCAN_ETA if regularized else 0.0
    tau_unif = 0.3 * _KF2 * rho13 ** 5
    tau_w = sigma / (8.0 * rho)
    D = tau_unif * ds + eta * tau_w
    inside = regularized or tau_w < tau
    alpha = (tau - tau_w) / D if inside else 0.0
    a_r = (tau_w - alpha * (5.0 / 3.0 * tau_unif * ds - eta * tau_w)) / (rho * D) if inside else 0.0
    a_z = -alpha * tau_unif * ds_z / D
    a_s = -(1.0 + eta * alpha) / (8.0 * rho * D) if inside else 0.0
    a_t = 1.0 / D if inside else 0.0
    if regularized:
        f, df = _r2scan_switch(alpha, _R2SCAN_C_SWITCH, _R2SCAN_C_POLY)
    else:
        f, df = _scan_switch(alpha, _R2SCAN_C_SWITCH)

    # the single-orbital limit, alpha = 0
    b1c, b2c, b3c, chi = _R2SCAN_C_LOW
    d = 1.0 + b2c * srs + b3c * rs
    dd = 0.5 * b2c / srs + b3c
    d2d = -0.25 * b2c / (rs * srs)
    e0 = -b1c / d
    e0_r = b1c * dd / (d * d)
    e0_rr = b1c * (d2d - 2.0 * dd * dd / d) / (d * d)
    dx = 0.5 * (up * cu + down * cd)
    dx_z = 2.0 / 3.0 * (cu - cd)
    z4 = zeta ** 4
    z12 = z4 * z4 * z4
    gc = (1.0 - _SCAN_GC * (dx - 1.0)) * (1.0 - z12)
    gc_z = -_SCAN_GC * dx_z * (1.0 - z12) - (1.0 - _SCAN_GC * (dx - 1.0)) * 12.0 * z4 * z4 * zeta * zeta * zeta
    w0 = math.expm1(-e0 / b1c)
    u = 1.0 + 4.0 * chi * p
    g0 = u ** -0.25
    n0 = 1.0 + w0 * (1.0 - g0)
    x0 = e0 + b1c * math.log(n0)
    eps0 = x0 * gc
    eps0_r = gc * (e0_r - (w0 + 1.0) * e0_r * (1.0 - g0) / n0)
    eps0_z = x0 * gc_z
    eps0_p = gc * b1c * w0 * chi * g0 / (u * n0)

    # the slowly varying limit, alpha = 1
    q0, q1, q2, curvature = PW92
    a0, a0_r = _pw92(rs, q0)
    a1, a1_r = _pw92(rs, q1)
    a2, a2_r = _pw92(rs, q2)
    e, e_r, e_z = _three_term(up, down, a0, a0_r, a1, a1_r, -a2, -a2_r, curvature)
    phi, phi_z = spin_scaling_phi(up, down)
    lphi = phi_z / phi
    gamma = PBE_GAMMA * phi * phi * phi
    w1 = math.expm1(-e / gamma)
    w1_r = -(w1 + 1.0) * e_r / gamma
    w1_z = -(w1 + 1.0) * (e_z - 3.0 * e * lphi) / gamma
    beta = PBE_BETA * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    y = beta * 0.25 * np.pi * (2.25 * np.pi) ** (1.0 / 3.0) / (PBE_GAMMA * w1 * rs * phi * phi)
    y_r = y * (0.1 / (1.0 + 0.1 * rs) - 0.1778 / (1.0 + 0.1778 * rs) - w1_r / w1 - 1.0 / rs)
    y_z = -y * (w1_z / w1 + 2.0 * lphi)
    y_p = y
    if regularized:
        # the correction that restores the gradient expansion, y -> y - dy exp(-p^2 / dp2^4)
        b0 = _pw92_second_derivative(rs, q0)
        b1 = _pw92_second_derivative(rs, q1)
        b2 = _pw92_second_derivative(rs, q2)
        # the interpolation of the derivatives with respect to r_s: d2e/dr_s^2 and d2e/(dr_s dzeta)
        _, e_rr, e_rz = _three_term(up, down, a0_r, b0, a1_r, b1, -a2_r, -b2, curvature)
        pre = _R2SCAN_C_DF2 / (27.0 * gamma * ds * w1)
        k = 20.0 * rs * (e0_r * gc - e_r) - 45.0 * _R2SCAN_ETA * (e0 * gc - e)
        k_r = (20.0 - 45.0 * _R2SCAN_ETA) * (e0_r * gc - e_r) + 20.0 * rs * (e0_rr * gc - e_rr)
        k_z = 20.0 * rs * (e0_r * gc_z - e_rz) - 45.0 * _R2SCAN_ETA * (e0 * gc_z - e_z)
        dy = pre * k
        p2 = p * p / _R2SCAN_DP4
        damp = math.exp(-p2)
        y_p = y - dy * damp * (1.0 - 2.0 * p2)
        y -= dy * damp
        y_r -= (pre * k_r - dy * w1_r / w1) * damp
        y_z -= (pre * k_z - dy * (w1_z / w1 + ds_z / ds + 3.0 * lphi)) * damp
    u = 1.0 + 4.0 * p * y
    g1 = u ** -0.25
    n1 = 1.0 + w1 * (1.0 - g1)
    dg1 = w1 * g1 / u
    ln1 = math.log(n1)
    eps1 = e + gamma * ln1
    eps1_r = e_r + gamma * (w1_r * (1.0 - g1) + dg1 * p * y_r) / n1
    eps1_z = e_z + gamma * (3.0 * lphi * ln1 + (w1_z * (1.0 - g1) + dg1 * p * y_z) / n1)
    eps1_p = gamma * dg1 * y_p / n1

    eps = eps1 + f * (eps0 - eps1)
    eps_r = eps1_r + f * (eps0_r - eps1_r)
    eps_p = eps1_p + f * (eps0_p - eps1_p)
    eps_a = df * (eps0 - eps1)
    v = eps - eps_r * rs / 3.0 - 8.0 / 3.0 * p * eps_p + rho * eps_a * a_r
    vz = eps1_z + f * (eps0_z - eps1_z) + eps_a * a_z
    vs = rho * (eps_p * p_s + eps_a * a_s)
    vt = rho * eps_a * a_t
    return rho * eps, v + vz * down, v - vz * up, vs, 2.0 * vs, vs, vt, vt


@njit(**_NB)
def mgga_c_scan_spin(ra, rb, saa, sab, sbb, ta, tb):
    """SCAN correlation (267)."""
    return _scan_family(False, ra, rb, saa, sab, sbb, ta, tb)


@njit(**_NB)
def mgga_c_r2scan_spin(ra, rb, saa, sab, sbb, ta, tb):
    """r2SCAN correlation (498)."""
    return _scan_family(True, ra, rb, saa, sab, sbb, ta, tb)


# ---------------------------------------------------------------------------------------
# M06-L, and what it shares with the B97 family (b97_spin.py)
# ---------------------------------------------------------------------------------------
@njit(**_NBI)
def spin_variables(r, s, t):
    """x^2 = sigma / rho^(8/3) and y = 2 tau / rho^(5/3) of one spin and their derivatives (dx/dr, dx/ds, dy/dr, dy/dt)."""
    r13 = _cbrt(r)
    dx = 1.0 / r13 ** 8
    dy = 2.0 / r13 ** 5
    x = s * dx
    y = t * dy
    return x, y, -8.0 / 3.0 * x / r, dx, -5.0 / 3.0 * y / r, dy


@njit(**_NBI)
def opposite_spin_energy(ra, rb, ua, ua_r, ub, ub_r, params):
    """
    PW92 correlation energy per volume of the opposite spins, that of the whole gas minus those of the two spins alone
    (``ua`` and ``ub``, with derivatives), and its derivatives with respect to rho_a and rho_b.
    """
    rho = ra + rb
    up = 2.0 * ra / rho
    down = 2.0 * rb / rho
    rs = _RS / _cbrt(rho)
    e, e_rs, e_z = lda_c_pw92_spin(rs, up, down, params)
    v = e - e_rs * rs / 3.0
    return rho * e - ua - ub, v + e_z * down - ua_r, v - e_z * up - ub_r


@njit(**_NBI)
def _m06_l_parallel(r, s, t):
    """Energy per volume of the parallel spins and its derivatives, and the energy of the uniform gas of this spin."""
    s = max(s, SIGMA_SPIN_MIN)
    t = max(t, TAU_SPIN_MIN)
    x, y2, x_r, x_s, y_r, y_t = spin_variables(r, s, t)
    rs = _RS / _cbrt(r)
    e, de = _pw92(rs, PW92_POLARIZED)
    u = r * e
    u_r = e - de * rs / 3.0
    k = (1e10 * y2) ** 2
    ek = math.exp(-k)
    q = 1.0 - ek
    g, dg = _m06_l_series(x, 0.06, _M06L_C_CSS)
    h, h_x, h_y = _m06_l_kinetic(x, y2 - _M06L_CF2, 0.00515088, _M06L_C_DSS)
    S = g * q + h
    S_x = dg * q + h_x
    S_y = 2.0 * g * ek * k / y2 + h_y
    w = s / (8.0 * r * t)
    D = 1.0 - w
    return (u * S * D, u_r * S * D + u * (D * (S_x * x_r + S_y * y_r) + S * w / r), u * (D * S_x * x_s - S * w / s),
            u * (D * S_y * y_t + S * w / t), u, u_r)


@njit(**_NB)
def mgga_c_m06_l_spin(ra, rb, saa, sab, sbb, ta, tb):
    """M06-L correlation (233)."""
    ea = va = vaa = vta = ua = ua_r = 0.0
    eb = vb = vbb = vtb = ub = ub_r = 0.0
    if ra > RHO_SPIN_MIN:
        ea, va, vaa, vta, ua, ua_r = _m06_l_parallel(ra, saa, ta)
    if rb > RHO_SPIN_MIN:
        eb, vb, vbb, vtb, ub, ub_r = _m06_l_parallel(rb, sbb, tb)
    e = ea + eb
    if ra > RHO_SPIN_MIN and rb > RHO_SPIN_MIN:
        xa, ya, xa_r, xa_s, ya_r, ya_t = spin_variables(ra, max(saa, SIGMA_SPIN_MIN), max(ta, TAU_SPIN_MIN))
        xb, yb, xb_r, xb_s, yb_r, yb_t = spin_variables(rb, max(sbb, SIGMA_SPIN_MIN), max(tb, TAU_SPIN_MIN))
        g, dg = _m06_l_series(xa + xb, 0.0031, _M06L_C_CAB)
        h, h_x, h_y = _m06_l_kinetic(xa + xb, ya + yb - 2.0 * _M06L_CF2, 0.00304966, _M06L_C_DAB)
        o = g + h
        o_x = dg + h_x
        u, u_a, u_b = opposite_spin_energy(ra, rb, ua, ua_r, ub, ub_r, PW92)
        e += u * o
        va += u_a * o + u * (o_x * xa_r + h_y * ya_r)
        vb += u_b * o + u * (o_x * xb_r + h_y * yb_r)
        vaa += u * o_x * xa_s
        vbb += u * o_x * xb_s
        vta += u * h_y * ya_t
        vtb += u * h_y * yb_t
    return e, va, vb, vaa, 0.0, vbb, vta, vtb
